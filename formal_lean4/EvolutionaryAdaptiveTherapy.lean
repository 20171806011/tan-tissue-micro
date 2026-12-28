import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Data.Fintype.Fin
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.FinCases

/-!
# Module 16: Clonal Evolution, Competitive Release & Physics-Locked Adaptive Therapy

Self-contained, zero-`sorry`, standard-axioms-only Lean 4.36.0 formalization of
`research_evolutionary_resistance/evolution_tan_model.py`:
1. Darwinian competitive release rate acceleration under MTD
   (`mtd_competitive_release_rate_acceleration`)
2. Adaptive therapy strict Time-to-Progression (TTP) extension & 2x doubling bound
   (`adaptive_therapy_strict_ttp_extension`)
3. Metabolic fitness cost ecological suppression & drug-holiday log-odds monotonicity
   (`fitness_cost_drug_holiday_suppression`)
4. Adaptive duty-cycle cumulative systemic drug dose reduction
   (`adaptive_duty_cycle_dose_savings`)
5. Unconditional positivity & simplex fraction invariance for discrete two-clone dynamics
   (`two_clone_positivity_and_simplex_invariance`)
6. `ClonalEvolutionTANCell` exact `690`-parameter budget, branchless SIMT FiLM across `{S, R}`,
   and softplus/sigmoid/tanh physics lock yielding `evolutionRCons = 0`
   (`clonal_evolution_tan_budget_and_lock`)
-/

namespace TANTissue.EvolutionaryAdaptiveTherapy

open scoped BigOperators

section CompetitiveReleaseAndTTP

/-- Resistant clone net per-capita growth rate
`g_R(S, R) = r_R * (1 - (R + α_RS * S) / K) - d_R`. -/
noncomputable def resistantGrowthRate (r_R alpha_RS K d_R S R : ℝ) : ℝ :=
  r_R * (1 - (R + alpha_RS * S) / K) - d_R

/-- Exact competitive-release acceleration margin `(r_R * α_RS / K) * (S_AT - S_MTD)`. -/
noncomputable def competitiveReleaseMargin (r_R alpha_RS K S_AT S_MTD : ℝ) : ℝ :=
  (r_R * alpha_RS / K) * (S_AT - S_MTD)

/--
**Main Theorem 1 (`mtd_competitive_release_rate_acceleration`)**:
In a two-clone resource/crowding competition system (`S` sensitive, `R` resistant):
1. Exact algebraic release margin identity for any `K ≠ 0`.
2. Wiping out the sensitive competitor (`S_MTD < S_AT`) strictly accelerates resistant growth.
3. Complete sensitive eradication limit (`S_MTD = 0 < S_AT`).
4. Explicit non-vacuous witness.
-/
theorem mtd_competitive_release_rate_acceleration :
    (∀ (r_R alpha_RS K d_R S_MTD S_AT R : ℝ), K ≠ 0 →
      resistantGrowthRate r_R alpha_RS K d_R S_MTD R -
        resistantGrowthRate r_R alpha_RS K d_R S_AT R =
      competitiveReleaseMargin r_R alpha_RS K S_AT S_MTD) ∧
    (∀ (r_R alpha_RS K d_R S_MTD S_AT R : ℝ),
      0 < r_R → 0 < alpha_RS → 0 < K → S_MTD < S_AT →
      0 < competitiveReleaseMargin r_R alpha_RS K S_AT S_MTD ∧
      resistantGrowthRate r_R alpha_RS K d_R S_AT R <
        resistantGrowthRate r_R alpha_RS K d_R S_MTD R) ∧
    (∀ (r_R alpha_RS K d_R S_AT R : ℝ),
      0 < r_R → 0 < alpha_RS → 0 < K → 0 < S_AT →
      resistantGrowthRate r_R alpha_RS K d_R S_AT R <
        resistantGrowthRate r_R alpha_RS K d_R 0 R ∧
      0 < (r_R * alpha_RS / K) * S_AT) ∧
    (∃ (r_R alpha_RS K d_R S_MTD S_AT R : ℝ),
      0 < r_R ∧ 0 < alpha_RS ∧ 0 < K ∧ S_MTD < S_AT ∧
      0 < competitiveReleaseMargin r_R alpha_RS K S_AT S_MTD ∧
      resistantGrowthRate r_R alpha_RS K d_R S_AT R <
        resistantGrowthRate r_R alpha_RS K d_R S_MTD R) := by
  have hid :
      ∀ (r_R alpha_RS K d_R S_MTD S_AT R : ℝ), K ≠ 0 →
        resistantGrowthRate r_R alpha_RS K d_R S_MTD R -
          resistantGrowthRate r_R alpha_RS K d_R S_AT R =
        competitiveReleaseMargin r_R alpha_RS K S_AT S_MTD := by
    intro r_R alpha_RS K d_R S_MTD S_AT R hK
    unfold resistantGrowthRate competitiveReleaseMargin
    field_simp [hK]
    ring
  have hacc :
      ∀ (r_R alpha_RS K d_R S_MTD S_AT R : ℝ),
        0 < r_R → 0 < alpha_RS → 0 < K → S_MTD < S_AT →
        0 < competitiveReleaseMargin r_R alpha_RS K S_AT S_MTD ∧
        resistantGrowthRate r_R alpha_RS K d_R S_AT R <
          resistantGrowthRate r_R alpha_RS K d_R S_MTD R := by
    intro r_R alpha_RS K d_R S_MTD S_AT R hr ha hK hS
    have hmargin : 0 < competitiveReleaseMargin r_R alpha_RS K S_AT S_MTD := by
      unfold competitiveReleaseMargin
      have hdiff : 0 < S_AT - S_MTD := sub_pos.mpr hS
      positivity
    have heq := hid r_R alpha_RS K d_R S_MTD S_AT R hK.ne'
    exact ⟨hmargin, by linarith⟩
  refine ⟨hid, hacc, ?_, ?_⟩
  · intro r_R alpha_RS K d_R S_AT R hr ha hK hS
    have h := hacc r_R alpha_RS K d_R 0 S_AT R hr ha hK hS
    refine ⟨h.2, ?_⟩
    simpa [competitiveReleaseMargin, sub_zero] using h.1
  · refine ⟨1 / 5, 85 / 100, 1, 1 / 20, 0, 1 / 2, 1 / 10, ?_, ?_, ?_, ?_, ?_⟩
    · norm_num
    · norm_num
    · norm_num
    · norm_num
    · exact hacc (1 / 5) (85 / 100) 1 (1 / 20) 0 (1 / 2) (1 / 10)
        (by norm_num) (by norm_num) (by norm_num) (by norm_num)

/-- Exponential Time-to-Progression `T_TTP(λ) = (1 / λ) * log(R_prog / R_0)`. -/
noncomputable def timeToProgression (lam R_0 R_prog : ℝ) : ℝ :=
  (1 / lam) * Real.log (R_prog / R_0)

/--
**Main Theorem 2 (`adaptive_therapy_strict_ttp_extension`)**:
For positive initial resistant burden `R_0 > 0`, progression threshold `R_prog > R_0`,
and resistant net growth rates `0 < λ_AT < λ_MTD`:
1. Exact first-passage soundness `R_0 * exp(λ * T_TTP(λ)) = R_prog` and `log(R_prog / R_0) > 0`.
2. Strict TTP extension `T_TTP(λ_MTD) < T_TTP(λ_AT)` with exact gain formula.
3. Under at least `50%` ecological suppression (`λ_AT ≤ λ_MTD / 2`), Adaptive Therapy
   at least doubles Time-to-Progression (`2 * T_TTP(λ_MTD) ≤ T_TTP(λ_AT)`).
4. Explicit non-vacuous witness (`R_0 = 1/10, R_prog = 6/5, λ_MTD = 1, λ_AT = 1/2`).
-/
theorem adaptive_therapy_strict_ttp_extension :
    (∀ (lam R_0 R_prog : ℝ), 0 < R_0 → R_0 < R_prog → lam ≠ 0 →
      0 < Real.log (R_prog / R_0) ∧
      R_0 * Real.exp (lam * timeToProgression lam R_0 R_prog) = R_prog) ∧
    (∀ (R_0 R_prog lam_AT lam_MTD : ℝ),
      0 < R_0 → R_0 < R_prog → 0 < lam_AT → lam_AT < lam_MTD →
      0 < timeToProgression lam_MTD R_0 R_prog ∧
      timeToProgression lam_MTD R_0 R_prog < timeToProgression lam_AT R_0 R_prog ∧
      timeToProgression lam_AT R_0 R_prog - timeToProgression lam_MTD R_0 R_prog =
        ((lam_MTD - lam_AT) / (lam_AT * lam_MTD)) * Real.log (R_prog / R_0)) ∧
    (∀ (R_0 R_prog lam_AT lam_MTD : ℝ),
      0 < R_0 → R_0 < R_prog → 0 < lam_AT → 0 < lam_MTD → lam_AT ≤ lam_MTD / 2 →
      2 * timeToProgression lam_MTD R_0 R_prog ≤ timeToProgression lam_AT R_0 R_prog) ∧
    (∃ (R_0 R_prog lam_AT lam_MTD : ℝ),
      R_0 = 1 / 10 ∧ R_prog = 6 / 5 ∧ lam_MTD = 1 ∧ lam_AT = 1 / 2 ∧
      0 < R_0 ∧ R_0 < R_prog ∧ 0 < lam_AT ∧ lam_AT < lam_MTD ∧ lam_AT ≤ lam_MTD / 2 ∧
      2 * timeToProgression lam_MTD R_0 R_prog ≤ timeToProgression lam_AT R_0 R_prog) := by
  have hsound :
      ∀ (lam R_0 R_prog : ℝ), 0 < R_0 → R_0 < R_prog → lam ≠ 0 →
        0 < Real.log (R_prog / R_0) ∧
        R_0 * Real.exp (lam * timeToProgression lam R_0 R_prog) = R_prog := by
    intro lam R_0 R_prog hR0 hRlt hlam
    have hgt1 : 1 < R_prog / R_0 := (one_lt_div hR0).mpr hRlt
    have hlog_pos : 0 < Real.log (R_prog / R_0) := Real.log_pos hgt1
    have hratio_pos : 0 < R_prog / R_0 := div_pos (lt_trans hR0 hRlt) hR0
    have hmul : lam * timeToProgression lam R_0 R_prog = Real.log (R_prog / R_0) := by
      unfold timeToProgression
      field_simp [hlam] <;> ring
    refine ⟨hlog_pos, ?_⟩
    rw [hmul, Real.exp_log hratio_pos]
    exact mul_div_cancel₀ R_prog hR0.ne'
  have hdouble :
      ∀ (R_0 R_prog lam_AT lam_MTD : ℝ),
        0 < R_0 → R_0 < R_prog → 0 < lam_AT → 0 < lam_MTD → lam_AT ≤ lam_MTD / 2 →
        2 * timeToProgression lam_MTD R_0 R_prog ≤ timeToProgression lam_AT R_0 R_prog := by
    intro R_0 R_prog lam_AT lam_MTD hR0 hRlt hAT hMTD hhalf
    have hlog_pos : 0 < Real.log (R_prog / R_0) :=
      (hsound lam_MTD R_0 R_prog hR0 hRlt hMTD.ne').1
    have hinv_le : 2 / lam_MTD ≤ 1 / lam_AT := by
      rw [div_le_div_iff₀ hMTD hAT]
      linarith
    unfold timeToProgression
    calc
      2 * ((1 / lam_MTD) * Real.log (R_prog / R_0))
          = (2 / lam_MTD) * Real.log (R_prog / R_0) := by ring
      _ ≤ (1 / lam_AT) * Real.log (R_prog / R_0) :=
          mul_le_mul_of_nonneg_right hinv_le hlog_pos.le
  refine ⟨hsound, ?_, hdouble, ?_⟩
  · intro R_0 R_prog lam_AT lam_MTD hR0 hRlt hAT hgap
    have hMTD : 0 < lam_MTD := lt_trans hAT hgap
    have hlog_pos : 0 < Real.log (R_prog / R_0) :=
      (hsound lam_MTD R_0 R_prog hR0 hRlt hMTD.ne').1
    have hpos_mtd : 0 < timeToProgression lam_MTD R_0 R_prog := by
      unfold timeToProgression
      positivity
    have hinv_lt : 1 / lam_MTD < 1 / lam_AT :=
      one_div_lt_one_div_of_lt hAT hgap
    have hstrict : timeToProgression lam_MTD R_0 R_prog < timeToProgression lam_AT R_0 R_prog := by
      unfold timeToProgression
      exact mul_lt_mul_of_pos_right hinv_lt hlog_pos
    have hdiff :
        timeToProgression lam_AT R_0 R_prog - timeToProgression lam_MTD R_0 R_prog =
          ((lam_MTD - lam_AT) / (lam_AT * lam_MTD)) * Real.log (R_prog / R_0) := by
      unfold timeToProgression
      field_simp [hAT.ne', hMTD.ne'] <;> ring
    exact ⟨hpos_mtd, hstrict, hdiff⟩
  · refine ⟨1 / 10, 6 / 5, 1 / 2, 1, rfl, rfl, rfl, rfl,
      by norm_num, by norm_num, by norm_num, by norm_num, by norm_num, ?_⟩
    exact hdouble (1 / 10) (6 / 5) (1 / 2) 1
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)

end CompetitiveReleaseAndTTP

section FitnessCostAndDoseSavings

/-- Symmetric logistic crowding factor `c_crowd = 1 - (S + R) / K`. -/
noncomputable def symmetricCrowding (K S R : ℝ) : ℝ :=
  1 - (S + R) / K

/-- Intrinsic metabolic fitness advantage `Δf = r_S - r_R`. -/
def fitnessDifferential (r_S r_R : ℝ) : ℝ :=
  r_S - r_R

/--
**Main Theorem 3 (`fitness_cost_drug_holiday_suppression`)**:
During a drug-holiday phase (`p = 0`) where the sensitive clone has strictly higher intrinsic
growth (`r_S > r_R > 0`) due to MDR efflux fitness cost `κ ∈ (0, 1)`:
1. `r_R = (1 - κ) * r_S` satisfies `0 < r_R < r_S` and `Δf = κ * r_S > 0`.
2. Explicit `symmetricCrowding` non-negativity/positivity and competitive advantage rate bounds.
3. Exact continuous-time log-odds ODE derivative `d/dt log(S/R) = Δf * c_crowd(t)`, yielding
   monotonicity for `c_crowd ≥ 0` and strict monotonicity (`S/R` increases) for `c_crowd > 0`.
4. Specialization to `symmetricCrowding K (S t) (R t)` when `S(t) + R(t) < K`.
5. Concrete exponential drug-holiday trajectory witness.
-/
theorem fitness_cost_drug_holiday_suppression :
    (∀ (r_S kappa : ℝ), 0 < r_S → 0 < kappa → kappa < 1 →
      let r_R := (1 - kappa) * r_S
      0 < r_R ∧ r_R < r_S ∧
      fitnessDifferential r_S r_R = kappa * r_S ∧
      0 < fitnessDifferential r_S r_R) ∧
    ((∀ (K r_S r_R S R : ℝ), 0 < K → r_R < r_S → S + R ≤ K →
        0 ≤ symmetricCrowding K S R ∧
        0 ≤ fitnessDifferential r_S r_R * symmetricCrowding K S R) ∧
      (∀ (K r_S r_R S R : ℝ), 0 < K → r_R < r_S → S + R < K →
        0 < symmetricCrowding K S R ∧
        0 < fitnessDifferential r_S r_R * symmetricCrowding K S R)) ∧
    (∀ (S R : ℝ → ℝ) (r_S r_R d_0 : ℝ) (c_crowd : ℝ → ℝ),
      (∀ t : ℝ, 0 < S t ∧ 0 < R t) →
      0 < r_R → r_R < r_S →
      (∀ t : ℝ, HasDerivAt S ((r_S * c_crowd t - d_0) * S t) t) →
      (∀ t : ℝ, HasDerivAt R ((r_R * c_crowd t - d_0) * R t) t) →
      (∀ t : ℝ, HasDerivAt (fun τ => Real.log (S τ / R τ))
        (fitnessDifferential r_S r_R * c_crowd t) t) ∧
      ((∀ t : ℝ, 0 ≤ c_crowd t) →
        (∀ t : ℝ, 0 ≤ fitnessDifferential r_S r_R * c_crowd t) ∧
        Monotone (fun τ => Real.log (S τ / R τ))) ∧
      ((∀ t : ℝ, 0 < c_crowd t) →
        (∀ t : ℝ, 0 < fitnessDifferential r_S r_R * c_crowd t) ∧
        StrictMono (fun τ => Real.log (S τ / R τ)) ∧
        (∀ t₁ t₂ : ℝ, t₁ < t₂ → S t₁ / R t₁ < S t₂ / R t₂))) ∧
    (∀ (S R : ℝ → ℝ) (K r_S r_R d_0 : ℝ),
      0 < K → 0 < r_R → r_R < r_S →
      (∀ t : ℝ, 0 < S t ∧ 0 < R t) →
      (∀ t : ℝ, S t + R t < K) →
      (∀ t : ℝ, HasDerivAt S ((r_S * symmetricCrowding K (S t) (R t) - d_0) * S t) t) →
      (∀ t : ℝ, HasDerivAt R ((r_R * symmetricCrowding K (S t) (R t) - d_0) * R t) t) →
      (∀ t : ℝ, HasDerivAt (fun τ => Real.log (S τ / R τ))
        (fitnessDifferential r_S r_R * symmetricCrowding K (S t) (R t)) t) ∧
      (∀ t : ℝ, 0 < fitnessDifferential r_S r_R * symmetricCrowding K (S t) (R t)) ∧
      StrictMono (fun τ => Real.log (S τ / R τ)) ∧
      (∀ t₁ t₂ : ℝ, t₁ < t₂ → S t₁ / R t₁ < S t₂ / R t₂)) ∧
    (∀ (S_0 R_0 r_S r_R d_0 c_bar : ℝ),
      0 < S_0 → 0 < R_0 → 0 < r_R → r_R < r_S → 0 < c_bar →
      let S : ℝ → ℝ := fun t => S_0 * Real.exp ((r_S * c_bar - d_0) * t)
      let R : ℝ → ℝ := fun t => R_0 * Real.exp ((r_R * c_bar - d_0) * t)
      (∀ t : ℝ, 0 < S t ∧ 0 < R t) ∧
      (∀ t : ℝ, HasDerivAt S ((r_S * c_bar - d_0) * S t) t) ∧
      (∀ t : ℝ, HasDerivAt R ((r_R * c_bar - d_0) * R t) t) ∧
      (∀ t : ℝ, Real.log (S t / R t) =
        Real.log (S_0 / R_0) + (fitnessDifferential r_S r_R * c_bar) * t) ∧
      StrictMono (fun t => Real.log (S t / R t))) := by
  have hcrowd_nonneg :
      ∀ (K r_S r_R S R : ℝ), 0 < K → r_R < r_S → S + R ≤ K →
        0 ≤ symmetricCrowding K S R ∧
        0 ≤ fitnessDifferential r_S r_R * symmetricCrowding K S R := by
    intro K r_S r_R S R hK hr hle
    have hc : 0 ≤ symmetricCrowding K S R := by
      unfold symmetricCrowding
      have hdiv : (S + R) / K ≤ 1 := (div_le_one hK).mpr hle
      linarith
    have hdf : 0 ≤ fitnessDifferential r_S r_R := by
      unfold fitnessDifferential
      linarith
    exact ⟨hc, mul_nonneg hdf hc⟩
  have hcrowd_pos :
      ∀ (K r_S r_R S R : ℝ), 0 < K → r_R < r_S → S + R < K →
        0 < symmetricCrowding K S R ∧
        0 < fitnessDifferential r_S r_R * symmetricCrowding K S R := by
    intro K r_S r_R S R hK hr hlt
    have hc : 0 < symmetricCrowding K S R := by
      unfold symmetricCrowding
      have hdiv : (S + R) / K < 1 := (div_lt_one hK).mpr hlt
      linarith
    have hdf : 0 < fitnessDifferential r_S r_R := by
      unfold fitnessDifferential
      linarith
    exact ⟨hc, mul_pos hdf hc⟩
  have hode_gen :
      ∀ (S R : ℝ → ℝ) (r_S r_R d_0 : ℝ) (c_crowd : ℝ → ℝ),
        (∀ t : ℝ, 0 < S t ∧ 0 < R t) →
        0 < r_R → r_R < r_S →
        (∀ t : ℝ, HasDerivAt S ((r_S * c_crowd t - d_0) * S t) t) →
        (∀ t : ℝ, HasDerivAt R ((r_R * c_crowd t - d_0) * R t) t) →
        (∀ t : ℝ, HasDerivAt (fun τ => Real.log (S τ / R τ))
          (fitnessDifferential r_S r_R * c_crowd t) t) ∧
        ((∀ t : ℝ, 0 ≤ c_crowd t) →
          (∀ t : ℝ, 0 ≤ fitnessDifferential r_S r_R * c_crowd t) ∧
          Monotone (fun τ => Real.log (S τ / R τ))) ∧
        ((∀ t : ℝ, 0 < c_crowd t) →
          (∀ t : ℝ, 0 < fitnessDifferential r_S r_R * c_crowd t) ∧
          StrictMono (fun τ => Real.log (S τ / R τ)) ∧
          (∀ t₁ t₂ : ℝ, t₁ < t₂ → S t₁ / R t₁ < S t₂ / R t₂)) := by
    intro S R r_S r_R d_0 c_crowd hpos _hrR hrSR hdS hdR
    have hlog_deriv :
        ∀ t : ℝ, HasDerivAt (fun τ => Real.log (S τ / R τ))
          (fitnessDifferential r_S r_R * c_crowd t) t := by
      intro t
      have hSt := (hpos t).1
      have hRt := (hpos t).2
      have hquot : HasDerivAt (fun τ => S τ / R τ)
          (((r_S * c_crowd t - d_0) * S t * R t - S t * ((r_R * c_crowd t - d_0) * R t)) /
            (R t) ^ 2) t :=
        (hdS t).div (hdR t) hRt.ne'
      have hlog := hquot.log (div_pos hSt hRt).ne'
      refine hlog.congr_deriv ?_
      unfold fitnessDifferential
      field_simp [hSt.ne', hRt.ne']
      ring
    have hdf_pos : 0 < fitnessDifferential r_S r_R := by
      unfold fitnessDifferential
      linarith
    refine ⟨hlog_deriv, ?_, ?_⟩
    · intro hcnonneg
      have hrate : ∀ t : ℝ, 0 ≤ fitnessDifferential r_S r_R * c_crowd t :=
        fun t => mul_nonneg hdf_pos.le (hcnonneg t)
      have hmono : Monotone (fun τ => Real.log (S τ / R τ)) := by
        apply monotone_of_deriv_nonneg
        · exact fun t => (hlog_deriv t).differentiableAt
        · intro t
          rw [(hlog_deriv t).deriv]
          exact hrate t
      exact ⟨hrate, hmono⟩
    · intro hcpos
      have hrate : ∀ t : ℝ, 0 < fitnessDifferential r_S r_R * c_crowd t :=
        fun t => mul_pos hdf_pos (hcpos t)
      have hsmono : StrictMono (fun τ => Real.log (S τ / R τ)) := by
        apply strictMono_of_deriv_pos
        intro t
        rw [(hlog_deriv t).deriv]
        exact hrate t
      have hratio : ∀ t₁ t₂ : ℝ, t₁ < t₂ → S t₁ / R t₁ < S t₂ / R t₂ := by
        intro t₁ t₂ ht
        have h1 := div_pos (hpos t₁).1 (hpos t₁).2
        have h2 := div_pos (hpos t₂).1 (hpos t₂).2
        exact (Real.log_lt_log_iff h1 h2).mp (hsmono ht)
      exact ⟨hrate, hsmono, hratio⟩
  refine ⟨?_, ⟨hcrowd_nonneg, hcrowd_pos⟩, hode_gen, ?_, ?_⟩
  · intro r_S kappa hrS hkap0 hkap1
    dsimp only
    have hrR_pos : 0 < (1 - kappa) * r_S := mul_pos (sub_pos.mpr hkap1) hrS
    have hrR_lt : (1 - kappa) * r_S < r_S := by
      have hk : 0 < kappa * r_S := mul_pos hkap0 hrS
      linarith
    have hdf : fitnessDifferential r_S ((1 - kappa) * r_S) = kappa * r_S := by
      unfold fitnessDifferential
      ring
    exact ⟨hrR_pos, hrR_lt, hdf, by rw [hdf]; exact mul_pos hkap0 hrS⟩
  · intro S R K r_S r_R d_0 hK hrR hrSR hpos hltK hdS hdR
    have hspec := hode_gen S R r_S r_R d_0 (fun t => symmetricCrowding K (S t) (R t))
      hpos hrR hrSR hdS hdR
    have hcp : ∀ t : ℝ, 0 < symmetricCrowding K (S t) (R t) :=
      fun t => (hcrowd_pos K r_S r_R (S t) (R t) hK hrSR (hltK t)).1
    have hpos_spec := hspec.2.2 hcp
    exact ⟨hspec.1, hpos_spec.1, hpos_spec.2.1, hpos_spec.2.2⟩
  · intro S_0 R_0 r_S r_R d_0 c_bar hS0 hR0 hrR hrSR hcbar
    dsimp only
    set S : ℝ → ℝ := fun t => S_0 * Real.exp ((r_S * c_bar - d_0) * t)
    set R : ℝ → ℝ := fun t => R_0 * Real.exp ((r_R * c_bar - d_0) * t)
    have hpos : ∀ t : ℝ, 0 < S t ∧ 0 < R t := by
      intro t
      exact ⟨mul_pos hS0 (Real.exp_pos _), mul_pos hR0 (Real.exp_pos _)⟩
    have hdS : ∀ t : ℝ, HasDerivAt S ((r_S * c_bar - d_0) * S t) t := by
      intro t
      have hlin : HasDerivAt (fun τ => (r_S * c_bar - d_0) * τ) (r_S * c_bar - d_0) t := by
        simpa using (hasDerivAt_id t).const_mul (r_S * c_bar - d_0)
      have hexp := hlin.exp
      have hmul := hexp.const_mul S_0
      refine hmul.congr_deriv ?_
      dsimp [S]
      ring
    have hdR : ∀ t : ℝ, HasDerivAt R ((r_R * c_bar - d_0) * R t) t := by
      intro t
      have hlin : HasDerivAt (fun τ => (r_R * c_bar - d_0) * τ) (r_R * c_bar - d_0) t := by
        simpa using (hasDerivAt_id t).const_mul (r_R * c_bar - d_0)
      have hexp := hlin.exp
      have hmul := hexp.const_mul R_0
      refine hmul.congr_deriv ?_
      dsimp [R]
      ring
    have hlog_eq : ∀ t : ℝ, Real.log (S t / R t) =
        Real.log (S_0 / R_0) + (fitnessDifferential r_S r_R * c_bar) * t := by
      intro t
      have hquot : S t / R t =
          (S_0 / R_0) * Real.exp ((fitnessDifferential r_S r_R * c_bar) * t) := by
        dsimp [S, R]
        unfold fitnessDifferential
        have hexp_sub :
            Real.exp ((r_S * c_bar - d_0) * t) / Real.exp ((r_R * c_bar - d_0) * t) =
              Real.exp ((r_S - r_R) * c_bar * t) := by
          rw [← Real.exp_sub]
          congr 1
          ring
        calc
          (S_0 * Real.exp ((r_S * c_bar - d_0) * t)) /
              (R_0 * Real.exp ((r_R * c_bar - d_0) * t))
              = (S_0 / R_0) *
                  (Real.exp ((r_S * c_bar - d_0) * t) / Real.exp ((r_R * c_bar - d_0) * t)) := by
                ring
          _ = (S_0 / R_0) * Real.exp ((r_S - r_R) * c_bar * t) := by rw [hexp_sub]
      rw [hquot, Real.log_mul (div_pos hS0 hR0).ne' (Real.exp_pos _).ne', Real.log_exp]
    have hsmono : StrictMono (fun t => Real.log (S t / R t)) := by
      intro t₁ t₂ ht
      dsimp only
      rw [hlog_eq t₁, hlog_eq t₂]
      have hrate : 0 < fitnessDifferential r_S r_R * c_bar := by
        unfold fitnessDifferential
        exact mul_pos (sub_pos.mpr hrSR) hcbar
      nlinarith
    exact ⟨hpos, hdS, hdR, hlog_eq, hsmono⟩

/-- Cumulative systemic drug dose `D(η) = η * u_max * T`. -/
def cumulativeDrugDose (eta u_max T : ℝ) : ℝ :=
  eta * u_max * T

/-- Cumulative MTD drug dose (`η = 1`). -/
def mtdCumulativeDose (u_max T : ℝ) : ℝ :=
  cumulativeDrugDose 1 u_max T

/-- Cumulative systemic drug dose saved relative to continuous MTD. -/
def doseSaved (eta u_max T : ℝ) : ℝ :=
  mtdCumulativeDose u_max T - cumulativeDrugDose eta u_max T

/--
**Main Theorem 4 (`adaptive_duty_cycle_dose_savings`)**:
For any adaptive schedule with treatment duty cycle `η ∈ (0, 1)`, horizon `T > 0`, and
instantaneous dose rate `u_max > 0`:
1. `D_AT = η * D_MTD < D_MTD` strictly, saving exact fraction `1 - η ∈ (0, 1)` of systemic load.
2. Periodic ON/OFF clinical cycle realization over `N_cyc ≥ 1` cycles gives `η = T_on / T_cyc`,
   cumulative dose `N_cyc * u_max * T_on`, and saved fraction `T_off / T_cyc`.
-/
theorem adaptive_duty_cycle_dose_savings :
    (∀ (eta u_max T : ℝ),
      0 < T → 0 < u_max → 0 < eta → eta < 1 →
      0 < cumulativeDrugDose eta u_max T ∧
      cumulativeDrugDose eta u_max T = eta * mtdCumulativeDose u_max T ∧
      cumulativeDrugDose eta u_max T < mtdCumulativeDose u_max T ∧
      doseSaved eta u_max T = (1 - eta) * mtdCumulativeDose u_max T ∧
      0 < doseSaved eta u_max T ∧
      doseSaved eta u_max T / mtdCumulativeDose u_max T = 1 - eta ∧
      0 < 1 - eta ∧ 1 - eta < 1) ∧
    (∀ (N_cyc : ℕ) (T_on T_off u_max : ℝ),
      1 ≤ N_cyc → 0 < T_on → 0 < T_off → 0 < u_max →
      let T_cyc := T_on + T_off
      let eta := T_on / T_cyc
      let T := (N_cyc : ℝ) * T_cyc
      0 < eta ∧ eta < 1 ∧
      cumulativeDrugDose eta u_max T = (N_cyc : ℝ) * u_max * T_on ∧
      doseSaved eta u_max T / mtdCumulativeDose u_max T = T_off / T_cyc) := by
  refine ⟨?_, ?_⟩
  · intro eta u_max T hT hu heta0 heta1
    have hDpos : 0 < cumulativeDrugDose eta u_max T := by
      unfold cumulativeDrugDose
      positivity
    have hMTDpos : 0 < mtdCumulativeDose u_max T := by
      unfold mtdCumulativeDose cumulativeDrugDose
      positivity
    have hmul : cumulativeDrugDose eta u_max T = eta * mtdCumulativeDose u_max T := by
      dsimp only [cumulativeDrugDose, mtdCumulativeDose]
      ring
    have hlt : cumulativeDrugDose eta u_max T < mtdCumulativeDose u_max T := by
      rw [hmul]
      have h1 : eta * mtdCumulativeDose u_max T < 1 * mtdCumulativeDose u_max T :=
        mul_lt_mul_of_pos_right heta1 hMTDpos
      linarith
    have hsaved_eq : doseSaved eta u_max T = (1 - eta) * mtdCumulativeDose u_max T := by
      dsimp only [doseSaved, cumulativeDrugDose, mtdCumulativeDose]
      ring
    have hfrac_pos : 0 < 1 - eta := sub_pos.mpr heta1
    have hfrac_lt : 1 - eta < 1 := by linarith
    have hsaved_pos : 0 < doseSaved eta u_max T := by
      rw [hsaved_eq]
      exact mul_pos hfrac_pos hMTDpos
    have hratio : doseSaved eta u_max T / mtdCumulativeDose u_max T = 1 - eta := by
      rw [hsaved_eq]
      exact mul_div_cancel_right₀ (1 - eta) hMTDpos.ne'
    exact ⟨hDpos, hmul, hlt, hsaved_eq, hsaved_pos, hratio, hfrac_pos, hfrac_lt⟩
  · intro N_cyc T_on T_off u_max hN hOn hOff hu
    dsimp only
    have hCyc_pos : 0 < T_on + T_off := add_pos hOn hOff
    have hN_pos : (0 : ℝ) < (N_cyc : ℝ) := by
      exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hN)
    have heta0 : 0 < T_on / (T_on + T_off) := div_pos hOn hCyc_pos
    have heta1 : T_on / (T_on + T_off) < 1 := (div_lt_one hCyc_pos).mpr (by linarith)
    have hcum : cumulativeDrugDose (T_on / (T_on + T_off)) u_max ((N_cyc : ℝ) * (T_on + T_off)) =
        (N_cyc : ℝ) * u_max * T_on := by
      unfold cumulativeDrugDose
      field_simp [hCyc_pos.ne'] <;> ring
    have hratio :
        doseSaved (T_on / (T_on + T_off)) u_max ((N_cyc : ℝ) * (T_on + T_off)) /
          mtdCumulativeDose u_max ((N_cyc : ℝ) * (T_on + T_off)) =
          T_off / (T_on + T_off) := by
      unfold doseSaved mtdCumulativeDose cumulativeDrugDose
      field_simp [hCyc_pos.ne', hu.ne', hN_pos.ne']
      ring
    exact ⟨heta0, heta1, hcum, hratio⟩

end FitnessCostAndDoseSavings

section TwoCloneSimplexInvariance

/-- Two-clone population state `(S, R)`. -/
structure TwoClonePop where
  S : ℝ
  R : ℝ

/-- Unconditionally positive Patankar single-clone growth/death update. -/
noncomputable def cloneGrowthPatankar (pop_val r_prol r_death dt : ℝ) : ℝ :=
  pop_val * (1 + dt * r_prol) / (1 + dt * r_death)

/-- Discrete Patankar two-clone step with `S → R` stress-induced transition. -/
noncomputable def patankarTwoCloneStep (r_pS r_dS r_pR r_dR mu dt : ℝ)
    (st : TwoClonePop) : TwoClonePop :=
  let S_grow := cloneGrowthPatankar st.S r_pS r_dS dt
  let R_grow := cloneGrowthPatankar st.R r_pR r_dR dt
  let mut_denom := 1 + dt * mu
  { S := S_grow / mut_denom
    R := R_grow + S_grow * (dt * mu) / mut_denom }

/-- Discrete Patankar two-clone trajectory over `t : ℕ`. -/
noncomputable def patankarTwoCloneTraj (r_pS r_dS r_pR r_dR mu dt : ℕ → ℝ) (st0 : TwoClonePop) :
    ℕ → TwoClonePop
  | 0 => st0
  | t + 1 =>
      patankarTwoCloneStep (r_pS t) (r_dS t) (r_pR t) (r_dR t) (mu t) (dt t)
        (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t)

/-- Unconditionally positive exponential two-clone step with `S → R` transition. -/
noncomputable def expTwoCloneStep (r_pS r_dS r_pR r_dR mu dt : ℝ)
    (st : TwoClonePop) : TwoClonePop :=
  let S_grow := st.S * Real.exp (dt * (r_pS - r_dS))
  let R_grow := st.R * Real.exp (dt * (r_pR - r_dR))
  let stay := Real.exp (-(dt * mu))
  { S := S_grow * stay
    R := R_grow + S_grow * (1 - stay) }

/-- Discrete exponential two-clone trajectory over `t : ℕ`. -/
noncomputable def expTwoCloneTraj (r_pS r_dS r_pR r_dR mu dt : ℕ → ℝ) (st0 : TwoClonePop) :
    ℕ → TwoClonePop
  | 0 => st0
  | t + 1 =>
      expTwoCloneStep (r_pS t) (r_dS t) (r_pR t) (r_dR t) (mu t) (dt t)
        (expTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t)

/-- Resistant clone fraction `f_R = R / (S + R)`. -/
noncomputable def resistantFraction (st : TwoClonePop) : ℝ :=
  st.R / (st.S + st.R)

lemma simplex_bounds_of_pos_nonneg {st : TwoClonePop} (hS : 0 < st.S) (hR : 0 ≤ st.R) :
    0 < st.S + st.R ∧
    0 ≤ resistantFraction st ∧
    resistantFraction st ≤ 1 ∧
    resistantFraction st < 1 := by
  have htot : 0 < st.S + st.R := by linarith
  have h0 : 0 ≤ resistantFraction st := by
    unfold resistantFraction
    exact div_nonneg hR htot.le
  have hlt1 : resistantFraction st < 1 := by
    unfold resistantFraction
    exact (div_lt_one htot).mpr (by linarith)
  exact ⟨htot, h0, hlt1.le, hlt1⟩

/--
**Main Theorem 5 (`two_clone_positivity_and_simplex_invariance`)**:
1. Unconditional `S → R` transfer mass conservation, all-time positivity `S_t > 0, R_t ≥ 0`,
   simplex invariance `f_R ∈ [0, 1)`, positive emergence when `R_0 > 0` or `μ_k Δt_k > 0`,
   and zero-mutation boundary stability for the Patankar two-clone discrete update.
2. Exact transfer mass conservation, single-step positivity & simplex invariance, and all-time
   trajectory invariance for the exponential two-clone update.
-/
theorem two_clone_positivity_and_simplex_invariance :
    (∀ (r_pS r_dS r_pR r_dR mu dt : ℝ) (st : TwoClonePop),
      0 ≤ mu → 0 ≤ dt →
      let st' := patankarTwoCloneStep r_pS r_dS r_pR r_dR mu dt st
      st'.S + st'.R =
        cloneGrowthPatankar st.S r_pS r_dS dt + cloneGrowthPatankar st.R r_pR r_dR dt) ∧
    (∀ (st0 : TwoClonePop) (r_pS r_dS r_pR r_dR mu dt : ℕ → ℝ),
      0 < st0.S → 0 ≤ st0.R →
      (∀ t : ℕ, 0 ≤ r_pS t ∧ 0 ≤ r_dS t ∧ 0 ≤ r_pR t ∧ 0 ≤ r_dR t ∧ 0 ≤ mu t ∧ 0 ≤ dt t) →
      let traj := patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0
      (∀ t : ℕ,
        0 < (traj t).S ∧ 0 ≤ (traj t).R ∧ 0 < (traj t).S + (traj t).R ∧
        0 ≤ resistantFraction (traj t) ∧ resistantFraction (traj t) ≤ 1 ∧
        resistantFraction (traj t) < 1) ∧
      (∀ t : ℕ, (0 < st0.R ∨ ∃ k < t, 0 < dt k ∧ 0 < mu k) →
        0 < resistantFraction (traj t)) ∧
      (st0.R = 0 → (∀ t : ℕ, mu t = 0) →
        ∀ t : ℕ, (traj t).R = 0 ∧ resistantFraction (traj t) = 0)) ∧
    (∀ (r_pS r_dS r_pR r_dR mu dt : ℝ) (st : TwoClonePop),
      let st' := expTwoCloneStep r_pS r_dS r_pR r_dR mu dt st
      st'.S + st'.R =
        st.S * Real.exp (dt * (r_pS - r_dS)) + st.R * Real.exp (dt * (r_pR - r_dR))) ∧
    (∀ (r_pS r_dS r_pR r_dR mu dt : ℝ) (st : TwoClonePop),
      0 < st.S → 0 ≤ st.R → 0 ≤ mu → 0 ≤ dt →
      let st' := expTwoCloneStep r_pS r_dS r_pR r_dR mu dt st
      0 < st'.S ∧ 0 ≤ st'.R ∧ 0 < st'.S + st'.R ∧
      0 ≤ resistantFraction st' ∧ resistantFraction st' ≤ 1 ∧ resistantFraction st' < 1) ∧
    (∀ (st0 : TwoClonePop) (r_pS r_dS r_pR r_dR mu dt : ℕ → ℝ),
      0 < st0.S → 0 ≤ st0.R →
      (∀ t : ℕ, 0 ≤ mu t ∧ 0 ≤ dt t) →
      let traj := expTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0
      ∀ t : ℕ,
        0 < (traj t).S ∧ 0 ≤ (traj t).R ∧ 0 < (traj t).S + (traj t).R ∧
        0 ≤ resistantFraction (traj t) ∧ resistantFraction (traj t) ≤ 1 ∧
        resistantFraction (traj t) < 1) := by
  have hexp_step :
      ∀ (r_pS r_dS r_pR r_dR mu dt : ℝ) (st : TwoClonePop),
        0 < st.S → 0 ≤ st.R → 0 ≤ mu → 0 ≤ dt →
        let st' := expTwoCloneStep r_pS r_dS r_pR r_dR mu dt st
        0 < st'.S ∧ 0 ≤ st'.R ∧ 0 < st'.S + st'.R ∧
        0 ≤ resistantFraction st' ∧ resistantFraction st' ≤ 1 ∧ resistantFraction st' < 1 := by
    intro r_pS r_dS r_pR r_dR mu dt st hS hR hmu hdt
    dsimp only [expTwoCloneStep]
    have hSg : 0 < st.S * Real.exp (dt * (r_pS - r_dS)) := mul_pos hS (Real.exp_pos _)
    have hRg : 0 ≤ st.R * Real.exp (dt * (r_pR - r_dR)) := mul_nonneg hR (Real.exp_pos _).le
    have hstay_pos : 0 < Real.exp (-(dt * mu)) := Real.exp_pos _
    have hstay_le1 : Real.exp (-(dt * mu)) ≤ 1 := by
      rw [Real.exp_le_one_iff]
      nlinarith
    have hS' : 0 < st.S * Real.exp (dt * (r_pS - r_dS)) * Real.exp (-(dt * mu)) :=
      mul_pos hSg hstay_pos
    have hR' : 0 ≤ st.R * Real.exp (dt * (r_pR - r_dR)) +
        st.S * Real.exp (dt * (r_pS - r_dS)) * (1 - Real.exp (-(dt * mu))) := by
      have h1 : 0 ≤ 1 - Real.exp (-(dt * mu)) := sub_nonneg.mpr hstay_le1
      have h2 : 0 ≤ st.S * Real.exp (dt * (r_pS - r_dS)) * (1 - Real.exp (-(dt * mu))) :=
        mul_nonneg hSg.le h1
      linarith
    have hsimp := simplex_bounds_of_pos_nonneg
      (st := expTwoCloneStep r_pS r_dS r_pR r_dR mu dt st) hS' hR'
    exact ⟨hS', hR', hsimp.1, hsimp.2.1, hsimp.2.2.1, hsimp.2.2.2⟩
  refine ⟨?_, ?_, ?_, hexp_step, ?_⟩
  · intro r_pS r_dS r_pR r_dR mu dt st hmu hdt
    dsimp only [patankarTwoCloneStep]
    have hden_pos : 0 < 1 + dt * mu := by nlinarith
    field_simp [hden_pos.ne']
    ring
  · intro st0 r_pS r_dS r_pR r_dR mu dt hS0 hR0 hrates
    dsimp only
    have hpos_all : ∀ t : ℕ,
        0 < (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t).S ∧
        0 ≤ (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t).R := by
      intro t
      induction t with
      | zero => exact ⟨hS0, hR0⟩
      | succ t ih =>
          rcases hrates t with ⟨hrpS, hrdS, hrpR, hrdR, hmu, hdt⟩
          have hS_grow : 0 < cloneGrowthPatankar
              (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t).S (r_pS t) (r_dS t) (dt t) := by
            unfold cloneGrowthPatankar
            have hnum : 0 < (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t).S *
                (1 + dt t * r_pS t) := by
              have h1 : 0 < 1 + dt t * r_pS t := by nlinarith
              exact mul_pos ih.1 h1
            have hden : 0 < 1 + dt t * r_dS t := by nlinarith
            exact div_pos hnum hden
          have hR_grow : 0 ≤ cloneGrowthPatankar
              (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t).R (r_pR t) (r_dR t) (dt t) := by
            unfold cloneGrowthPatankar
            have h1 : 0 ≤ 1 + dt t * r_pR t := by nlinarith
            have h2 : 0 < 1 + dt t * r_dR t := by nlinarith
            exact div_nonneg (mul_nonneg ih.2 h1) h2.le
          have hmut_den : 0 < 1 + dt t * mu t := by nlinarith
          change 0 < (patankarTwoCloneStep (r_pS t) (r_dS t) (r_pR t) (r_dR t) (mu t) (dt t)
              (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t)).S ∧
            0 ≤ (patankarTwoCloneStep (r_pS t) (r_dS t) (r_pR t) (r_dR t) (mu t) (dt t)
              (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t)).R
          unfold patankarTwoCloneStep
          refine ⟨div_pos hS_grow hmut_den, ?_⟩
          have htrans : 0 ≤ cloneGrowthPatankar
              (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t).S (r_pS t) (r_dS t) (dt t) *
              (dt t * mu t) / (1 + dt t * mu t) := by
            have hdtmu : 0 ≤ dt t * mu t := mul_nonneg hdt hmu
            exact div_nonneg (mul_nonneg hS_grow.le hdtmu) hmut_den.le
          linarith
    have hinv_all : ∀ t : ℕ,
        0 < (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t).S ∧
        0 ≤ (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t).R ∧
        0 < (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t).S +
            (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t).R ∧
        0 ≤ resistantFraction (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t) ∧
        resistantFraction (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t) ≤ 1 ∧
        resistantFraction (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t) < 1 := by
      intro t
      have ht := hpos_all t
      have hsimp := simplex_bounds_of_pos_nonneg ht.1 ht.2
      exact ⟨ht.1, ht.2, hsimp.1, hsimp.2.1, hsimp.2.2.1, hsimp.2.2.2⟩
    have hR_pos_traj : ∀ t : ℕ,
        (0 < st0.R ∨ ∃ k < t, 0 < dt k ∧ 0 < mu k) →
        0 < (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t).R := by
      intro t
      induction t with
      | zero =>
          rintro (hR0_pos | ⟨k, hk, _⟩)
          · exact hR0_pos
          · exact absurd hk (Nat.not_lt_zero k)
      | succ t ih =>
          intro hcond
          rcases hrates t with ⟨hrpS, hrdS, hrpR, hrdR, hmu, hdt⟩
          have hS_prev := (hpos_all t).1
          have hR_prev := (hpos_all t).2
          have hS_grow : 0 < cloneGrowthPatankar
              (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t).S (r_pS t) (r_dS t) (dt t) := by
            unfold cloneGrowthPatankar
            have hnum : 0 < (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t).S *
                (1 + dt t * r_pS t) := mul_pos hS_prev (by nlinarith)
            exact div_pos hnum (by nlinarith)
          have hR_grow_nonneg : 0 ≤ cloneGrowthPatankar
              (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t).R (r_pR t) (r_dR t) (dt t) := by
            unfold cloneGrowthPatankar
            exact div_nonneg (mul_nonneg hR_prev (by nlinarith)) (by nlinarith)
          have hmut_den : 0 < 1 + dt t * mu t := by nlinarith
          have htrans_nonneg : 0 ≤ cloneGrowthPatankar
              (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t).S (r_pS t) (r_dS t) (dt t) *
              (dt t * mu t) / (1 + dt t * mu t) :=
            div_nonneg (mul_nonneg hS_grow.le (mul_nonneg hdt hmu)) hmut_den.le
          change 0 < (patankarTwoCloneStep (r_pS t) (r_dS t) (r_pR t) (r_dR t) (mu t) (dt t)
              (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t)).R
          unfold patankarTwoCloneStep
          rcases hcond with hR0_pos | ⟨k, hk, hdtk, hmuk⟩
          · have hRt_pos : 0 < (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t).R :=
              ih (Or.inl hR0_pos)
            have hR_grow_pos : 0 < cloneGrowthPatankar
                (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t).R (r_pR t) (r_dR t) (dt t) := by
              unfold cloneGrowthPatankar
              exact div_pos (mul_pos hRt_pos (by nlinarith)) (by nlinarith)
            linarith
          · rcases Nat.lt_succ_iff_lt_or_eq.mp hk with hk_lt | rfl
            · have hRt_pos : 0 < (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t).R :=
                ih (Or.inr ⟨k, hk_lt, hdtk, hmuk⟩)
              have hR_grow_pos : 0 < cloneGrowthPatankar
                  (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t).R (r_pR t) (r_dR t) (dt t) := by
                unfold cloneGrowthPatankar
                exact div_pos (mul_pos hRt_pos (by nlinarith)) (by nlinarith)
              linarith
            · have htrans_pos : 0 < cloneGrowthPatankar
                  (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 k).S (r_pS k) (r_dS k) (dt k) *
                  (dt k * mu k) / (1 + dt k * mu k) :=
                div_pos (mul_pos hS_grow (mul_pos hdtk hmuk)) hmut_den
              linarith
    have hemerg : ∀ t : ℕ, (0 < st0.R ∨ ∃ k < t, 0 < dt k ∧ 0 < mu k) →
        0 < resistantFraction (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t) := by
      intro t hcond
      unfold resistantFraction
      exact div_pos (hR_pos_traj t hcond) (hinv_all t).2.2.1
    have hzero_mut : st0.R = 0 → (∀ t : ℕ, mu t = 0) →
        ∀ t : ℕ, (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t).R = 0 ∧
          resistantFraction (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t) = 0 := by
      intro hR0_eq hmu0 t
      have hR_eq0 : (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t).R = 0 := by
        induction t with
        | zero => exact hR0_eq
        | succ t ih =>
            change (patankarTwoCloneStep (r_pS t) (r_dS t) (r_pR t) (r_dR t) (mu t) (dt t)
                (patankarTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t)).R = 0
            unfold patankarTwoCloneStep cloneGrowthPatankar
            rw [ih, hmu0 t]
            ring
      refine ⟨hR_eq0, ?_⟩
      unfold resistantFraction
      rw [hR_eq0, zero_div]
    exact ⟨hinv_all, hemerg, hzero_mut⟩
  · intro r_pS r_dS r_pR r_dR mu dt st
    dsimp only [expTwoCloneStep]
    ring
  · intro st0 r_pS r_dS r_pR r_dR mu dt hS0 hR0 hmudt
    dsimp only
    intro t
    induction t with
    | zero =>
        have hsimp := simplex_bounds_of_pos_nonneg hS0 hR0
        exact ⟨hS0, hR0, hsimp.1, hsimp.2.1, hsimp.2.2.1, hsimp.2.2.2⟩
    | succ t ih =>
        exact hexp_step (r_pS t) (r_dS t) (r_pR t) (r_dR t) (mu t) (dt t)
          (expTwoCloneTraj r_pS r_dS r_pR r_dR mu dt st0 t)
          ih.1 ih.2.1 (hmudt t).1 (hmudt t).2

end TwoCloneSimplexInvariance

section ClonalEvolutionTANBudgetAndLock

/-- Stage 1 surprise parameters (`eps_raw`: `4`). -/
def clonalStage1SurpriseParams : ℕ := 4

/-- Stage 2 2-head metric attention parameters (`18 + 10 + 20 + 2 = 50`). -/
def clonalStage2AttnParams : ℕ := 50

/-- Stage 3 bias-free surprise modulation parameters (`W_s`: `4 * 4 = 16`). -/
def clonalStage3ModParams : ℕ := 16

/-- Stage 4 base dissipative latent ODE parameters (`272 + 68 + 8 = 348`). -/
def clonalStage4BaseOdeParams : ℕ := 348

/-- Stage 4 branchless FiLM parameters (`2 * 2 * 16 = 64`). -/
def clonalStage4FilmParams : ℕ := 64

/-- Stage 4 total parameters (`348 + 64 = 412`). -/
def clonalStage4TotalParams : ℕ := clonalStage4BaseOdeParams + clonalStage4FilmParams

/-- Stage 5 base readout parameters (`108 + 52 = 160`). -/
def clonalStage5BaseReadoutParams : ℕ := 160

/-- Stage 5 branchless FiLM parameters (`2 * 2 * 12 = 48`). -/
def clonalStage5FilmParams : ℕ := 48

/-- Stage 5 total parameters (`160 + 48 = 208`). -/
def clonalStage5TotalParams : ℕ := clonalStage5BaseReadoutParams + clonalStage5FilmParams

/-- Total trainable parameters of `ClonalEvolutionTANCell` (`690`), strictly `O(1)` in `W`. -/
def clonalEvolutionParamCount (_W : ℕ) : ℕ :=
  clonalStage1SurpriseParams + clonalStage2AttnParams + clonalStage3ModParams +
    clonalStage4TotalParams + clonalStage5TotalParams

/-- General architectural parameter count formula for `ClonalEvolutionTANCell`. -/
def clonalEvolutionParamCountGeneral (d_u d_z n_heads d_v h_state h_ro d_out n_clones _W : ℕ) : ℕ :=
  let d_c := n_heads * d_v
  let d_e := d_u + 2 * d_c + d_z
  d_u +
  (n_heads * ((d_z + d_u + 1) + (d_u + 1) + (d_u * d_v + d_v)) + n_heads) +
  (d_u * d_c) +
  ((d_e * h_state + h_state) + (h_state * d_z + d_z) + 2 * d_z + 2 * n_clones * h_state) +
  (((d_z + d_u) * h_ro + h_ro) + (h_ro * d_out + d_out) + 2 * n_clones * h_ro)

/-- Unconstrained SiLU MLP baseline parameter count (`in_dim = 9 + 4 * W`). -/
def unconstrainedEvolutionParams (W : ℕ) : ℕ :=
  let in_dim := 4 + W * 4 + 4 + 1
  (in_dim * 192 + 192) + (192 * 192 + 192) + (192 * 128 + 128) + (128 * 8 + 8)

/-- FP32 scalar size in bytes (`4`). -/
def fp32Bytes : ℕ := 4

/-- GPU Shared Memory budget per SM (`128 KB = 131,072` bytes). -/
def smem128KBBytes : ℕ := 128 * 1024

/-- `3.5 KB` parameter footprint ceiling (`3,584` bytes). -/
def budget35KBBytes : ℕ := 3584

/-- Branchless FiLM lookup table across `{0: S, 1: R}` for Stage 4 (`16`) and Stage 5 (`12`). -/
structure ClonalFilmLUT where
  gammaState : Fin 2 → Fin 16 → ℝ
  betaState  : Fin 2 → Fin 16 → ℝ
  gammaRo    : Fin 2 → Fin 12 → ℝ
  betaRo     : Fin 2 → Fin 12 → ℝ

/-- SIMT lane register file for `ClonalEvolutionTANCell`. -/
structure ClonalLaneRegs where
  hState : Fin 16 → ℝ
  hRo    : Fin 12 → ℝ
  zState : Fin 4 → ℝ
  logits : Fin 4 → ℝ

/-- SIMT instruction combining an optional branch predicate with register transition. -/
structure SimtClonalInstr where
  cond? : Option (Fin 32 → Bool)
  op    : ClonalFilmLUT → Fin 2 → ClonalLaneRegs → ClonalLaneRegs

/-- Per-instruction active lane mask across a 32-lane SIMT warp. -/
def execMask (_tau : Fin 32 → Fin 2) (instr : SimtClonalInstr) : Fin 32 → Bool :=
  fun lane =>
    match instr.cond? with
    | none => true
    | some pred => pred lane

/-- Single-instruction SIMT warp state transition applying `execMask`. -/
def stepWarp (lut : ClonalFilmLUT) (tau : Fin 32 → Fin 2)
    (instr : SimtClonalInstr) (regs : Fin 32 → ClonalLaneRegs) : Fin 32 → ClonalLaneRegs :=
  fun lane => if execMask tau instr lane then instr.op lut (tau lane) (regs lane) else regs lane

/-- Multi-instruction SIMT warp execution over a program list. -/
def runWarpProgram (lut : ClonalFilmLUT) (tau : Fin 32 → Fin 2) :
    List SimtClonalInstr → (Fin 32 → ClonalLaneRegs) → (Fin 32 → ClonalLaneRegs)
  | [], regs => regs
  | instr :: rest, regs => runWarpProgram lut tau rest (stepWarp lut tau instr regs)

/-- Number of active lanes in a 32-lane SIMT warp mask. -/
def activeLanes (mask : Fin 32 → Bool) : ℕ :=
  ∑ lane : Fin 32, if mask lane then 1 else 0

/-- Number of divergent (masked-off) lanes in a 32-lane SIMT warp. -/
def divergentLanes (mask : Fin 32 → Bool) : ℕ :=
  32 - activeLanes mask

/-- Branchless FiLM affine modulation for Stage 4 (`hState`) and Stage 5 (`hRo`). -/
def filmModulate (lut : ClonalFilmLUT) (c : Fin 2) (regs : ClonalLaneRegs) : ClonalLaneRegs :=
  { regs with
    hState := fun j => lut.gammaState c j * regs.hState j + lut.betaState c j
    hRo := fun j => lut.gammaRo c j * regs.hRo j + lut.betaRo c j }

/-- Branchless FiLM SIMT instruction (`cond? := none`). -/
def filmModulateInstr : SimtClonalInstr :=
  { cond? := none
    op := filmModulate }

lemma activeLanes_branchless (tau : Fin 32 → Fin 2) (instr : SimtClonalInstr)
    (hbranch : instr.cond? = none) :
    activeLanes (execMask tau instr) = 32 ∧ divergentLanes (execMask tau instr) = 0 := by
  have hmask : ∀ lane : Fin 32, execMask tau instr lane = true := by
    intro lane
    unfold execMask
    rw [hbranch]
  have hact : activeLanes (execMask tau instr) = 32 := by
    unfold activeLanes
    calc
      ∑ lane : Fin 32, (if execMask tau instr lane then 1 else 0)
          = ∑ _lane : Fin 32, (1 : ℕ) := by
            apply Finset.sum_congr rfl
            intro lane _
            rw [hmask lane]
            rfl
      _ = 32 := by norm_num
  exact ⟨hact, by unfold divergentLanes; rw [hact]⟩

/-- Analytic softplus activation `softplus(x) = log(1 + exp(x))`. -/
noncomputable def softplus (x : ℝ) : ℝ :=
  Real.log (1 + Real.exp x)

/-- Analytic logistic sigmoid activation `σ(x) = (1 + exp(-x))⁻¹`. -/
noncomputable def sigmoid (x : ℝ) : ℝ :=
  (1 + Real.exp (-x))⁻¹

/-- Analytic hyperbolic tangent `tanh(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))`. -/
noncomputable def tanhReal (x : ℝ) : ℝ :=
  (Real.exp x - Real.exp (-x)) / (Real.exp x + Real.exp (-x))

lemma softplus_pos (x : ℝ) : 0 < softplus x := by
  unfold softplus
  exact Real.log_pos (by linarith [Real.exp_pos x])

lemma sigmoid_pos (x : ℝ) : 0 < sigmoid x := by
  unfold sigmoid
  positivity

lemma sigmoid_lt_one (x : ℝ) : sigmoid x < 1 := by
  unfold sigmoid
  exact inv_lt_one_of_one_lt₀ (by linarith [Real.exp_pos (-x)])

lemma tanhReal_gt_neg_one (x : ℝ) : -1 < tanhReal x := by
  unfold tanhReal
  have hp : 0 < Real.exp x := Real.exp_pos x
  have hn : 0 < Real.exp (-x) := Real.exp_pos (-x)
  rw [lt_div_iff₀ (by linarith)]
  linarith

lemma tanhReal_lt_one (x : ℝ) : tanhReal x < 1 := by
  unfold tanhReal
  have hp : 0 < Real.exp x := Real.exp_pos x
  have hn : 0 < Real.exp (-x) := Real.exp_pos (-x)
  rw [div_lt_one (by linarith)]
  linarith

/-- Physical upper caps and O2 penalty configuration for `ClonalEvolutionTANCell`. -/
structure ClonalCaps where
  V_O2_cap : ℝ
  r_prol_cap : ℝ
  r_death_cap : ℝ
  chi_cap : ℝ
  efflux_o2_penalty : ℝ

/-- Phenotypic parameters read out per cell. -/
structure ClonalPhenotype where
  V_O2 : ℝ
  r_prol : ℝ
  r_death : ℝ
  chi : ℝ

/-- Physics-locked clonal readout with orthogonal MDR fitness cost `κ ∈ [0, 1)`. -/
noncomputable def lockedClonalReadout (caps : ClonalCaps) (kappa : ℝ) (clone : Fin 2)
    (logits : Fin 4 → ℝ) : ClonalPhenotype :=
  let clone_f : ℝ := (clone : ℝ)
  let V_O2_base := caps.V_O2_cap * sigmoid (logits 0)
  let r_prol_base := caps.r_prol_cap * sigmoid (logits 1)
  { V_O2 := min caps.V_O2_cap (V_O2_base * (1 + caps.efflux_o2_penalty * kappa * clone_f))
    r_prol := r_prol_base * (1 - kappa * clone_f)
    r_death := caps.r_death_cap * sigmoid (logits 2)
    chi := caps.chi_cap * tanhReal (logits 3) }

/-- Student `690`-parameter clonal phenotype readout for cell `i`. -/
noncomputable def studentClonalPhenotype {N : ℕ}
    (caps : ClonalCaps) (kappa : ℝ) (clone : Fin N → Fin 2)
    (θ : Fin 690 → ℝ) (logitHead : (Fin 690 → ℝ) → Fin N → Fin 4 → ℝ)
    (i : Fin N) : ClonalPhenotype :=
  lockedClonalReadout caps kappa (clone i) (logitHead θ i)

lemma lockedClonalReadout_bounds (caps : ClonalCaps) (kappa : ℝ) (clone : Fin 2)
    (logits : Fin 4 → ℝ)
    (hV : 0 < caps.V_O2_cap) (hrp : 0 < caps.r_prol_cap)
    (hrd : 0 < caps.r_death_cap) (hchi : 0 < caps.chi_cap)
    (hpen : 0 ≤ caps.efflux_o2_penalty)
    (hk0 : 0 ≤ kappa) (hk1 : kappa < 1) :
    let p := lockedClonalReadout caps kappa clone logits
    0 ≤ p.V_O2 ∧ p.V_O2 ≤ caps.V_O2_cap ∧
    0 < p.r_prol ∧ p.r_prol < caps.r_prol_cap ∧
    0 < p.r_death ∧ p.r_death < caps.r_death_cap ∧
    -caps.chi_cap < p.chi ∧ p.chi < caps.chi_cap := by
  dsimp only [lockedClonalReadout]
  have hs0 := sigmoid_pos (logits 0)
  have hs1 := sigmoid_pos (logits 1)
  have hs1' := sigmoid_lt_one (logits 1)
  have hs2 := sigmoid_pos (logits 2)
  have hs2' := sigmoid_lt_one (logits 2)
  have ht3_neg := tanhReal_gt_neg_one (logits 3)
  have ht3_pos := tanhReal_lt_one (logits 3)
  have hcl_nonneg : (0 : ℝ) ≤ (clone : ℝ) := Nat.cast_nonneg _
  have hcl_le1 : (clone : ℝ) ≤ 1 := by
    have hval : (clone : ℕ) ≤ 1 := Nat.le_of_lt_succ clone.isLt
    exact_mod_cast hval
  have hVbase_pos : 0 < caps.V_O2_cap * sigmoid (logits 0) := mul_pos hV hs0
  have hfac_nonneg : 0 ≤ 1 + caps.efflux_o2_penalty * kappa * (clone : ℝ) := by
    have h1 : 0 ≤ caps.efflux_o2_penalty * kappa * (clone : ℝ) :=
      mul_nonneg (mul_nonneg hpen hk0) hcl_nonneg
    linarith
  have hV_nonneg : 0 ≤ min caps.V_O2_cap
      (caps.V_O2_cap * sigmoid (logits 0) * (1 + caps.efflux_o2_penalty * kappa * (clone : ℝ))) :=
    le_min hV.le (mul_nonneg hVbase_pos.le hfac_nonneg)
  have hV_le : min caps.V_O2_cap
      (caps.V_O2_cap * sigmoid (logits 0) * (1 + caps.efflux_o2_penalty * kappa * (clone : ℝ))) ≤
      caps.V_O2_cap := min_le_left _ _
  have h1mk_pos : 0 < 1 - kappa * (clone : ℝ) := by
    have hle : kappa * (clone : ℝ) ≤ kappa * 1 := mul_le_mul_of_nonneg_left hcl_le1 hk0
    linarith
  have h1mk_le1 : 1 - kappa * (clone : ℝ) ≤ 1 := by
    have hnn : 0 ≤ kappa * (clone : ℝ) := mul_nonneg hk0 hcl_nonneg
    linarith
  have hrp_base_pos : 0 < caps.r_prol_cap * sigmoid (logits 1) := mul_pos hrp hs1
  have hrp_base_lt : caps.r_prol_cap * sigmoid (logits 1) < caps.r_prol_cap := by
    calc
      caps.r_prol_cap * sigmoid (logits 1) < caps.r_prol_cap * 1 :=
        mul_lt_mul_of_pos_left hs1' hrp
      _ = caps.r_prol_cap := mul_one _
  have hrp_pos : 0 < caps.r_prol_cap * sigmoid (logits 1) * (1 - kappa * (clone : ℝ)) :=
    mul_pos hrp_base_pos h1mk_pos
  have hrp_lt : caps.r_prol_cap * sigmoid (logits 1) * (1 - kappa * (clone : ℝ)) <
      caps.r_prol_cap := by
    have hle : caps.r_prol_cap * sigmoid (logits 1) * (1 - kappa * (clone : ℝ)) ≤
        caps.r_prol_cap * sigmoid (logits 1) * 1 :=
      mul_le_mul_of_nonneg_left h1mk_le1 hrp_base_pos.le
    linarith
  have hrd_pos : 0 < caps.r_death_cap * sigmoid (logits 2) := mul_pos hrd hs2
  have hrd_lt : caps.r_death_cap * sigmoid (logits 2) < caps.r_death_cap := by
    calc
      caps.r_death_cap * sigmoid (logits 2) < caps.r_death_cap * 1 :=
        mul_lt_mul_of_pos_left hs2' hrd
      _ = caps.r_death_cap := mul_one _
  have hchi_gt : -caps.chi_cap < caps.chi_cap * tanhReal (logits 3) := by
    calc
      -caps.chi_cap = caps.chi_cap * (-1) := by ring
      _ < caps.chi_cap * tanhReal (logits 3) := mul_lt_mul_of_pos_left ht3_neg hchi
  have hchi_lt : caps.chi_cap * tanhReal (logits 3) < caps.chi_cap := by
    calc
      caps.chi_cap * tanhReal (logits 3) < caps.chi_cap * 1 :=
        mul_lt_mul_of_pos_left ht3_pos hchi
      _ = caps.chi_cap := mul_one _
  exact ⟨hV_nonneg, hV_le, hrp_pos, hrp_lt, hrd_pos, hrd_lt, hchi_gt, hchi_lt⟩

/-- Positive-part uptake operator `V_+ = max(V_O2, 0)`. -/
def vPos (v : ℝ) : ℝ := max v 0

/-- Negative-part uptake operator `V_- = max(-V_O2, 0)`. -/
def vNeg (v : ℝ) : ℝ := max (-v) 0

/-- Patankar-IMEX Red-Black Gauss-Seidel single interior node update. -/
noncomputable def patankarNodeUpdate
    (c_prev c_ext dt_sub gamma kappa_c alpha_c s_c_neg : ℝ)
    (c_nbr : Fin 4 → ℝ) : ℝ :=
  (c_prev + dt_sub * (gamma * c_ext + s_c_neg) + alpha_c * ∑ k : Fin 4, c_nbr k) /
    (1 + dt_sub * (gamma + kappa_c) + 4 * alpha_c)

/-- Explicit positive nutrient-creation source `s_{c,-}` at a grid node driven by cells. -/
noncomputable def nodeNegativeSource {N : ℕ}
    (phenos : Fin N → ClonalPhenotype)
    (cicW w_cell c_cell : Fin N → ℝ) (K_m : ℝ) : ℝ :=
  min 20 (max 0 (∑ i : Fin N,
    cicW i * w_cell i * (vNeg (phenos i).V_O2 * c_cell i / (K_m + c_cell i))))

/-- Implicit sink coefficient `κ_c` at a grid node driven by cells. -/
noncomputable def nodePositiveSink {N : ℕ}
    (phenos : Fin N → ClonalPhenotype)
    (cicW w_cell c_cell : Fin N → ℝ) (K_m : ℝ) : ℝ :=
  ∑ i : Fin N, cicW i * w_cell i * (vPos (phenos i).V_O2 / (K_m + c_cell i))

/-- Recursive maximum of a non-empty `Fin (M + 1) → ℝ` grid field. -/
def finGridMax : {m : ℕ} → (Fin (m + 1) → ℝ) → ℝ
  | 0, f => f 0
  | _ + 1, f => max (f 0) (finGridMax (fun k => f k.succ))

/-- Recursive minimum of a non-empty `Fin (M + 1) → ℝ` grid field. -/
def finGridMin : {m : ℕ} → (Fin (m + 1) → ℝ) → ℝ
  | 0, f => f 0
  | _ + 1, f => min (f 0) (finGridMin (fun k => f k.succ))

lemma finGridMax_le {m : ℕ} {f : Fin (m + 1) → ℝ} {B : ℝ}
    (hf : ∀ a : Fin (m + 1), f a ≤ B) : finGridMax f ≤ B := by
  induction m with
  | zero => exact hf 0
  | succ _ ih =>
      unfold finGridMax
      exact max_le (hf 0) (ih (fun j => hf j.succ))

lemma le_finGridMin {m : ℕ} {f : Fin (m + 1) → ℝ} {B : ℝ}
    (hf : ∀ a : Fin (m + 1), B ≤ f a) : B ≤ finGridMin f := by
  induction m with
  | zero => exact hf 0
  | succ _ ih =>
      unfold finGridMin
      exact le_min (hf 0) (ih (fun j => hf j.succ))

lemma patankarNodeUpdate_box_invariant
    {c_prev c_ext dt_sub gamma kappa_c alpha_c c_max : ℝ}
    {c_nbr : Fin 4 → ℝ}
    (hdt : 0 < dt_sub)
    (hgamma : 0 ≤ gamma)
    (hkappa : 0 ≤ kappa_c)
    (halpha : 0 ≤ alpha_c)
    (hc_prev : 0 ≤ c_prev ∧ c_prev ≤ c_max)
    (hc_ext : 0 ≤ c_ext ∧ c_ext ≤ c_max)
    (hc_nbr : ∀ k : Fin 4, 0 ≤ c_nbr k ∧ c_nbr k ≤ c_max) :
    0 ≤ patankarNodeUpdate c_prev c_ext dt_sub gamma kappa_c alpha_c 0 c_nbr ∧
    patankarNodeUpdate c_prev c_ext dt_sub gamma kappa_c alpha_c 0 c_nbr ≤ c_max := by
  unfold patankarNodeUpdate
  have hden_pos : 0 < 1 + dt_sub * (gamma + kappa_c) + 4 * alpha_c := by
    have h1 : 0 ≤ dt_sub * (gamma + kappa_c) := mul_nonneg hdt.le (add_nonneg hgamma hkappa)
    linarith
  have hsum_nonneg : 0 ≤ ∑ k : Fin 4, c_nbr k :=
    Finset.sum_nonneg (fun k _ => (hc_nbr k).1)
  have hsum_le : ∑ k : Fin 4, c_nbr k ≤ 4 * c_max := by
    calc
      ∑ k : Fin 4, c_nbr k ≤ ∑ _k : Fin 4, c_max :=
        Finset.sum_le_sum (fun k _ => (hc_nbr k).2)
      _ = 4 * c_max := by norm_num
  have hnum_nonneg :
      0 ≤ c_prev + dt_sub * (gamma * c_ext + 0) + alpha_c * ∑ k : Fin 4, c_nbr k := by
    have h1 : 0 ≤ dt_sub * (gamma * c_ext + 0) :=
      mul_nonneg hdt.le (by nlinarith [hgamma, hc_ext.1])
    have h2 : 0 ≤ alpha_c * ∑ k : Fin 4, c_nbr k := mul_nonneg halpha hsum_nonneg
    linarith [hc_prev.1]
  have hc_max_nonneg : 0 ≤ c_max := le_trans hc_prev.1 hc_prev.2
  have hnum_le :
      c_prev + dt_sub * (gamma * c_ext + 0) + alpha_c * ∑ k : Fin 4, c_nbr k ≤
        (1 + dt_sub * (gamma + kappa_c) + 4 * alpha_c) * c_max := by
    have h_ext_term : dt_sub * (gamma * c_ext + 0) ≤ dt_sub * (gamma * c_max) := by
      have hg_nonneg : 0 ≤ dt_sub * gamma := mul_nonneg hdt.le hgamma
      calc
        dt_sub * (gamma * c_ext + 0) = (dt_sub * gamma) * c_ext := by ring
        _ ≤ (dt_sub * gamma) * c_max := mul_le_mul_of_nonneg_left hc_ext.2 hg_nonneg
        _ = dt_sub * (gamma * c_max) := by ring
    have h_nbr_term : alpha_c * ∑ k : Fin 4, c_nbr k ≤ alpha_c * (4 * c_max) :=
      mul_le_mul_of_nonneg_left hsum_le halpha
    have h_kap_term : 0 ≤ dt_sub * kappa_c * c_max :=
      mul_nonneg (mul_nonneg hdt.le hkappa) hc_max_nonneg
    linarith [hc_prev.2]
  exact ⟨div_nonneg hnum_nonneg hden_pos.le,
    (div_le_iff₀ hden_pos).2 (by rw [mul_comm c_max _]; exact hnum_le)⟩

/-- Exact conservation, box-invariance, and phenotype-cap residual `R_cons`. -/
noncomputable def evolutionRCons {N M : ℕ}
    (caps : ClonalCaps) (phenos : Fin N → ClonalPhenotype)
    (c_next p_next : Fin (M + 1) → ℝ) (c_max p_max : ℝ) : ℝ :=
  (∑ i : Fin N, if (phenos i).V_O2 < 0 then (1 : ℝ) else 0) / (N : ℝ) +
  max 0 (finGridMax c_next / c_max - 1) +
  max 0 (finGridMax p_next / p_max - 1) +
  max 0 (max (-finGridMin c_next) (-finGridMin p_next)) +
  (∑ i : Fin N,
    ((if (phenos i).r_prol < 0 then (1 : ℝ) else 0) +
     (if (phenos i).r_death < 0 then (1 : ℝ) else 0) +
     (if caps.V_O2_cap < (phenos i).V_O2 then (1 : ℝ) else 0) +
     (if caps.r_prol_cap < (phenos i).r_prol then (1 : ℝ) else 0) +
     (if caps.r_death_cap < (phenos i).r_death then (1 : ℝ) else 0) +
     (if caps.chi_cap < |(phenos i).chi| then (1 : ℝ) else 0))) / (N : ℝ)

/--
**Main Theorem 6 (`clonal_evolution_tan_budget_and_lock`)**:
1. Exact `ClonalEvolutionTANCell` budget (`4 + 50 + 16 + 412 + 208 = 690` params, `600 ≤ 690 ≤ 850`,
   `2760` B FP32 `< 3.5 KB` and `< 2.2%` of 128 KB GPU SMEM, `O(1)`-in-`W`, vs `68552` MLP params).
2. Branchless SIMT FiLM across `{0: S, 1: R}`: `activeLanes = 32` and `divergentLanes = 0` for any
   mixed warp assignment `τ : Fin 32 → Fin 2`, with exact affine FiLM evaluation.
3. Softplus/sigmoid/tanh physics locks yield exact Patankar box invariance (`s_{c,-} = 0`,
   `c_next ∈ [0, c_max]`, `p_next ∈ [0, p_max]`) and exact `evolutionRCons = 0`, alongside an
   explicit unconstrained counterexample with `V_O2 < 0` yielding `0 < evolutionRCons`.
-/
theorem clonal_evolution_tan_budget_and_lock :
    (clonalStage1SurpriseParams = 4 ∧
      clonalStage2AttnParams = 50 ∧
      clonalStage3ModParams = 16 ∧
      clonalStage4TotalParams = 412 ∧
      clonalStage5TotalParams = 208 ∧
      clonalEvolutionParamCount 5 = 690 ∧
      600 ≤ clonalEvolutionParamCount 5 ∧
      clonalEvolutionParamCount 5 ≤ 850 ∧
      clonalEvolutionParamCountGeneral 4 4 2 2 16 12 4 2 5 = 690 ∧
      (∀ W₁ W₂ : ℕ, clonalEvolutionParamCount W₁ = clonalEvolutionParamCount W₂) ∧
      clonalEvolutionParamCount 5 * fp32Bytes = 2760 ∧
      2760 < budget35KBBytes ∧
      2760 * 1000 < 22 * smem128KBBytes ∧
      unconstrainedEvolutionParams 5 = 68552 ∧
      (∀ W : ℕ, unconstrainedEvolutionParams W = 64712 + 768 * W)) ∧
    (∀ (tau : Fin 32 → Fin 2) (lut : ClonalFilmLUT) (regs : Fin 32 → ClonalLaneRegs),
      (∀ instr : SimtClonalInstr, instr.cond? = none →
        activeLanes (execMask tau instr) = 32 ∧
        divergentLanes (execMask tau instr) = 0 ∧
        (∀ lane : Fin 32, stepWarp lut tau instr regs lane = instr.op lut (tau lane) (regs lane))) ∧
      (activeLanes (execMask tau filmModulateInstr) = 32 ∧
        divergentLanes (execMask tau filmModulateInstr) = 0) ∧
      (∀ lane : Fin 32, ∀ j : Fin 16,
        (stepWarp lut tau filmModulateInstr regs lane).hState j =
          lut.gammaState (tau lane) j * (regs lane).hState j + lut.betaState (tau lane) j) ∧
      (∀ lane : Fin 32, ∀ j : Fin 12,
        (stepWarp lut tau filmModulateInstr regs lane).hRo j =
          lut.gammaRo (tau lane) j * (regs lane).hRo j + lut.betaRo (tau lane) j)) ∧
    ((∀ x : ℝ, 0 < softplus x ∧ 0 < sigmoid x ∧ sigmoid x < 1 ∧
        -1 < tanhReal x ∧ tanhReal x < 1) ∧
      (∀ {N M : ℕ} (caps : ClonalCaps) (kappa : ℝ)
        (clone : Fin N → Fin 2) (θ : Fin 690 → ℝ)
        (logitHead : (Fin 690 → ℝ) → Fin N → Fin 4 → ℝ)
        (cicW : Fin (M + 1) → Fin N → ℝ)
        (w_cell c_cell : Fin N → ℝ)
        (K_m dt_sub c_ext p_ext alpha_c c_max p_max : ℝ)
        (gamma_c gamma_p kappa_p c_prev p_prev : Fin (M + 1) → ℝ)
        (c_nbr p_nbr : Fin (M + 1) → Fin 4 → ℝ),
        0 < caps.V_O2_cap → 0 < caps.r_prol_cap →
        0 < caps.r_death_cap → 0 < caps.chi_cap →
        0 ≤ caps.efflux_o2_penalty → 0 ≤ kappa → kappa < 1 →
        0 < K_m → 0 < dt_sub → 0 < c_max → 0 < p_max → 0 ≤ alpha_c →
        (∀ a : Fin (M + 1), ∀ i : Fin N, 0 ≤ cicW a i) →
        (∀ i : Fin N, 0 ≤ w_cell i) →
        (∀ i : Fin N, 0 ≤ c_cell i) →
        (∀ a : Fin (M + 1), 0 ≤ gamma_c a) →
        (∀ a : Fin (M + 1), 0 ≤ gamma_p a) →
        (∀ a : Fin (M + 1), 0 ≤ kappa_p a) →
        (∀ a : Fin (M + 1), 0 ≤ c_prev a ∧ c_prev a ≤ c_max) →
        (0 ≤ c_ext ∧ c_ext ≤ c_max) →
        (∀ a : Fin (M + 1), ∀ k : Fin 4, 0 ≤ c_nbr a k ∧ c_nbr a k ≤ c_max) →
        (∀ a : Fin (M + 1), 0 ≤ p_prev a ∧ p_prev a ≤ p_max) →
        (0 ≤ p_ext ∧ p_ext ≤ p_max) →
        (∀ a : Fin (M + 1), ∀ k : Fin 4, 0 ≤ p_nbr a k ∧ p_nbr a k ≤ p_max) →
        let phenos := studentClonalPhenotype caps kappa clone θ logitHead
        let s_c_neg := fun a : Fin (M + 1) =>
          nodeNegativeSource phenos (cicW a) w_cell c_cell K_m
        let kappa_c := fun a : Fin (M + 1) =>
          nodePositiveSink phenos (cicW a) w_cell c_cell K_m
        let c_next := fun a : Fin (M + 1) =>
          patankarNodeUpdate (c_prev a) c_ext dt_sub (gamma_c a) (kappa_c a)
            alpha_c (s_c_neg a) (c_nbr a)
        let p_next := fun a : Fin (M + 1) =>
          patankarNodeUpdate (p_prev a) p_ext dt_sub (gamma_p a) (kappa_p a) alpha_c 0 (p_nbr a)
        (∀ i : Fin N,
          0 ≤ (phenos i).V_O2 ∧ (phenos i).V_O2 ≤ caps.V_O2_cap ∧
          0 < (phenos i).r_prol ∧ (phenos i).r_prol < caps.r_prol_cap ∧
          0 < (phenos i).r_death ∧ (phenos i).r_death < caps.r_death_cap ∧
          -caps.chi_cap < (phenos i).chi ∧ (phenos i).chi < caps.chi_cap) ∧
        (∀ a : Fin (M + 1), s_c_neg a = 0 ∧ 0 ≤ c_next a ∧ c_next a ≤ c_max ∧
          0 ≤ p_next a ∧ p_next a ≤ p_max) ∧
        evolutionRCons caps phenos c_next p_next c_max p_max = 0) ∧
      (∀ {M : ℕ} (caps : ClonalCaps) (badPhenos : Fin 1 → ClonalPhenotype)
        (c_next p_next : Fin (M + 1) → ℝ) (c_max p_max : ℝ),
        (badPhenos 0).V_O2 < 0 →
        0 < evolutionRCons caps badPhenos c_next p_next c_max p_max)) := by
  refine ⟨?_, ?_, ?_⟩
  · refine ⟨rfl, rfl, rfl, rfl, rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · norm_num [clonalEvolutionParamCount, clonalStage1SurpriseParams, clonalStage2AttnParams,
        clonalStage3ModParams, clonalStage4TotalParams, clonalStage4BaseOdeParams,
        clonalStage4FilmParams, clonalStage5TotalParams, clonalStage5BaseReadoutParams,
        clonalStage5FilmParams]
    · norm_num [clonalEvolutionParamCount, clonalStage1SurpriseParams, clonalStage2AttnParams,
        clonalStage3ModParams, clonalStage4TotalParams, clonalStage4BaseOdeParams,
        clonalStage4FilmParams, clonalStage5TotalParams, clonalStage5BaseReadoutParams,
        clonalStage5FilmParams]
    · norm_num [clonalEvolutionParamCount, clonalStage1SurpriseParams, clonalStage2AttnParams,
        clonalStage3ModParams, clonalStage4TotalParams, clonalStage4BaseOdeParams,
        clonalStage4FilmParams, clonalStage5TotalParams, clonalStage5BaseReadoutParams,
        clonalStage5FilmParams]
    · norm_num [clonalEvolutionParamCountGeneral]
    · intro W₁ W₂
      rfl
    · norm_num [clonalEvolutionParamCount, clonalStage1SurpriseParams, clonalStage2AttnParams,
        clonalStage3ModParams, clonalStage4TotalParams, clonalStage4BaseOdeParams,
        clonalStage4FilmParams, clonalStage5TotalParams, clonalStage5BaseReadoutParams,
        clonalStage5FilmParams, fp32Bytes]
    · norm_num [budget35KBBytes]
    · norm_num [smem128KBBytes]
    · norm_num [unconstrainedEvolutionParams]
    · intro W
      unfold unconstrainedEvolutionParams
      ring
  · intro tau lut regs
    refine ⟨?_, activeLanes_branchless tau filmModulateInstr rfl, ?_, ?_⟩
    · intro instr hbranch
      have hact := activeLanes_branchless tau instr hbranch
      refine ⟨hact.1, hact.2, ?_⟩
      intro lane
      have hm : execMask tau instr lane = true := by
        unfold execMask
        rw [hbranch]
      unfold stepWarp
      rw [hm]
      rfl
    · intro lane j
      have hm : execMask tau filmModulateInstr lane = true := rfl
      unfold stepWarp
      rw [hm]
      rfl
    · intro lane j
      have hm : execMask tau filmModulateInstr lane = true := rfl
      unfold stepWarp
      rw [hm]
      rfl
  · refine ⟨?_, ?_, ?_⟩
    · intro x
      exact ⟨softplus_pos x, sigmoid_pos x, sigmoid_lt_one x,
        tanhReal_gt_neg_one x, tanhReal_lt_one x⟩
    · intro N M caps kappa clone θ logitHead cicW w_cell c_cell K_m dt_sub c_ext p_ext
        alpha_c c_max p_max gamma_c gamma_p kappa_p c_prev p_prev c_nbr p_nbr
        hV hprol hdeath hchi hpen hk0 hk1 hKm hdt hcmax hpmax halpha
        hcic hw hccell hgc hgp hkp hcprev hcext hcnbr hpprev hpext hpnbr
      dsimp only
      set phenos : Fin N → ClonalPhenotype := studentClonalPhenotype caps kappa clone θ logitHead
      have hbounds : ∀ i : Fin N,
          0 ≤ (phenos i).V_O2 ∧ (phenos i).V_O2 ≤ caps.V_O2_cap ∧
          0 < (phenos i).r_prol ∧ (phenos i).r_prol < caps.r_prol_cap ∧
          0 < (phenos i).r_death ∧ (phenos i).r_death < caps.r_death_cap ∧
          -caps.chi_cap < (phenos i).chi ∧ (phenos i).chi < caps.chi_cap :=
        fun i => lockedClonalReadout_bounds caps kappa (clone i) (logitHead θ i)
          hV hprol hdeath hchi hpen hk0 hk1
      have hs_zero : ∀ a : Fin (M + 1),
          nodeNegativeSource phenos (cicW a) w_cell c_cell K_m = 0 := by
        intro a
        unfold nodeNegativeSource
        have hsum : ∑ i : Fin N,
            cicW a i * w_cell i * (vNeg (phenos i).V_O2 * c_cell i / (K_m + c_cell i)) = 0 := by
          apply Finset.sum_eq_zero
          intro i _
          have hv0 : vNeg (phenos i).V_O2 = 0 := by
            unfold vNeg
            exact max_eq_right (by linarith [(hbounds i).1])
          rw [hv0]
          ring
        rw [hsum]
        norm_num
      have hkc_nonneg : ∀ a : Fin (M + 1),
          0 ≤ nodePositiveSink phenos (cicW a) w_cell c_cell K_m := by
        intro a
        unfold nodePositiveSink
        apply Finset.sum_nonneg
        intro i _
        have hden : 0 < K_m + c_cell i := by linarith [hKm, hccell i]
        have hvpos : 0 ≤ vPos (phenos i).V_O2 := le_max_right _ _
        exact mul_nonneg (mul_nonneg (hcic a i) (hw i)) (div_nonneg hvpos hden.le)
      have hc_box : ∀ a : Fin (M + 1),
          0 ≤ patankarNodeUpdate (c_prev a) c_ext dt_sub (gamma_c a)
            (nodePositiveSink phenos (cicW a) w_cell c_cell K_m) alpha_c
            (nodeNegativeSource phenos (cicW a) w_cell c_cell K_m) (c_nbr a) ∧
          patankarNodeUpdate (c_prev a) c_ext dt_sub (gamma_c a)
            (nodePositiveSink phenos (cicW a) w_cell c_cell K_m) alpha_c
            (nodeNegativeSource phenos (cicW a) w_cell c_cell K_m) (c_nbr a) ≤ c_max := by
        intro a
        rw [hs_zero a]
        exact patankarNodeUpdate_box_invariant hdt (hgc a) (hkc_nonneg a) halpha
          (hcprev a) hcext (hcnbr a)
      have hp_box : ∀ a : Fin (M + 1),
          0 ≤ patankarNodeUpdate (p_prev a) p_ext dt_sub (gamma_p a)
            (kappa_p a) alpha_c 0 (p_nbr a) ∧
          patankarNodeUpdate (p_prev a) p_ext dt_sub (gamma_p a)
            (kappa_p a) alpha_c 0 (p_nbr a) ≤ p_max :=
        fun a => patankarNodeUpdate_box_invariant hdt (hgp a) (hkp a) halpha
          (hpprev a) hpext (hpnbr a)
      refine ⟨hbounds, fun a => ⟨hs_zero a, (hc_box a).1, (hc_box a).2,
        (hp_box a).1, (hp_box a).2⟩, ?_⟩
      unfold evolutionRCons
      have hV_zero : ∑ i : Fin N, (if (phenos i).V_O2 < 0 then (1 : ℝ) else 0) = 0 := by
        apply Finset.sum_eq_zero
        intro i _
        have hnot : ¬ (phenos i).V_O2 < 0 := not_lt.mpr (hbounds i).1
        simp [hnot]
      have hrate_zero :
          ∑ i : Fin N,
            ((if (phenos i).r_prol < 0 then (1 : ℝ) else 0) +
             (if (phenos i).r_death < 0 then (1 : ℝ) else 0) +
             (if caps.V_O2_cap < (phenos i).V_O2 then (1 : ℝ) else 0) +
             (if caps.r_prol_cap < (phenos i).r_prol then (1 : ℝ) else 0) +
             (if caps.r_death_cap < (phenos i).r_death then (1 : ℝ) else 0) +
             (if caps.chi_cap < |(phenos i).chi| then (1 : ℝ) else 0)) = 0 := by
        apply Finset.sum_eq_zero
        intro i _
        have hb := hbounds i
        have h1 : ¬ (phenos i).r_prol < 0 := not_lt.mpr hb.2.2.1.le
        have h2 : ¬ (phenos i).r_death < 0 := not_lt.mpr hb.2.2.2.2.1.le
        have h3 : ¬ caps.V_O2_cap < (phenos i).V_O2 := not_lt.mpr hb.2.1
        have h4 : ¬ caps.r_prol_cap < (phenos i).r_prol := not_lt.mpr hb.2.2.2.1.le
        have h5 : ¬ caps.r_death_cap < (phenos i).r_death := not_lt.mpr hb.2.2.2.2.2.1.le
        have h6 : ¬ caps.chi_cap < |(phenos i).chi| := by
          rw [not_lt, abs_le]
          exact ⟨hb.2.2.2.2.2.2.1.le, hb.2.2.2.2.2.2.2.le⟩
        simp [h1, h2, h3, h4, h5, h6]
      have hc_div_le : finGridMax (fun a => patankarNodeUpdate (c_prev a) c_ext dt_sub (gamma_c a)
          (nodePositiveSink phenos (cicW a) w_cell c_cell K_m) alpha_c
          (nodeNegativeSource phenos (cicW a) w_cell c_cell K_m) (c_nbr a)) / c_max - 1 ≤ 0 := by
        have hm : finGridMax (fun a => patankarNodeUpdate (c_prev a) c_ext dt_sub (gamma_c a)
            (nodePositiveSink phenos (cicW a) w_cell c_cell K_m) alpha_c
            (nodeNegativeSource phenos (cicW a) w_cell c_cell K_m) (c_nbr a)) ≤ c_max :=
          finGridMax_le (fun a => (hc_box a).2)
        have : _ / c_max ≤ 1 := (div_le_one hcmax).2 hm
        linarith
      have hp_div_le : finGridMax (fun a => patankarNodeUpdate (p_prev a) p_ext dt_sub (gamma_p a)
          (kappa_p a) alpha_c 0 (p_nbr a)) / p_max - 1 ≤ 0 := by
        have hm : finGridMax (fun a => patankarNodeUpdate (p_prev a) p_ext dt_sub (gamma_p a)
            (kappa_p a) alpha_c 0 (p_nbr a)) ≤ p_max :=
          finGridMax_le (fun a => (hp_box a).2)
        have : _ / p_max ≤ 1 := (div_le_one hpmax).2 hm
        linarith
      have hc_min_nonneg : 0 ≤ finGridMin (fun a => patankarNodeUpdate (c_prev a) c_ext dt_sub
          (gamma_c a) (nodePositiveSink phenos (cicW a) w_cell c_cell K_m) alpha_c
          (nodeNegativeSource phenos (cicW a) w_cell c_cell K_m) (c_nbr a)) :=
        le_finGridMin (fun a => (hc_box a).1)
      have hp_min_nonneg : 0 ≤ finGridMin (fun a => patankarNodeUpdate (p_prev a) p_ext dt_sub
          (gamma_p a) (kappa_p a) alpha_c 0 (p_nbr a)) :=
        le_finGridMin (fun a => (hp_box a).1)
      have hpos_viol : max 0 (max
          (-finGridMin (fun a => patankarNodeUpdate (c_prev a) c_ext dt_sub (gamma_c a)
            (nodePositiveSink phenos (cicW a) w_cell c_cell K_m) alpha_c
            (nodeNegativeSource phenos (cicW a) w_cell c_cell K_m) (c_nbr a)))
          (-finGridMin (fun a => patankarNodeUpdate (p_prev a) p_ext dt_sub (gamma_p a)
            (kappa_p a) alpha_c 0 (p_nbr a)))) = 0 :=
        max_eq_left (max_le (by linarith) (by linarith))
      rw [hV_zero, hrate_zero, max_eq_left hc_div_le, max_eq_left hp_div_le, hpos_viol]
      simp
    · intro M caps badPhenos c_next p_next c_max p_max hbad
      unfold evolutionRCons
      have hV_term : (∑ i : Fin 1, if (badPhenos i).V_O2 < 0 then (1 : ℝ) else 0) /
          ((1 : ℕ) : ℝ) = 1 := by
        rw [Fin.sum_univ_one]
        simp [hbad]
      have h1 : 0 ≤ max 0 (finGridMax c_next / c_max - 1) := le_max_left _ _
      have h2 : 0 ≤ max 0 (finGridMax p_next / p_max - 1) := le_max_left _ _
      have h3 : 0 ≤ max 0 (max (-finGridMin c_next) (-finGridMin p_next)) := le_max_left _ _
      have h4 : 0 ≤ (∑ i : Fin 1,
          ((if (badPhenos i).r_prol < 0 then (1 : ℝ) else 0) +
           (if (badPhenos i).r_death < 0 then (1 : ℝ) else 0) +
           (if caps.V_O2_cap < (badPhenos i).V_O2 then (1 : ℝ) else 0) +
           (if caps.r_prol_cap < (badPhenos i).r_prol then (1 : ℝ) else 0) +
           (if caps.r_death_cap < (badPhenos i).r_death then (1 : ℝ) else 0) +
           (if caps.chi_cap < |(badPhenos i).chi| then (1 : ℝ) else 0))) / ((1 : ℕ) : ℝ) := by
        apply div_nonneg _ (Nat.cast_nonneg 1)
        apply Finset.sum_nonneg
        intro _ _
        positivity
      linarith

end ClonalEvolutionTANBudgetAndLock

#print axioms mtd_competitive_release_rate_acceleration
#print axioms adaptive_therapy_strict_ttp_extension
#print axioms fitness_cost_drug_holiday_suppression
#print axioms adaptive_duty_cycle_dose_savings
#print axioms two_clone_positivity_and_simplex_invariance
#print axioms clonal_evolution_tan_budget_and_lock

end TANTissue.EvolutionaryAdaptiveTherapy
