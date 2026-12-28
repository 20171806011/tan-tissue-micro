import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Base
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.GCongr

/-!
# Module 10: Warburg Metabolism, Henderson-Hasselbalch Ion Trapping & PK

Formalizes Phase 1b mathematical guarantees (`research_phase1b_metabolism/`):

1. `warburg_stoichiometry_nonneg_and_zero_at_zero_glc`:
   Pasteur/Warburg factor bounds, hypoxic amplification (strict decrease in `c`),
   stoichiometric acid flux bounds `0 ≤ J_acid ≤ 2 * V_Glc`, and zero acid creation at `g = 0`.
2. `henderson_hasselbalch_weak_base_ion_trapping_monotone`:
   Positivity, strict monotonicity in extracellular `pH_e`, and acidic tumor-core trapping (`< 1`)
   for the weak-base permeability partition `phi_base`.
3. `henderson_hasselbalch_weak_acid_opposite_monotonicity`:
   Positivity, strict anti-monotonicity in `pH_e`, and acidic uptake enhancement (`> 1`)
   for the weak-acid permeability partition `phi_acid`.
4. `doxorubicin_acidosis_suppression_bound`:
   Exact quantitative bound at Doxorubicin defaults (`pKa = 8.4`, `pHi = 7.2`, `pHe = 6.2`),
   proving `phi_base < 1 / 9 < 2 / 15` (`> 88%` suppression).
5. `acid_patankar_nonneg_and_ph_bounded_above`:
   Unconditional non-negativity of the Patankar-IMEX extracellular acid update, upper bound
   `pH_e(h) ≤ pH_bath` and strict decrease of the log-buffered pH map, plus clamped box bounds.
6. `intracellular_pk_exp_euler_invariant_and_efflux_monotone`:
   Unconditional non-negativity and uniform invariant box for the intracellular PK exponential
   Euler trajectory, MDR efflux resistance monotonicity, and alkalization chemosensitization.
7. `phase1b_metabolic_param_budget_under_rg_envelope`:
   Exact parameter audit (`6 + 66 + 24 + 380 + 223 = 699` params, `2796` FP32 bytes `< 2.5%`
   of 128 KB GPU SMEM) and strict `O(1)`-in-`W` independence.
-/

namespace TANTissue.MetabolismAndPK

/-! ### 1. Pasteur/Warburg Glycolytic Proton Flux -/

/-- Pasteur/Warburg metabolic switch factor (`metabolic_pk_model.py`). -/
noncomputable def warburgFactor (psi_base K_P c : ℝ) : ℝ :=
  psi_base + (1 - psi_base) * (K_P / (K_P + c))

/-- Stoichiometric glycolytic proton / acid flux `2 * psi(c) * V_Glc * g / (K_mg + g)`. -/
noncomputable def acidFlux (psi_base K_P K_mg V_Glc c g : ℝ) : ℝ :=
  2 * warburgFactor psi_base K_P c * V_Glc * (g / (K_mg + g))

/-- **Theorem 1 (`warburg_stoichiometry_nonneg_and_zero_at_zero_glc`)**:
Boundedness and hypoxic monotonicity of `warburgFactor`, together with unconditional
non-negativity, stoichiometric cap `2 * V_Glc`, and vanishing at zero glucose for `acidFlux`. -/
theorem warburg_stoichiometry_nonneg_and_zero_at_zero_glc :
    (∀ psi_base K_P c : ℝ,
      0 ≤ psi_base → psi_base ≤ 1 → 0 < K_P → 0 ≤ c →
      psi_base ≤ warburgFactor psi_base K_P c ∧
      warburgFactor psi_base K_P c ≤ 1 ∧
      warburgFactor psi_base K_P 0 = 1) ∧
    (∀ psi_base K_P c₁ c₂ : ℝ,
      0 ≤ psi_base → psi_base ≤ 1 → 0 < K_P → 0 ≤ c₁ → c₁ ≤ c₂ →
      warburgFactor psi_base K_P c₂ ≤ warburgFactor psi_base K_P c₁) ∧
    (∀ psi_base K_P c₁ c₂ : ℝ,
      0 ≤ psi_base → psi_base < 1 → 0 < K_P → 0 ≤ c₁ → c₁ < c₂ →
      warburgFactor psi_base K_P c₂ < warburgFactor psi_base K_P c₁) ∧
    (∀ psi_base K_P K_mg V_Glc c g : ℝ,
      0 ≤ psi_base → psi_base ≤ 1 → 0 < K_P → 0 < K_mg → 0 ≤ V_Glc → 0 ≤ c → 0 ≤ g →
      0 ≤ acidFlux psi_base K_P K_mg V_Glc c g ∧
      acidFlux psi_base K_P K_mg V_Glc c g ≤ 2 * V_Glc ∧
      (g = 0 → acidFlux psi_base K_P K_mg V_Glc c g = 0)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro psi_base K_P c _hpsi0 hpsi1 hKp hc
    have hden_pos : 0 < K_P + c := by linarith
    have hfrac_nonneg : 0 ≤ K_P / (K_P + c) := div_nonneg hKp.le hden_pos.le
    have hfrac_le1 : K_P / (K_P + c) ≤ 1 := (div_le_one hden_pos).mpr (by linarith)
    have h1m_nonneg : 0 ≤ 1 - psi_base := by linarith
    have hterm_nonneg : 0 ≤ (1 - psi_base) * (K_P / (K_P + c)) :=
      mul_nonneg h1m_nonneg hfrac_nonneg
    have hterm_le : (1 - psi_base) * (K_P / (K_P + c)) ≤ 1 - psi_base := by
      calc
        (1 - psi_base) * (K_P / (K_P + c)) ≤ (1 - psi_base) * 1 := by
          gcongr
        _ = 1 - psi_base := by ring
    refine ⟨?_, ?_, ?_⟩
    · dsimp [warburgFactor]
      linarith
    · dsimp [warburgFactor]
      linarith
    · dsimp [warburgFactor]
      have h0 : K_P / (K_P + 0) = 1 := by
        rw [add_zero, div_self hKp.ne']
      rw [h0]
      ring
  · intro psi_base K_P c₁ c₂ _hpsi0 hpsi1 hKp hc₁ hle
    have hden1_pos : 0 < K_P + c₁ := by linarith
    have h1m_nonneg : 0 ≤ 1 - psi_base := by linarith
    have hfrac_le : K_P / (K_P + c₂) ≤ K_P / (K_P + c₁) := by
      gcongr
    dsimp [warburgFactor]
    have hmul : (1 - psi_base) * (K_P / (K_P + c₂)) ≤ (1 - psi_base) * (K_P / (K_P + c₁)) :=
      mul_le_mul_of_nonneg_left hfrac_le h1m_nonneg
    linarith
  · intro psi_base K_P c₁ c₂ _hpsi0 hpsi1 hKp hc₁ hlt
    have hden1_pos : 0 < K_P + c₁ := by linarith
    have h1m_pos : 0 < 1 - psi_base := by linarith
    have hden_lt : K_P + c₁ < K_P + c₂ := by linarith
    have hfrac_lt : K_P / (K_P + c₂) < K_P / (K_P + c₁) :=
      div_lt_div_of_pos_left hKp hden1_pos hden_lt
    dsimp [warburgFactor]
    have hmul : (1 - psi_base) * (K_P / (K_P + c₂)) < (1 - psi_base) * (K_P / (K_P + c₁)) :=
      mul_lt_mul_of_pos_left hfrac_lt h1m_pos
    linarith
  · intro psi_base K_P K_mg V_Glc c g hpsi0 hpsi1 hKp hKmg hV hc hg
    have hden_pos : 0 < K_P + c := by linarith
    have hfrac_nonneg : 0 ≤ K_P / (K_P + c) := div_nonneg hKp.le hden_pos.le
    have hfrac_le1 : K_P / (K_P + c) ≤ 1 := (div_le_one hden_pos).mpr (by linarith)
    have h1m_nonneg : 0 ≤ 1 - psi_base := by linarith
    have hpsi_nonneg : 0 ≤ warburgFactor psi_base K_P c := by
      dsimp [warburgFactor]
      positivity
    have hpsi_le1 : warburgFactor psi_base K_P c ≤ 1 := by
      dsimp [warburgFactor]
      have hterm_le : (1 - psi_base) * (K_P / (K_P + c)) ≤ 1 - psi_base := by
        calc
          (1 - psi_base) * (K_P / (K_P + c)) ≤ (1 - psi_base) * 1 := by
            gcongr
          _ = 1 - psi_base := by ring
      linarith
    have hg_den_pos : 0 < K_mg + g := by linarith
    have hg_frac_nonneg : 0 ≤ g / (K_mg + g) := div_nonneg hg hg_den_pos.le
    have hg_frac_le1 : g / (K_mg + g) ≤ 1 := (div_le_one hg_den_pos).mpr (by linarith)
    refine ⟨?_, ?_, ?_⟩
    · dsimp [acidFlux]
      positivity
    · dsimp [acidFlux]
      calc
        2 * warburgFactor psi_base K_P c * V_Glc * (g / (K_mg + g))
            ≤ 2 * 1 * V_Glc * 1 := by
          gcongr
        _ = 2 * V_Glc := by ring
    · intro hg0
      dsimp [acidFlux]
      rw [hg0]
      ring

/-! ### 2. Henderson-Hasselbalch Ion Trapping & Doxorubicin Bounds -/

/-- Weak-base permeability partition factor `phi_base(pH_e; pH_i, pKa)`. -/
noncomputable def weakBaseIonTrapping (pH_e pH_i pKa : ℝ) : ℝ :=
  (1 + Real.rpow 10 (pKa - pH_i)) / (1 + Real.rpow 10 (pKa - pH_e))

/-- Weak-acid permeability partition factor `phi_acid(pH_e; pH_i, pKa)`. -/
noncomputable def weakAcidIonTrapping (pH_e pH_i pKa : ℝ) : ℝ :=
  (1 + Real.rpow 10 (pH_i - pKa)) / (1 + Real.rpow 10 (pH_e - pKa))

/-- Doxorubicin `pKa = 8.4` (`metabolic_pk_model.py`). -/
noncomputable def doxPKa : ℝ := 84 / 10

/-- Default intracellular pH `pH_i = 7.2` (`metabolic_pk_model.py`). -/
noncomputable def pHiDefault : ℝ := 72 / 10

/-- Acidic tumor core extracellular pH `pH_e = 6.2`. -/
noncomputable def pHeAcidicCore : ℝ := 62 / 10

/-- **Theorem 2 (`henderson_hasselbalch_weak_base_ion_trapping_monotone`)**:
For a weak base, `phi_base` is strictly positive everywhere, strictly increasing in
extracellular `pH_e`, equal to `1` at `pH_e = pH_i`, and strictly below `1` under
extracellular acidosis (`pH_e < pH_i`). -/
theorem henderson_hasselbalch_weak_base_ion_trapping_monotone :
    (∀ pH_e pH_i pKa : ℝ, 0 < weakBaseIonTrapping pH_e pH_i pKa) ∧
    (∀ pH_e1 pH_e2 pH_i pKa : ℝ, pH_e1 < pH_e2 →
      weakBaseIonTrapping pH_e1 pH_i pKa < weakBaseIonTrapping pH_e2 pH_i pKa) ∧
    (∀ pH_e pH_i pKa : ℝ, pH_e < pH_i →
      weakBaseIonTrapping pH_e pH_i pKa < 1) ∧
    (∀ pH_e pH_i pKa : ℝ, pH_e = pH_i →
      weakBaseIonTrapping pH_e pH_i pKa = 1) := by
  have h_pos : ∀ pH_e pH_i pKa : ℝ, 0 < weakBaseIonTrapping pH_e pH_i pKa := by
    intro pH_e pH_i pKa
    dsimp [weakBaseIonTrapping]
    have h1 : 0 < Real.rpow 10 (pKa - pH_i) := Real.rpow_pos_of_pos (by norm_num) _
    have h2 : 0 < Real.rpow 10 (pKa - pH_e) := Real.rpow_pos_of_pos (by norm_num) _
    positivity
  have h_mono : ∀ pH_e1 pH_e2 pH_i pKa : ℝ, pH_e1 < pH_e2 →
      weakBaseIonTrapping pH_e1 pH_i pKa < weakBaseIonTrapping pH_e2 pH_i pKa := by
    intro pH_e1 pH_e2 pH_i pKa hlt
    dsimp [weakBaseIonTrapping]
    have hnum_pos : 0 < 1 + Real.rpow 10 (pKa - pH_i) := by
      have : 0 < Real.rpow 10 (pKa - pH_i) := Real.rpow_pos_of_pos (by norm_num) _
      linarith
    have hden2_pos : 0 < 1 + Real.rpow 10 (pKa - pH_e2) := by
      have : 0 < Real.rpow 10 (pKa - pH_e2) := Real.rpow_pos_of_pos (by norm_num) _
      linarith
    have hexp : pKa - pH_e2 < pKa - pH_e1 := by linarith
    have hrpow : Real.rpow 10 (pKa - pH_e2) < Real.rpow 10 (pKa - pH_e1) :=
      Real.rpow_lt_rpow_of_exponent_lt (by norm_num : (1 : ℝ) < 10) hexp
    have hden_lt : 1 + Real.rpow 10 (pKa - pH_e2) < 1 + Real.rpow 10 (pKa - pH_e1) := by
      linarith
    exact div_lt_div_of_pos_left hnum_pos hden2_pos hden_lt
  have h_eq : ∀ pH_e pH_i pKa : ℝ, pH_e = pH_i →
      weakBaseIonTrapping pH_e pH_i pKa = 1 := by
    intro pH_e pH_i pKa heq
    subst heq
    dsimp [weakBaseIonTrapping]
    have hden_pos : 0 < 1 + Real.rpow 10 (pKa - pH_e) := by
      have : 0 < Real.rpow 10 (pKa - pH_e) := Real.rpow_pos_of_pos (by norm_num) _
      linarith
    exact div_self hden_pos.ne'
  have h_lt1 : ∀ pH_e pH_i pKa : ℝ, pH_e < pH_i →
      weakBaseIonTrapping pH_e pH_i pKa < 1 := by
    intro pH_e pH_i pKa hlt
    calc
      weakBaseIonTrapping pH_e pH_i pKa
          < weakBaseIonTrapping pH_i pH_i pKa := h_mono pH_e pH_i pH_i pKa hlt
      _ = 1 := h_eq pH_i pH_i pKa rfl
  exact ⟨h_pos, h_mono, h_lt1, h_eq⟩

/-- **Theorem 3 (`henderson_hasselbalch_weak_acid_opposite_monotonicity`)**:
For a weak acid, `phi_acid` exhibits exact opposite monotonicity to `phi_base`:
strictly decreasing in extracellular `pH_e` and strictly enhanced (`> 1`) under acidosis. -/
theorem henderson_hasselbalch_weak_acid_opposite_monotonicity :
    (∀ pH_e pH_i pKa : ℝ, 0 < weakAcidIonTrapping pH_e pH_i pKa) ∧
    (∀ pH_e1 pH_e2 pH_i pKa : ℝ, pH_e1 < pH_e2 →
      weakAcidIonTrapping pH_e2 pH_i pKa < weakAcidIonTrapping pH_e1 pH_i pKa) ∧
    (∀ pH_e pH_i pKa : ℝ, pH_e < pH_i →
      1 < weakAcidIonTrapping pH_e pH_i pKa) ∧
    (∀ pH_e pH_i pKa : ℝ, pH_e = pH_i →
      weakAcidIonTrapping pH_e pH_i pKa = 1) := by
  have h_pos : ∀ pH_e pH_i pKa : ℝ, 0 < weakAcidIonTrapping pH_e pH_i pKa := by
    intro pH_e pH_i pKa
    dsimp [weakAcidIonTrapping]
    have h1 : 0 < Real.rpow 10 (pH_i - pKa) := Real.rpow_pos_of_pos (by norm_num) _
    have h2 : 0 < Real.rpow 10 (pH_e - pKa) := Real.rpow_pos_of_pos (by norm_num) _
    positivity
  have h_anti : ∀ pH_e1 pH_e2 pH_i pKa : ℝ, pH_e1 < pH_e2 →
      weakAcidIonTrapping pH_e2 pH_i pKa < weakAcidIonTrapping pH_e1 pH_i pKa := by
    intro pH_e1 pH_e2 pH_i pKa hlt
    dsimp [weakAcidIonTrapping]
    have hnum_pos : 0 < 1 + Real.rpow 10 (pH_i - pKa) := by
      have : 0 < Real.rpow 10 (pH_i - pKa) := Real.rpow_pos_of_pos (by norm_num) _
      linarith
    have hden1_pos : 0 < 1 + Real.rpow 10 (pH_e1 - pKa) := by
      have : 0 < Real.rpow 10 (pH_e1 - pKa) := Real.rpow_pos_of_pos (by norm_num) _
      linarith
    have hexp : pH_e1 - pKa < pH_e2 - pKa := by linarith
    have hrpow : Real.rpow 10 (pH_e1 - pKa) < Real.rpow 10 (pH_e2 - pKa) :=
      Real.rpow_lt_rpow_of_exponent_lt (by norm_num : (1 : ℝ) < 10) hexp
    have hden_lt : 1 + Real.rpow 10 (pH_e1 - pKa) < 1 + Real.rpow 10 (pH_e2 - pKa) := by
      linarith
    exact div_lt_div_of_pos_left hnum_pos hden1_pos hden_lt
  have h_eq : ∀ pH_e pH_i pKa : ℝ, pH_e = pH_i →
      weakAcidIonTrapping pH_e pH_i pKa = 1 := by
    intro pH_e pH_i pKa heq
    subst heq
    dsimp [weakAcidIonTrapping]
    have hden_pos : 0 < 1 + Real.rpow 10 (pH_e - pKa) := by
      have : 0 < Real.rpow 10 (pH_e - pKa) := Real.rpow_pos_of_pos (by norm_num) _
      linarith
    exact div_self hden_pos.ne'
  have h_gt1 : ∀ pH_e pH_i pKa : ℝ, pH_e < pH_i →
      1 < weakAcidIonTrapping pH_e pH_i pKa := by
    intro pH_e pH_i pKa hlt
    calc
      (1 : ℝ) = weakAcidIonTrapping pH_i pH_i pKa := (h_eq pH_i pH_i pKa rfl).symm
      _ < weakAcidIonTrapping pH_e pH_i pKa := h_anti pH_e pH_i pH_i pKa hlt
  exact ⟨h_pos, h_anti, h_gt1, h_eq⟩

/-- **Theorem 4 (`doxorubicin_acidosis_suppression_bound`)**:
Concrete quantitative bound at Doxorubicin parameters (`pKa = 8.4`, `pHi = 7.2`, `pHe = 6.2`):
`phi_base < 1 / 9 < 2 / 15`, corresponding to `> 88%` transmembrane uptake suppression. -/
theorem doxorubicin_acidosis_suppression_bound :
    weakBaseIonTrapping pHeAcidicCore pHiDefault doxPKa < (1 / 9 : ℝ) ∧
    weakBaseIonTrapping pHeAcidicCore pHiDefault doxPKa < (2 / 15 : ℝ) ∧
    (88 / 100 : ℝ) < 1 - weakBaseIonTrapping pHeAcidicCore pHiDefault doxPKa := by
  have h10_pos : (0 : ℝ) < 10 := by norm_num
  have ht_gt1 : 1 < (10 : ℝ) ^ (1 / 5 : ℝ) :=
    Real.one_lt_rpow (by norm_num : (1 : ℝ) < 10) (by norm_num : (0 : ℝ) < 1 / 5)
  have hnum_exp : doxPKa - pHiDefault = 1 + 1 / 5 := by
    dsimp [doxPKa, pHiDefault]
    norm_num
  have hden_exp : doxPKa - pHeAcidicCore = 2 + 1 / 5 := by
    dsimp [doxPKa, pHeAcidicCore]
    norm_num
  have hpow_num : (10 : ℝ) ^ (doxPKa - pHiDefault) = 10 * (10 : ℝ) ^ (1 / 5 : ℝ) := by
    rw [hnum_exp, Real.rpow_add h10_pos, Real.rpow_one]
  have hpow_den : (10 : ℝ) ^ (doxPKa - pHeAcidicCore) = 100 * (10 : ℝ) ^ (1 / 5 : ℝ) := by
    rw [hden_exp, Real.rpow_add h10_pos, Real.rpow_two]
    norm_num
  have hphi_eq : weakBaseIonTrapping pHeAcidicCore pHiDefault doxPKa =
      (1 + 10 * (10 : ℝ) ^ (1 / 5 : ℝ)) /
        (1 + 100 * (10 : ℝ) ^ (1 / 5 : ℝ)) := by
    dsimp [weakBaseIonTrapping]
    change (1 + (10 : ℝ) ^ (doxPKa - pHiDefault)) /
        (1 + (10 : ℝ) ^ (doxPKa - pHeAcidicCore)) = _
    rw [hpow_num, hpow_den]
  have h_lt_ninth : weakBaseIonTrapping pHeAcidicCore pHiDefault doxPKa < (1 / 9 : ℝ) := by
    rw [hphi_eq]
    have hden_pos : 0 < 1 + 100 * (10 : ℝ) ^ (1 / 5 : ℝ) := by linarith
    exact (div_lt_div_iff₀ hden_pos (by norm_num)).mpr (by linarith)
  refine ⟨h_lt_ninth, ?_, ?_⟩
  · linarith
  · linarith

/-! ### 3. Patankar-IMEX Acid Update & Log-Buffered Extracellular pH -/

/-- Single 2D Red-Black Gauss-Seidel Patankar-IMEX extracellular acid update. -/
noncomputable def patankarAcidNodeUpdate
    (h_m h_ext S_acid s1 s2 s3 s4 dt_sub alpha_h gamma_buf gamma_bath lambda_h_clear : ℝ) : ℝ :=
  let Gamma_h := gamma_buf * (gamma_bath + lambda_h_clear)
  (h_m + dt_sub * (Gamma_h * h_ext + S_acid) + alpha_h * (s1 + s2 + s3 + s4)) /
    (1 + dt_sub * Gamma_h + 4 * alpha_h)

/-- Log-buffered extracellular pH map (`acid_to_pH`). -/
noncomputable def acidToPH (pH_bath beta_pH h_0 h : ℝ) : ℝ :=
  pH_bath - beta_pH * Real.logb 10 (1 + h / h_0)

/-- Clamped log-buffered extracellular pH map matching runtime `[pH_floor, pH_bath]` clipping. -/
noncomputable def acidToPHClamped (pH_bath beta_pH h_0 pH_floor h : ℝ) : ℝ :=
  max pH_floor (min pH_bath (acidToPH pH_bath beta_pH h_0 (max 0 h)))

/-- **Theorem 5 (`acid_patankar_nonneg_and_ph_bounded_above`)**:
Unconditional non-negativity of the Patankar-IMEX acid node update, upper bound `≤ pH_bath`
and strict decrease with `h` for `acidToPH`, and exact box containment for `acidToPHClamped`. -/
theorem acid_patankar_nonneg_and_ph_bounded_above :
    (∀ h_m h_ext S_acid s1 s2 s3 s4 dt_sub alpha_h gamma_buf gamma_bath lambda_h_clear : ℝ,
      0 < dt_sub → 0 < alpha_h → 0 < gamma_buf → 0 ≤ gamma_bath → 0 ≤ lambda_h_clear →
      0 ≤ h_m → 0 ≤ h_ext → 0 ≤ S_acid →
      0 ≤ s1 → 0 ≤ s2 → 0 ≤ s3 → 0 ≤ s4 →
      0 ≤ patankarAcidNodeUpdate h_m h_ext S_acid s1 s2 s3 s4
        dt_sub alpha_h gamma_buf gamma_bath lambda_h_clear) ∧
    (∀ pH_bath beta_pH h_0 h : ℝ,
      0 < beta_pH → 0 < h_0 → 0 ≤ h →
      acidToPH pH_bath beta_pH h_0 h ≤ pH_bath ∧
      acidToPH pH_bath beta_pH h_0 0 = pH_bath) ∧
    (∀ pH_bath beta_pH h_0 h₁ h₂ : ℝ,
      0 < beta_pH → 0 < h_0 → 0 ≤ h₁ → h₁ < h₂ →
      acidToPH pH_bath beta_pH h_0 h₂ < acidToPH pH_bath beta_pH h_0 h₁) ∧
    (∀ pH_bath beta_pH h_0 pH_floor h : ℝ,
      pH_floor ≤ pH_bath →
      pH_floor ≤ acidToPHClamped pH_bath beta_pH h_0 pH_floor h ∧
      acidToPHClamped pH_bath beta_pH h_0 pH_floor h ≤ pH_bath) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro h_m h_ext S_acid s1 s2 s3 s4 dt_sub alpha_h gamma_buf gamma_bath lambda_h_clear
      hdt halpha hgbuf hgbath hlclr hh hex hS hs1 hs2 hs3 hs4
    dsimp [patankarAcidNodeUpdate]
    positivity
  · intro pH_bath beta_pH h_0 h hbeta hh0 hh
    refine ⟨?_, ?_⟩
    · dsimp [acidToPH]
      have harg_ge1 : 1 ≤ 1 + h / h_0 := by
        have : 0 ≤ h / h_0 := div_nonneg hh hh0.le
        linarith
      have hlog_nonneg : 0 ≤ Real.logb 10 (1 + h / h_0) :=
        Real.logb_nonneg (by norm_num : (1 : ℝ) < 10) harg_ge1
      have hterm_nonneg : 0 ≤ beta_pH * Real.logb 10 (1 + h / h_0) :=
        mul_nonneg hbeta.le hlog_nonneg
      linarith
    · dsimp [acidToPH]
      rw [zero_div, add_zero, Real.logb_one, mul_zero, sub_zero]
  · intro pH_bath beta_pH h_0 h₁ h₂ hbeta hh0 hh1 hlt
    dsimp [acidToPH]
    have harg1_pos : 0 < 1 + h₁ / h_0 := by
      have : 0 ≤ h₁ / h_0 := div_nonneg hh1 hh0.le
      linarith
    have harg_lt : 1 + h₁ / h_0 < 1 + h₂ / h_0 := by
      gcongr
    have hlog_lt : Real.logb 10 (1 + h₁ / h_0) < Real.logb 10 (1 + h₂ / h_0) :=
      Real.logb_lt_logb (by norm_num : (1 : ℝ) < 10) harg1_pos harg_lt
    have hterm_lt : beta_pH * Real.logb 10 (1 + h₁ / h_0) <
        beta_pH * Real.logb 10 (1 + h₂ / h_0) :=
      mul_lt_mul_of_pos_left hlog_lt hbeta
    linarith
  · intro pH_bath beta_pH h_0 pH_floor h hfloor
    dsimp [acidToPHClamped]
    exact ⟨le_max_left _ _, max_le hfloor (min_le_left _ _)⟩

/-! ### 4. Cell-Autonomous Intracellular PK Exponential Euler & Steady State -/

/-- Exact exponential Euler step for cell-autonomous intracellular drug PK. -/
noncomputable def pkExpEulerStep (dt k_eff k_met phi_trap k_in p_int p_e : ℝ) : ℝ :=
  let k_out := k_eff + k_met
  Real.exp (-k_out * dt) * p_int + ((1 - Real.exp (-k_out * dt)) / k_out) * (phi_trap * k_in * p_e)

/-- Exact exponential Euler trajectory on `ℕ`. -/
noncomputable def pkExpEulerTraj (dt k_eff k_met phi_trap k_in p0 : ℝ) (p_e : ℕ → ℝ) : ℕ → ℝ
  | 0 => p0
  | n + 1 =>
      pkExpEulerStep dt k_eff k_met phi_trap k_in
        (pkExpEulerTraj dt k_eff k_met phi_trap k_in p0 p_e n) (p_e n)

/-- Cell-autonomous steady-state intracellular drug concentration. -/
noncomputable def pkSteadyState (phi_trap k_in p_e k_eff k_met : ℝ) : ℝ :=
  (phi_trap * k_in * p_e) / (k_eff + k_met)

/-- **Theorem 6 (`intracellular_pk_exp_euler_invariant_and_efflux_monotone`)**:
(a) Unconditional non-negativity and uniform invariant box for `pkExpEulerTraj`;
(b) MDR efflux resistance strictly lowers steady-state intracellular drug;
(c) Extracellular alkalization strictly raises steady-state intracellular weak-base drug. -/
theorem intracellular_pk_exp_euler_invariant_and_efflux_monotone :
    (∀ (dt k_eff k_met phi_trap k_in p0 p_max : ℝ) (p_e : ℕ → ℝ),
      0 < dt → 0 ≤ k_eff → 0 ≤ k_met → 0 < k_eff + k_met →
      0 < phi_trap → 0 ≤ k_in → 0 ≤ p0 → 0 ≤ p_max →
      (∀ n : ℕ, 0 ≤ p_e n ∧ p_e n ≤ p_max) →
      ∀ n : ℕ,
        0 ≤ pkExpEulerTraj dt k_eff k_met phi_trap k_in p0 p_e n ∧
        pkExpEulerTraj dt k_eff k_met phi_trap k_in p0 p_e n ≤
          max p0 (pkSteadyState phi_trap k_in p_max k_eff k_met)) ∧
    (∀ (phi_trap k_in p_e k_eff1 k_eff2 k_met : ℝ),
      0 < phi_trap → 0 < k_in → 0 < p_e →
      0 ≤ k_eff1 → k_eff1 < k_eff2 → 0 ≤ k_met → 0 < k_eff1 + k_met →
      pkSteadyState phi_trap k_in p_e k_eff2 k_met <
        pkSteadyState phi_trap k_in p_e k_eff1 k_met) ∧
    (∀ (pH_e1 pH_e2 pH_i pKa k_in p_e k_eff k_met : ℝ),
      pH_e1 < pH_e2 → 0 < k_in → 0 < p_e → 0 ≤ k_eff → 0 ≤ k_met → 0 < k_eff + k_met →
      pkSteadyState (weakBaseIonTrapping pH_e1 pH_i pKa) k_in p_e k_eff k_met <
        pkSteadyState (weakBaseIonTrapping pH_e2 pH_i pKa) k_in p_e k_eff k_met) := by
  refine ⟨?_, ?_, ?_⟩
  · intro dt k_eff k_met phi_trap k_in p0 p_max p_e
      hdt _hkeff _hkmet hkout hphi hkin hp0 hpmax hpe n
    set r : ℝ := Real.exp (-(k_eff + k_met) * dt)
    set S : ℝ := pkSteadyState phi_trap k_in p_max k_eff k_met
    set M : ℝ := max p0 S
    have hr_pos : 0 < r := Real.exp_pos _
    have hr_lt1 : r < 1 := Real.exp_lt_one_iff.mpr (by nlinarith)
    have h1r_nonneg : 0 ≤ 1 - r := by linarith
    have hS_le_M : S ≤ M := le_max_right p0 S
    induction n with
    | zero =>
        exact ⟨hp0, le_max_left p0 S⟩
    | succ n ih =>
        have hstep : pkExpEulerTraj dt k_eff k_met phi_trap k_in p0 p_e (n + 1) =
            r * pkExpEulerTraj dt k_eff k_met phi_trap k_in p0 p_e n +
              ((1 - r) / (k_eff + k_met)) * (phi_trap * k_in * p_e n) := rfl
        have hpe_nonneg : 0 ≤ p_e n := (hpe n).1
        have hpe_le : p_e n ≤ p_max := (hpe n).2
        refine ⟨?_, ?_⟩
        · rw [hstep]
          have hpn_nonneg : 0 ≤ pkExpEulerTraj dt k_eff k_met phi_trap k_in p0 p_e n := ih.1
          positivity
        · rw [hstep]
          have h1 : r * pkExpEulerTraj dt k_eff k_met phi_trap k_in p0 p_e n ≤ r * M :=
            mul_le_mul_of_nonneg_left ih.2 hr_pos.le
          have h2 : ((1 - r) / (k_eff + k_met)) * (phi_trap * k_in * p_e n) ≤
              ((1 - r) / (k_eff + k_met)) * (phi_trap * k_in * p_max) := by
            gcongr
          have h_id : ((1 - r) / (k_eff + k_met)) * (phi_trap * k_in * p_max) = (1 - r) * S := by
            dsimp [S, pkSteadyState]
            field_simp [hkout.ne']
          have h3 : (1 - r) * S ≤ (1 - r) * M :=
            mul_le_mul_of_nonneg_left hS_le_M h1r_nonneg
          calc
            r * pkExpEulerTraj dt k_eff k_met phi_trap k_in p0 p_e n +
                ((1 - r) / (k_eff + k_met)) * (phi_trap * k_in * p_e n)
                ≤ r * M + (1 - r) * M := by linarith
            _ = M := by ring
  · intro phi_trap k_in p_e k_eff1 k_eff2 k_met hphi hkin hpe _hk1 hlt _hkmet hk1out
    dsimp [pkSteadyState]
    have hnum_pos : 0 < phi_trap * k_in * p_e := by positivity
    have hden_lt : k_eff1 + k_met < k_eff2 + k_met := by linarith
    exact div_lt_div_of_pos_left hnum_pos hk1out hden_lt
  · intro pH_e1 pH_e2 pH_i pKa k_in p_e k_eff k_met hlt hkin hpe _hkeff _hkmet hkout
    have hphi_lt : weakBaseIonTrapping pH_e1 pH_i pKa < weakBaseIonTrapping pH_e2 pH_i pKa :=
      henderson_hasselbalch_weak_base_ion_trapping_monotone.2.1 pH_e1 pH_e2 pH_i pKa hlt
    dsimp [pkSteadyState]
    have hkp_pos : 0 < k_in * p_e := mul_pos hkin hpe
    have hnum_lt : weakBaseIonTrapping pH_e1 pH_i pKa * k_in * p_e <
        weakBaseIonTrapping pH_e2 pH_i pKa * k_in * p_e := by
      have h1 : weakBaseIonTrapping pH_e1 pH_i pKa * (k_in * p_e) <
          weakBaseIonTrapping pH_e2 pH_i pKa * (k_in * p_e) :=
        mul_lt_mul_of_pos_right hphi_lt hkp_pos
      linarith
    exact div_lt_div_of_pos_right hnum_lt hkout

/-! ### 5. Phase 1b `MetabolicPKTANCell` Parameter Budget (`699` params, `O(1)`-in-`W`) -/

/-- Stage 1 surprise parameters (`eps_raw`: `6`). -/
def phase1bStage1SurpriseParams : ℕ := 6

/-- Stage 2 attention params (`q`: `22`, `k`: `14`, `v`: `28`, `gamma_raw`: `2`). -/
def phase1bStage2AttnParams : ℕ := 66

/-- Stage 3 modulation parameters (`W_s`: `6 * 4 = 24`). -/
def phase1bStage3ModParams : ℕ := 24

/-- Stage 4 ODE parameters (`state_mlp`: `372`, `alpha_z_raw + lambda_raw`: `8`). -/
def phase1bStage4OdeParams : ℕ := 380

/-- Stage 5 readout parameters (`readout_mlp`: `132 + 91 = 223`). -/
def phase1bStage5ReadoutParams : ℕ := 223

/-- Total trainable parameters of `MetabolicPKTANCell`, strictly `O(1)` in `W`. -/
def phase1bParamCount (_W : ℕ) : ℕ :=
  phase1bStage1SurpriseParams + phase1bStage2AttnParams + phase1bStage3ModParams +
    phase1bStage4OdeParams + phase1bStage5ReadoutParams

/-- General architectural parameter count formula for `MetabolicPKTANCell`. -/
def phase1bParamCountGeneral (d_u d_z d_out n_heads d_v h_state h_ro _W : ℕ) : ℕ :=
  let d_c := n_heads * d_v
  let d_e := d_u + 2 * d_c + d_z
  d_u + (n_heads * ((d_z + d_u + 1) + (d_u + 1) + (d_u * d_v + d_v)) + n_heads) +
    (d_u * d_c) + ((d_e * h_state + h_state) + (h_state * d_z + d_z) + 2 * d_z) +
    (((d_z + d_u) * h_ro + h_ro) + (h_ro * d_out + d_out))

/-- 128 KB GPU shared memory byte budget (`128 * 1024 = 131072`). -/
def smem128KBBytes : ℕ := 128 * 1024

/-- **Theorem 7 (`phase1b_metabolic_param_budget_under_rg_envelope`)**:
Exact verification of the `699`-parameter `MetabolicPKTANCell` budget (`2796` FP32 bytes,
strictly `< 2.5%` of 128 KB SMEM) and `O(1)` invariance with respect to history window `W`. -/
theorem phase1b_metabolic_param_budget_under_rg_envelope :
    phase1bStage1SurpriseParams = 6 ∧
    phase1bStage2AttnParams = 66 ∧
    phase1bStage3ModParams = 24 ∧
    phase1bStage4OdeParams = 380 ∧
    phase1bStage5ReadoutParams = 223 ∧
    phase1bStage1SurpriseParams + phase1bStage2AttnParams + phase1bStage3ModParams +
      phase1bStage4OdeParams + phase1bStage5ReadoutParams = 699 ∧
    (620 ≤ phase1bParamCount 5 ∧ phase1bParamCount 5 ≤ 750 ∧ phase1bParamCount 5 < 2000) ∧
    (4 * phase1bParamCount 5 = 2796 ∧ 2796 < 3072 ∧ 3072 < smem128KBBytes ∧
      4 * phase1bParamCount 5 * 40 < smem128KBBytes) ∧
    (∀ W : ℕ, phase1bParamCount W = 699 ∧
      phase1bParamCountGeneral 6 4 7 2 2 16 12 W = 699) := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, ?_, ?_, ?_, ?_⟩
  · norm_num [phase1bStage1SurpriseParams, phase1bStage2AttnParams, phase1bStage3ModParams,
      phase1bStage4OdeParams, phase1bStage5ReadoutParams]
  · norm_num [phase1bParamCount, phase1bStage1SurpriseParams, phase1bStage2AttnParams,
      phase1bStage3ModParams, phase1bStage4OdeParams, phase1bStage5ReadoutParams]
  · norm_num [phase1bParamCount, phase1bStage1SurpriseParams, phase1bStage2AttnParams,
      phase1bStage3ModParams, phase1bStage4OdeParams, phase1bStage5ReadoutParams, smem128KBBytes]
  · intro W
    constructor
    · norm_num [phase1bParamCount, phase1bStage1SurpriseParams, phase1bStage2AttnParams,
        phase1bStage3ModParams, phase1bStage4OdeParams, phase1bStage5ReadoutParams]
    · norm_num [phase1bParamCountGeneral]

/-! ## Axiom Audit (`#print axioms` for all 7 main theorems) -/

#print axioms warburg_stoichiometry_nonneg_and_zero_at_zero_glc
#print axioms henderson_hasselbalch_weak_base_ion_trapping_monotone
#print axioms henderson_hasselbalch_weak_acid_opposite_monotonicity
#print axioms doxorubicin_acidosis_suppression_bound
#print axioms acid_patankar_nonneg_and_ph_bounded_above
#print axioms intracellular_pk_exp_euler_invariant_and_efflux_monotone
#print axioms phase1b_metabolic_param_budget_under_rg_envelope

end TANTissue.MetabolismAndPK
