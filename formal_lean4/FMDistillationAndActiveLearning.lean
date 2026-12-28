import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Fintype.Fin
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FinCases

/-!
# Module 14: Foundation-Model Teacher → Physics-Locked TAN-Cell Student Distillation

Self-contained, zero-`sorry`, standard-axioms-only Lean 4.36.0 formalization of:
1. Offline `t = 0` distillation zero-runtime-overhead (`distillation_zero_runtime_overhead`)
2. Physics-locked `578`-parameter student conservation projection
   (`distilled_student_zero_conservation_violation`)
3. Distillation generalization triangle inequality & biopsy noise Lipschitz bound
   (`distillation_triangle_and_lipschitz_bound`)
4. Ensemble variance acquisition & Bayesian posterior uncertainty contraction
   (`active_learning_posterior_variance_contraction`)
5. Tri-modal perturbation orthogonality & positive-definite identifiability
   (`trimodal_perturbation_rank_and_identifiability`)
6. `100M`-parameter FM to `578`-parameter `M3TANCell` SRAM compression
   (`fm_to_tan_compression_ratio`)
-/

namespace TANTissue.FMDistillationAndActiveLearning

open scoped BigOperators

section OfflineDistillationOverhead

/-- Trainable scalar parameter count of `M3TANCell` (`P = 578`). -/
def tanParamCount : ℕ := 578

/-- FP32 scalar byte size (`4` bytes). -/
def fp32ByteSize : ℕ := 4

/-- Total FP32 footprint of the distilled `M3TANCell` student (`2,312` bytes). -/
def tanStudentBytes : ℕ := tanParamCount * fp32ByteSize

/-- Offline Foundation-Model Teacher encoder type `ℝ^{d_bio} → Θ_student`. -/
abbrev TeacherEncoder (d_bio : ℕ) := (Fin d_bio → ℝ) → (Fin 578 → ℝ)

/-- Amortized teacher overhead per cell per simulation step `C_FM / (N * K)`. -/
noncomputable def amortizedOverhead (C_FM : ℝ) (N K : ℕ) : ℝ :=
  C_FM / ((N : ℝ) * (K : ℝ))

/-- Total cost of one-shot `t = 0` offline distillation followed by `N * K` student steps. -/
noncomputable def offlineTotalCost (C_FM C_TAN : ℝ) (N K : ℕ) : ℝ :=
  C_FM + (N : ℝ) * (K : ℝ) * C_TAN

/-- Total cost of online Foundation-Model-in-the-loop rollout across `N` cells and `K` steps. -/
noncomputable def onlineTotalCost (C_FM : ℝ) (N K : ℕ) : ℝ :=
  (N : ℝ) * (K : ℝ) * C_FM

/--
**Main Theorem 1 (`distillation_zero_runtime_overhead`)**:
1. Exact `M3TANCell` student footprint (`578` parameters, `2,312` FP32 bytes).
2. Strict monotonic decay of amortized `t = 0` teacher overhead `C_FM / (N * K)` in `N` and `K`.
3. Arbitrary `ε > 0` asymptotic vanishing bound once `N * K > C_FM / ε`, with non-vacuous witness.
4. Exact algebraic threshold `N * K > R * C_FM / (C_FM - R * C_TAN)` characterizing when online
   FM-in-the-loop rollout exceeds `R` times the offline-distilled TAN cost, plus concrete witness.
-/
theorem distillation_zero_runtime_overhead :
    (tanParamCount = 578 ∧ tanStudentBytes = 2312) ∧
    (∀ (C_FM : ℝ) (N₁ N₂ K : ℕ),
      0 < C_FM → 1 ≤ N₁ → N₁ < N₂ → 1 ≤ K →
      amortizedOverhead C_FM N₂ K < amortizedOverhead C_FM N₁ K) ∧
    (∀ (C_FM : ℝ) (N K₁ K₂ : ℕ),
      0 < C_FM → 1 ≤ N → 1 ≤ K₁ → K₁ < K₂ →
      amortizedOverhead C_FM N K₂ < amortizedOverhead C_FM N K₁) ∧
    (∀ (C_FM ε : ℝ) (N K : ℕ),
      0 < C_FM → 0 < ε → C_FM / ε < (N : ℝ) * (K : ℝ) →
      0 < amortizedOverhead C_FM N K ∧ amortizedOverhead C_FM N K < ε) ∧
    (∀ (C_FM ε : ℝ),
      0 < C_FM → 0 < ε →
      ∃ N K : ℕ, 1 ≤ N ∧ 1 ≤ K ∧ amortizedOverhead C_FM N K < ε) ∧
    (∀ (C_FM C_TAN R : ℝ) (N K : ℕ),
      0 < C_FM → 0 < C_TAN → 0 < R → R * C_TAN < C_FM → 1 ≤ N → 1 ≤ K →
      (R * C_FM / (C_FM - R * C_TAN) < (N : ℝ) * (K : ℝ) ↔
        R * offlineTotalCost C_FM C_TAN N K < onlineTotalCost C_FM N K)) ∧
    (0 < (1000 : ℝ) ∧ 0 < (1 : ℝ) ∧ 0 < (100 : ℝ) ∧ (100 : ℝ) * 1 < 1000 ∧
      (100 : ℝ) * 1000 / (1000 - 100 * 1) < (120 : ℝ) * (1 : ℝ) ∧
      (100 : ℝ) * offlineTotalCost 1000 1 120 1 < onlineTotalCost 1000 120 1) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · dsimp [tanParamCount, tanStudentBytes, fp32ByteSize]
    norm_num
  · intro C_FM N₁ N₂ K hFM hN₁ hN₁₂ hK
    unfold amortizedOverhead
    have hN₁_pos : (0 : ℝ) < (N₁ : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hN₁)
    have hK_pos : (0 : ℝ) < (K : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hK)
    have hN₁₂_real : (N₁ : ℝ) < (N₂ : ℝ) := by exact_mod_cast hN₁₂
    have hden1_pos : 0 < (N₁ : ℝ) * (K : ℝ) := mul_pos hN₁_pos hK_pos
    have hden_lt : (N₁ : ℝ) * (K : ℝ) < (N₂ : ℝ) * (K : ℝ) :=
      mul_lt_mul_of_pos_right hN₁₂_real hK_pos
    exact div_lt_div_of_pos_left hFM hden1_pos hden_lt
  · intro C_FM N K₁ K₂ hFM hN hK₁ hK₁₂
    unfold amortizedOverhead
    have hN_pos : (0 : ℝ) < (N : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hN)
    have hK₁_pos : (0 : ℝ) < (K₁ : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hK₁)
    have hK₁₂_real : (K₁ : ℝ) < (K₂ : ℝ) := by exact_mod_cast hK₁₂
    have hden1_pos : 0 < (N : ℝ) * (K₁ : ℝ) := mul_pos hN_pos hK₁_pos
    have hden_lt : (N : ℝ) * (K₁ : ℝ) < (N : ℝ) * (K₂ : ℝ) :=
      mul_lt_mul_of_pos_left hK₁₂_real hN_pos
    exact div_lt_div_of_pos_left hFM hden1_pos hden_lt
  · intro C_FM ε N K hFM hε hNK
    unfold amortizedOverhead
    have hthr_pos : 0 < C_FM / ε := div_pos hFM hε
    have hNK_pos : 0 < (N : ℝ) * (K : ℝ) := lt_trans hthr_pos hNK
    have hpos : 0 < C_FM / ((N : ℝ) * (K : ℝ)) := div_pos hFM hNK_pos
    have hlt : C_FM / ((N : ℝ) * (K : ℝ)) < ε := by
      rw [div_lt_iff₀ hNK_pos]
      have hmul : C_FM < ((N : ℝ) * (K : ℝ)) * ε := by
        have h1 := (div_lt_iff₀ hε).mp hNK
        linarith
      linarith
    exact ⟨hpos, hlt⟩
  · intro C_FM ε hFM hε
    obtain ⟨n, hn⟩ := exists_nat_gt (C_FM / ε)
    refine ⟨max 1 n, 1, le_max_left 1 n, le_refl 1, ?_⟩
    unfold amortizedOverhead
    have hn_le : (n : ℝ) ≤ (max 1 n : ℕ) := by
      exact_mod_cast le_max_right 1 n
    have hmax_pos : (0 : ℝ) < ((max 1 n : ℕ) : ℝ) := by
      have h1 : 1 ≤ max 1 n := le_max_left 1 n
      exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one h1)
    have hNK_gt : C_FM / ε < ((max 1 n : ℕ) : ℝ) * ((1 : ℕ) : ℝ) := by
      have h1 : C_FM / ε < (n : ℝ) := hn
      have h2 : (n : ℝ) ≤ ((max 1 n : ℕ) : ℝ) * ((1 : ℕ) : ℝ) := by
        rw [Nat.cast_one, mul_one]
        exact hn_le
      exact lt_of_lt_of_le h1 h2
    have hNK_pos : 0 < ((max 1 n : ℕ) : ℝ) * ((1 : ℕ) : ℝ) := by
      rw [Nat.cast_one, mul_one]
      exact hmax_pos
    rw [div_lt_iff₀ hNK_pos]
    have hmul := (div_lt_iff₀ hε).mp hNK_gt
    linarith
  · intro C_FM C_TAN R N K hFM _hTAN _hR hgap _hN _hK
    unfold offlineTotalCost onlineTotalCost
    have hdiff_pos : 0 < C_FM - R * C_TAN := sub_pos.mpr hgap
    rw [div_lt_iff₀ hdiff_pos]
    constructor
    · intro h
      linarith
    · intro h
      linarith
  · unfold offlineTotalCost onlineTotalCost
    norm_num

end OfflineDistillationOverhead

section PhysicsLockedStudentProjection

/-- Analytic logistic sigmoid activation `σ(x) = (1 + exp(-x))⁻¹`. -/
noncomputable def sigmoid (x : ℝ) : ℝ :=
  (1 + Real.exp (-x))⁻¹

/-- Analytic softplus activation `softplus(x) = log(1 + exp(x))`. -/
noncomputable def softplus (x : ℝ) : ℝ :=
  Real.log (1 + Real.exp x)

/-- Analytic hyperbolic tangent `tanh(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))`. -/
noncomputable def tanhReal (x : ℝ) : ℝ :=
  (Real.exp x - Real.exp (-x)) / (Real.exp x + Real.exp (-x))

lemma sigmoid_pos (x : ℝ) : 0 < sigmoid x := by
  unfold sigmoid
  positivity

lemma sigmoid_lt_one (x : ℝ) : sigmoid x < 1 := by
  unfold sigmoid
  have hexp : 0 < Real.exp (-x) := Real.exp_pos (-x)
  have hden : 1 < 1 + Real.exp (-x) := by linarith
  exact inv_lt_one_of_one_lt₀ hden

lemma sigmoid_nonneg (x : ℝ) : 0 ≤ sigmoid x :=
  (sigmoid_pos x).le

lemma sigmoid_le_one (x : ℝ) : sigmoid x ≤ 1 :=
  (sigmoid_lt_one x).le

lemma softplus_pos (x : ℝ) : 0 < softplus x := by
  unfold softplus
  have hexp : 0 < Real.exp x := Real.exp_pos x
  have hgt : 1 < 1 + Real.exp x := by linarith
  exact Real.log_pos hgt

lemma tanhReal_gt_neg_one (x : ℝ) : -1 < tanhReal x := by
  unfold tanhReal
  have hp : 0 < Real.exp x := Real.exp_pos x
  have hn : 0 < Real.exp (-x) := Real.exp_pos (-x)
  have hden : 0 < Real.exp x + Real.exp (-x) := by linarith
  rw [lt_div_iff₀ hden]
  linarith

lemma tanhReal_lt_one (x : ℝ) : tanhReal x < 1 := by
  unfold tanhReal
  have hp : 0 < Real.exp x := Real.exp_pos x
  have hn : 0 < Real.exp (-x) := Real.exp_pos (-x)
  have hden : 0 < Real.exp x + Real.exp (-x) := by linarith
  rw [div_lt_one hden]
  linarith

lemma abs_tanhReal_le_one (x : ℝ) : |tanhReal x| ≤ 1 := by
  rw [abs_le]
  exact ⟨(tanhReal_gt_neg_one x).le, (tanhReal_lt_one x).le⟩

/-- Physical upper cap for nutrient uptake `V_max` (`0.0040`). -/
noncomputable def V_max_cap : ℝ := 4 / 1000

/-- Physical upper cap for proliferation rate `r_prol` (`0.60`). -/
noncomputable def r_prol_cap : ℝ := 6 / 10

/-- Physical upper cap for death rate `r_death` (`0.80`). -/
noncomputable def r_death_cap : ℝ := 8 / 10

/-- Physical symmetric cap for chemotactic sensitivity `χ` (`0.15`). -/
noncomputable def chi_cap : ℝ := 15 / 100

lemma caps_nonneg :
    0 ≤ V_max_cap ∧ 0 ≤ r_prol_cap ∧ 0 ≤ r_death_cap ∧ 0 ≤ chi_cap := by
  unfold V_max_cap r_prol_cap r_death_cap chi_cap
  norm_num

/-- Phenotypic parameters read out per cell. -/
structure M3Phenotype where
  V_max : ℝ
  r_prol : ℝ
  r_death : ℝ
  chi : ℝ

/-- Physics-locked phenotypic readout for `M3TANCell`. -/
noncomputable def m3LockedReadout (logits : Fin 4 → ℝ) : M3Phenotype :=
  { V_max   := V_max_cap * sigmoid (logits 0)
    r_prol  := r_prol_cap * sigmoid (logits 1)
    r_death := r_death_cap * sigmoid (logits 2)
    chi     := chi_cap * tanhReal (logits 3) }

/-- Distilled `578`-parameter student phenotype readout for cell `i`. -/
noncomputable def studentPhenotype {N : ℕ}
    (θ : Fin 578 → ℝ)
    (logitHead : (Fin 578 → ℝ) → Fin N → Fin 4 → ℝ)
    (i : Fin N) : M3Phenotype :=
  m3LockedReadout (logitHead θ i)

lemma m3LockedReadout_bounds (logits : Fin 4 → ℝ) :
    let p := m3LockedReadout logits
    0 ≤ p.V_max ∧ p.V_max ≤ V_max_cap ∧
    0 ≤ p.r_prol ∧ p.r_prol ≤ r_prol_cap ∧
    0 ≤ p.r_death ∧ p.r_death ≤ r_death_cap ∧
    -chi_cap ≤ p.chi ∧ p.chi ≤ chi_cap := by
  dsimp [m3LockedReadout]
  have hcap := caps_nonneg
  have hs0 := sigmoid_nonneg (logits 0)
  have hs0' := sigmoid_le_one (logits 0)
  have hs1 := sigmoid_nonneg (logits 1)
  have hs1' := sigmoid_le_one (logits 1)
  have hs2 := sigmoid_nonneg (logits 2)
  have hs2' := sigmoid_le_one (logits 2)
  have ht3 := abs_tanhReal_le_one (logits 3)
  rw [abs_le] at ht3
  refine ⟨mul_nonneg hcap.1 hs0, ?_, mul_nonneg hcap.2.1 hs1, ?_,
    mul_nonneg hcap.2.2.1 hs2, ?_, ?_, ?_⟩
  · nlinarith [hcap.1]
  · nlinarith [hcap.2.1]
  · nlinarith [hcap.2.2.1]
  · nlinarith [hcap.2.2.2, ht3.1]
  · nlinarith [hcap.2.2.2, ht3.2]

/-- Positive-part uptake operator `V_+ = max(V_max, 0)`. -/
def vPos (v : ℝ) : ℝ := max v 0

/-- Negative-part uptake operator `V_- = max(-V_max, 0)`. -/
def vNeg (v : ℝ) : ℝ := max (-v) 0

lemma vPos_nonneg (v : ℝ) : 0 ≤ vPos v := le_max_right v 0

lemma vNeg_eq_zero_of_nonneg {v : ℝ} (hv : 0 ≤ v) : vNeg v = 0 := by
  unfold vNeg
  exact max_eq_right (by linarith)

/-- Patankar-IMEX Red-Black Gauss-Seidel single interior node update. -/
noncomputable def patankarNodeUpdate
    (c_prev c_ext dt_sub gamma kappa_c alpha_c s_c_neg : ℝ)
    (c_nbr : Fin 4 → ℝ) : ℝ :=
  (c_prev + dt_sub * (gamma * c_ext + s_c_neg) + alpha_c * ∑ k : Fin 4, c_nbr k) /
    (1 + dt_sub * (gamma + kappa_c) + 4 * alpha_c)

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

/-- Explicit positive nutrient-creation source `s_{c,-}` at a grid node driven by cells. -/
noncomputable def nodeNegativeSource {N : ℕ}
    (phenos : Fin N → M3Phenotype)
    (cicW w_cell c_cell : Fin N → ℝ) (K_m : ℝ) : ℝ :=
  min 20 (max 0 (∑ i : Fin N,
    cicW i * w_cell i * (vNeg (phenos i).V_max * c_cell i / (K_m + c_cell i))))

/-- Implicit sink coefficient `κ_c` at a grid node driven by cells. -/
noncomputable def nodePositiveSink {N : ℕ}
    (phenos : Fin N → M3Phenotype)
    (cicW w_cell c_cell : Fin N → ℝ) (K_m : ℝ) : ℝ :=
  ∑ i : Fin N, cicW i * w_cell i * (vPos (phenos i).V_max / (K_m + c_cell i))

lemma nodeNegativeSource_eq_zero_of_nonneg {N : ℕ}
    (phenos : Fin N → M3Phenotype)
    (hV : ∀ i : Fin N, 0 ≤ (phenos i).V_max)
    (cicW w_cell c_cell : Fin N → ℝ) (K_m : ℝ) :
    nodeNegativeSource phenos cicW w_cell c_cell K_m = 0 := by
  unfold nodeNegativeSource
  have hsum :
      ∑ i : Fin N,
        cicW i * w_cell i * (vNeg (phenos i).V_max * c_cell i / (K_m + c_cell i)) = 0 := by
    apply Finset.sum_eq_zero
    intro i _
    rw [vNeg_eq_zero_of_nonneg (hV i)]
    ring
  rw [hsum]
  norm_num

lemma nodePositiveSink_nonneg {N : ℕ}
    (phenos : Fin N → M3Phenotype)
    (cicW w_cell c_cell : Fin N → ℝ) (K_m : ℝ)
    (hcic : ∀ i : Fin N, 0 ≤ cicW i)
    (hw : ∀ i : Fin N, 0 ≤ w_cell i)
    (hc : ∀ i : Fin N, 0 ≤ c_cell i)
    (hKm : 0 < K_m) :
    0 ≤ nodePositiveSink phenos cicW w_cell c_cell K_m := by
  unfold nodePositiveSink
  apply Finset.sum_nonneg
  intro i _
  have hden : 0 < K_m + c_cell i := by linarith [hKm, hc i]
  have hfrac : 0 ≤ vPos (phenos i).V_max / (K_m + c_cell i) :=
    div_nonneg (vPos_nonneg _) hden.le
  exact mul_nonneg (mul_nonneg (hcic i) (hw i)) hfrac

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
  | succ k ih =>
    unfold finGridMax
    exact max_le (hf 0) (ih (fun j => hf j.succ))

lemma le_finGridMin {m : ℕ} {f : Fin (m + 1) → ℝ} {B : ℝ}
    (hf : ∀ a : Fin (m + 1), B ≤ f a) : B ≤ finGridMin f := by
  induction m with
  | zero => exact hf 0
  | succ k ih =>
    unfold finGridMin
    exact le_min (hf 0) (ih (fun j => hf j.succ))

/-- Conservation & positivity residual `R_cons` over `N` cells and `M + 1` grid nodes. -/
noncomputable def R_cons {N M : ℕ}
    (phenos : Fin N → M3Phenotype)
    (c_next p_next : Fin (M + 1) → ℝ) (c_max : ℝ) : ℝ :=
  (∑ i : Fin N, if (phenos i).V_max < 0 then (1 : ℝ) else 0) / (N : ℝ) +
  max 0 (finGridMax c_next / c_max - 1) +
  max 0 (max (-finGridMin c_next) (-finGridMin p_next)) +
  (∑ i : Fin N,
    ((if (phenos i).r_prol < 0 then (1 : ℝ) else 0) +
     (if (phenos i).r_death < 0 then (1 : ℝ) else 0))) / (N : ℝ)

lemma R_cons_ge_Vneg_term {N M : ℕ}
    (phenos : Fin N → M3Phenotype)
    (c_next p_next : Fin (M + 1) → ℝ) (c_max : ℝ) :
    (∑ i : Fin N, if (phenos i).V_max < 0 then (1 : ℝ) else 0) / (N : ℝ) ≤
      R_cons phenos c_next p_next c_max := by
  unfold R_cons
  have h1 : 0 ≤ max 0 (finGridMax c_next / c_max - 1) := le_max_left _ _
  have h2 : 0 ≤ max 0 (max (-finGridMin c_next) (-finGridMin p_next)) := le_max_left _ _
  have h3 : 0 ≤ (∑ i : Fin N,
      ((if (phenos i).r_prol < 0 then (1 : ℝ) else 0) +
       (if (phenos i).r_death < 0 then (1 : ℝ) else 0))) / (N : ℝ) := by
    apply div_nonneg _ (Nat.cast_nonneg N)
    apply Finset.sum_nonneg
    intro i _
    positivity
  linarith

lemma R_cons_eq_zero_of_bounds {N M : ℕ}
    (phenos : Fin N → M3Phenotype)
    (c_next p_next : Fin (M + 1) → ℝ) {c_max : ℝ}
    (hc_max : 0 < c_max)
    (hV : ∀ i : Fin N, 0 ≤ (phenos i).V_max)
    (hrp : ∀ i : Fin N, 0 ≤ (phenos i).r_prol)
    (hrd : ∀ i : Fin N, 0 ≤ (phenos i).r_death)
    (hc : ∀ a : Fin (M + 1), 0 ≤ c_next a ∧ c_next a ≤ c_max)
    (hp : ∀ a : Fin (M + 1), 0 ≤ p_next a) :
    R_cons phenos c_next p_next c_max = 0 := by
  unfold R_cons
  have hV_zero : ∑ i : Fin N, (if (phenos i).V_max < 0 then (1 : ℝ) else 0) = 0 := by
    apply Finset.sum_eq_zero
    intro i _
    have : ¬ (phenos i).V_max < 0 := not_lt.mpr (hV i)
    simp [this]
  have hrate_zero :
      ∑ i : Fin N,
        ((if (phenos i).r_prol < 0 then (1 : ℝ) else 0) +
         (if (phenos i).r_death < 0 then (1 : ℝ) else 0)) = 0 := by
    apply Finset.sum_eq_zero
    intro i _
    have h1 : ¬ (phenos i).r_prol < 0 := not_lt.mpr (hrp i)
    have h2 : ¬ (phenos i).r_death < 0 := not_lt.mpr (hrd i)
    simp [h1, h2]
  have hc_max_le : finGridMax c_next ≤ c_max := finGridMax_le (fun a => (hc a).2)
  have hc_div_le : finGridMax c_next / c_max - 1 ≤ 0 := by
    have : finGridMax c_next / c_max ≤ 1 := (div_le_one hc_max).2 hc_max_le
    linarith
  have hc_min_nonneg : 0 ≤ finGridMin c_next := le_finGridMin (fun a => (hc a).1)
  have hp_min_nonneg : 0 ≤ finGridMin p_next := le_finGridMin hp
  have hpos_viol : max 0 (max (-finGridMin c_next) (-finGridMin p_next)) = 0 :=
    max_eq_left (max_le (by linarith) (by linarith))
  rw [hV_zero, hrate_zero, max_eq_left hc_div_le, hpos_viol]
  simp

/-- Per-cell total out-of-cap / negative-rate physical violation. -/
noncomputable def cellPhysViolation (p : M3Phenotype) : ℝ :=
  max 0 (-p.V_max) + max 0 (p.V_max - V_max_cap) +
  max 0 (-p.r_prol) + max 0 (p.r_prol - r_prol_cap) +
  max 0 (-p.r_death) + max 0 (p.r_death - r_death_cap) +
  max 0 (-chi_cap - p.chi) + max 0 (p.chi - chi_cap)

/-- Total out-of-cap / negative-rate physical violation gap `Δ_phys_viol`. -/
noncomputable def physViolGap {N : ℕ} (phenos : Fin N → M3Phenotype) : ℝ :=
  ∑ i : Fin N, cellPhysViolation (phenos i)

lemma cellPhysViolation_eq_zero_of_bounds {p : M3Phenotype}
    (hv0 : 0 ≤ p.V_max) (hv1 : p.V_max ≤ V_max_cap)
    (hp0 : 0 ≤ p.r_prol) (hp1 : p.r_prol ≤ r_prol_cap)
    (hd0 : 0 ≤ p.r_death) (hd1 : p.r_death ≤ r_death_cap)
    (hc0 : -chi_cap ≤ p.chi) (hc1 : p.chi ≤ chi_cap) :
    cellPhysViolation p = 0 := by
  unfold cellPhysViolation
  have e1 : max 0 (-p.V_max) = 0 := max_eq_left (by linarith)
  have e2 : max 0 (p.V_max - V_max_cap) = 0 := max_eq_left (by linarith)
  have e3 : max 0 (-p.r_prol) = 0 := max_eq_left (by linarith)
  have e4 : max 0 (p.r_prol - r_prol_cap) = 0 := max_eq_left (by linarith)
  have e5 : max 0 (-p.r_death) = 0 := max_eq_left (by linarith)
  have e6 : max 0 (p.r_death - r_death_cap) = 0 := max_eq_left (by linarith)
  have e7 : max 0 (-chi_cap - p.chi) = 0 := max_eq_left (by linarith)
  have e8 : max 0 (p.chi - chi_cap) = 0 := max_eq_left (by linarith)
  linarith

/--
**Main Theorem 2 (`distilled_student_zero_conservation_violation`)**:
1. Smooth positivity & range locks for `exp`, `softplus`, `sigmoid`, and `tanhReal`.
2. Uniform zero conservation residual (`R_cons = 0`) and zero physical violation (`physViolGap = 0`)
   across ALL `578`-parameter vectors `θ : Fin 578 → ℝ` and ALL unconstrained readout maps.
3. Explicit inadmissible-teacher witness (`V_teacher = -1 < 0`, `r_prol_teacher = 2`,
   `r_death_teacher = -1/2 < 0`) where the unconstrained teacher violates both `physViolGap > 0`
   and `R_cons > 0`, whereas the physics-locked student projection from those exact logits
   achieves `R_cons = 0` and `physViolGap = 0`.
-/
theorem distilled_student_zero_conservation_violation :
    (∀ x : ℝ,
      0 < Real.exp x ∧ 0 < softplus x ∧ 0 < sigmoid x ∧ sigmoid x < 1 ∧
      -1 < tanhReal x ∧ tanhReal x < 1) ∧
    (∀ {N M : ℕ}
      (θ : Fin 578 → ℝ)
      (logitHead : (Fin 578 → ℝ) → Fin N → Fin 4 → ℝ)
      (cicW : Fin (M + 1) → Fin N → ℝ)
      (w_cell c_cell : Fin N → ℝ)
      (K_m dt_sub c_ext p_ext alpha_c c_max p_max : ℝ)
      (gamma_c gamma_p kappa_p c_prev p_prev : Fin (M + 1) → ℝ)
      (c_nbr p_nbr : Fin (M + 1) → Fin 4 → ℝ),
      0 < K_m → 0 < dt_sub → 0 < c_max → 0 ≤ alpha_c →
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
      let phenos := studentPhenotype θ logitHead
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
        0 ≤ (phenos i).V_max ∧ (phenos i).V_max ≤ V_max_cap ∧
        0 ≤ (phenos i).r_prol ∧ (phenos i).r_prol ≤ r_prol_cap ∧
        0 ≤ (phenos i).r_death ∧ (phenos i).r_death ≤ r_death_cap ∧
        -chi_cap ≤ (phenos i).chi ∧ (phenos i).chi ≤ chi_cap) ∧
      (∀ a : Fin (M + 1), s_c_neg a = 0 ∧ 0 ≤ kappa_c a ∧ 0 ≤ c_next a ∧ c_next a ≤ c_max ∧
        0 ≤ p_next a ∧ p_next a ≤ p_max) ∧
      R_cons phenos c_next p_next c_max = 0 ∧
      physViolGap phenos = 0) ∧
    (∃ (teacherPhenos : Fin 1 → M3Phenotype),
      (teacherPhenos 0).V_max = -1 ∧
      (teacherPhenos 0).r_prol = 2 ∧
      r_prol_cap < (teacherPhenos 0).r_prol ∧
      (teacherPhenos 0).r_death = -(1 / 2 : ℝ) ∧
      0 < physViolGap teacherPhenos ∧
      (let cicW : Fin 1 → Fin 1 → ℝ := fun _ _ => 1
       let w_cell : Fin 1 → ℝ := fun _ => 1
       let c_cell : Fin 1 → ℝ := fun _ => 1
       let s_t : Fin 1 → ℝ := fun a => nodeNegativeSource teacherPhenos (cicW a) w_cell c_cell 1
       let k_t : Fin 1 → ℝ := fun a => nodePositiveSink teacherPhenos (cicW a) w_cell c_cell 1
       let c_t : Fin 1 → ℝ := fun a =>
         patankarNodeUpdate 1 1 1 0 (k_t a) 0 (s_t a) (fun _ => 1)
       let p_t : Fin 1 → ℝ := fun _ =>
         patankarNodeUpdate 1 1 1 0 0 0 0 (fun _ => 1)
       0 < R_cons teacherPhenos c_t p_t 1 ∧
       (∀ θ : Fin 578 → ℝ,
         let studentLogits : Fin 1 → Fin 4 → ℝ :=
           fun i j => match j with
             | 0 => (teacherPhenos i).V_max
             | 1 => (teacherPhenos i).r_prol
             | 2 => (teacherPhenos i).r_death
             | 3 => (teacherPhenos i).chi
         let studentPhenos := studentPhenotype θ (fun _ => studentLogits)
         let s_s : Fin 1 → ℝ := fun a =>
           nodeNegativeSource studentPhenos (cicW a) w_cell c_cell 1
         let k_s : Fin 1 → ℝ := fun a =>
           nodePositiveSink studentPhenos (cicW a) w_cell c_cell 1
         let c_s : Fin 1 → ℝ := fun a =>
           patankarNodeUpdate 1 1 1 0 (k_s a) 0 (s_s a) (fun _ => 1)
         let p_s : Fin 1 → ℝ := fun _ =>
           patankarNodeUpdate 1 1 1 0 0 0 0 (fun _ => 1)
         R_cons studentPhenos c_s p_s 1 = 0 ∧ physViolGap studentPhenos = 0))) := by
  refine ⟨?_, ?_, ?_⟩
  · intro x
    exact ⟨Real.exp_pos x, softplus_pos x, sigmoid_pos x, sigmoid_lt_one x,
      tanhReal_gt_neg_one x, tanhReal_lt_one x⟩
  · intro N M θ logitHead cicW w_cell c_cell K_m dt_sub c_ext p_ext alpha_c c_max p_max
      gamma_c gamma_p kappa_p c_prev p_prev c_nbr p_nbr
      hKm hdt hc_max halpha hcic hw hc_cell hgc hgp hkp hc_prev hc_ext hc_nbr
      hp_prev hp_ext hp_nbr
    dsimp only
    set phenos : Fin N → M3Phenotype := studentPhenotype θ logitHead
    have hbounds : ∀ i : Fin N,
        0 ≤ (phenos i).V_max ∧ (phenos i).V_max ≤ V_max_cap ∧
        0 ≤ (phenos i).r_prol ∧ (phenos i).r_prol ≤ r_prol_cap ∧
        0 ≤ (phenos i).r_death ∧ (phenos i).r_death ≤ r_death_cap ∧
        -chi_cap ≤ (phenos i).chi ∧ (phenos i).chi ≤ chi_cap :=
      fun i => m3LockedReadout_bounds (logitHead θ i)
    have hs_zero : ∀ a : Fin (M + 1),
        nodeNegativeSource phenos (cicW a) w_cell c_cell K_m = 0 :=
      fun a => nodeNegativeSource_eq_zero_of_nonneg phenos (fun i => (hbounds i).1)
        (cicW a) w_cell c_cell K_m
    have hkc_nonneg : ∀ a : Fin (M + 1),
        0 ≤ nodePositiveSink phenos (cicW a) w_cell c_cell K_m :=
      fun a => nodePositiveSink_nonneg phenos (cicW a) w_cell c_cell K_m
        (hcic a) hw hc_cell hKm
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
        (hc_prev a) hc_ext (hc_nbr a)
    have hp_box : ∀ a : Fin (M + 1),
        0 ≤ patankarNodeUpdate (p_prev a) p_ext dt_sub (gamma_p a)
          (kappa_p a) alpha_c 0 (p_nbr a) ∧
        patankarNodeUpdate (p_prev a) p_ext dt_sub (gamma_p a)
          (kappa_p a) alpha_c 0 (p_nbr a) ≤ p_max :=
      fun a => patankarNodeUpdate_box_invariant hdt (hgp a) (hkp a) halpha
        (hp_prev a) hp_ext (hp_nbr a)
    refine ⟨hbounds, fun a => ⟨hs_zero a, hkc_nonneg a, (hc_box a).1, (hc_box a).2,
      (hp_box a).1, (hp_box a).2⟩, ?_, ?_⟩
    · exact R_cons_eq_zero_of_bounds phenos _ _ hc_max
        (fun i => (hbounds i).1)
        (fun i => (hbounds i).2.2.1)
        (fun i => (hbounds i).2.2.2.2.1)
        hc_box
        (fun a => (hp_box a).1)
    · unfold physViolGap
      apply Finset.sum_eq_zero
      intro i _
      have hb := hbounds i
      exact cellPhysViolation_eq_zero_of_bounds hb.1 hb.2.1 hb.2.2.1 hb.2.2.2.1
        hb.2.2.2.2.1 hb.2.2.2.2.2.1 hb.2.2.2.2.2.2.1 hb.2.2.2.2.2.2.2
  · let teacher : Fin 1 → M3Phenotype :=
      fun _ => { V_max := -1, r_prol := 2, r_death := -(1 / 2 : ℝ), chi := 0 }
    refine ⟨teacher, rfl, rfl, ?_, rfl, ?_, ?_⟩
    · unfold r_prol_cap
      norm_num
    · unfold physViolGap cellPhysViolation teacher V_max_cap r_prol_cap r_death_cap chi_cap
      norm_num
    · dsimp only
      refine ⟨?_, ?_⟩
      · have hV_term :
            (∑ i : Fin 1, if (teacher i).V_max < 0 then (1 : ℝ) else 0) / ((1 : ℕ) : ℝ) = 1 := by
          norm_num [teacher]
        have hR_ge := R_cons_ge_Vneg_term teacher
          (fun a => patankarNodeUpdate 1 1 1 0
            (nodePositiveSink teacher (fun _ => 1) (fun _ => 1) (fun _ => 1) 1) 0
            (nodeNegativeSource teacher (fun _ => 1) (fun _ => 1) (fun _ => 1) 1)
            (fun _ => 1))
          (fun (_ : Fin 1) => patankarNodeUpdate 1 1 1 0 0 0 0 (fun _ => 1))
          1
        linarith
      · intro θ
        let studentLogits : Fin 1 → Fin 4 → ℝ :=
          fun i j => match j with
            | 0 => (teacher i).V_max
            | 1 => (teacher i).r_prol
            | 2 => (teacher i).r_death
            | 3 => (teacher i).chi
        let studentPhenos := studentPhenotype θ (fun _ => studentLogits)
        have hbounds : ∀ i : Fin 1,
            0 ≤ (studentPhenos i).V_max ∧ (studentPhenos i).V_max ≤ V_max_cap ∧
            0 ≤ (studentPhenos i).r_prol ∧ (studentPhenos i).r_prol ≤ r_prol_cap ∧
            0 ≤ (studentPhenos i).r_death ∧ (studentPhenos i).r_death ≤ r_death_cap ∧
            -chi_cap ≤ (studentPhenos i).chi ∧ (studentPhenos i).chi ≤ chi_cap :=
          fun i => m3LockedReadout_bounds (studentLogits i)
        have hs_zero : ∀ a : Fin 1,
            nodeNegativeSource studentPhenos (fun _ => 1) (fun _ => 1) (fun _ => 1) 1 = 0 :=
          fun _ => nodeNegativeSource_eq_zero_of_nonneg studentPhenos (fun i => (hbounds i).1)
            (fun _ => 1) (fun _ => 1) (fun _ => 1) 1
        have hkc_nonneg : ∀ a : Fin 1,
            0 ≤ nodePositiveSink studentPhenos (fun _ => 1) (fun _ => 1) (fun _ => 1) 1 :=
          fun _ => nodePositiveSink_nonneg studentPhenos (fun _ => 1) (fun _ => 1) (fun _ => 1) 1
            (fun _ => zero_le_one) (fun _ => zero_le_one) (fun _ => zero_le_one) zero_lt_one
        have hc_box : ∀ a : Fin 1,
            0 ≤ patankarNodeUpdate 1 1 1 0
              (nodePositiveSink studentPhenos (fun _ => 1) (fun _ => 1) (fun _ => 1) 1) 0
              (nodeNegativeSource studentPhenos (fun _ => 1) (fun _ => 1) (fun _ => 1) 1)
              (fun _ => 1) ∧
            patankarNodeUpdate 1 1 1 0
              (nodePositiveSink studentPhenos (fun _ => 1) (fun _ => 1) (fun _ => 1) 1) 0
              (nodeNegativeSource studentPhenos (fun _ => 1) (fun _ => 1) (fun _ => 1) 1)
              (fun _ => 1) ≤ 1 := by
          intro a
          rw [hs_zero a]
          exact patankarNodeUpdate_box_invariant zero_lt_one (le_refl 0) (hkc_nonneg a) (le_refl 0)
            ⟨zero_le_one, le_refl 1⟩ ⟨zero_le_one, le_refl 1⟩ (fun _ => ⟨zero_le_one, le_refl 1⟩)
        have hp_box : ∀ a : Fin 1,
            0 ≤ patankarNodeUpdate 1 1 1 0 0 0 0 (fun _ => 1) ∧
            patankarNodeUpdate 1 1 1 0 0 0 0 (fun _ => 1) ≤ 1 :=
          fun _ => patankarNodeUpdate_box_invariant zero_lt_one (le_refl 0) (le_refl 0) (le_refl 0)
            ⟨zero_le_one, le_refl 1⟩ ⟨zero_le_one, le_refl 1⟩ (fun _ => ⟨zero_le_one, le_refl 1⟩)
        refine ⟨?_, ?_⟩
        · exact R_cons_eq_zero_of_bounds studentPhenos _ _ zero_lt_one
            (fun i => (hbounds i).1)
            (fun i => (hbounds i).2.2.1)
            (fun i => (hbounds i).2.2.2.2.1)
            hc_box
            (fun a => (hp_box a).1)
        · unfold physViolGap
          apply Finset.sum_eq_zero
          intro i _
          have hb := hbounds i
          exact cellPhysViolation_eq_zero_of_bounds hb.1 hb.2.1 hb.2.2.1 hb.2.2.2.1
            hb.2.2.2.2.1 hb.2.2.2.2.2.1 hb.2.2.2.2.2.2.1 hb.2.2.2.2.2.2.2

end PhysicsLockedStudentProjection

section DistillationErrorAndLipschitz

/-- Concrete Euclidean `ℓ₂` norm on `Fin d → ℝ`. -/
noncomputable def l2Norm {d : ℕ} (v : Fin d → ℝ) : ℝ :=
  Real.sqrt (∑ i : Fin d, (v i) ^ 2)

lemma l2Norm_nonneg {d : ℕ} (v : Fin d → ℝ) : 0 ≤ l2Norm v :=
  Real.sqrt_nonneg _

lemma cauchy_schwarz_fin {d : ℕ} (a b : Fin d → ℝ) :
    (∑ i : Fin d, a i * b i) ^ 2 ≤ (∑ i : Fin d, (a i) ^ 2) * (∑ i : Fin d, (b i) ^ 2) := by
  have hdiff_nonneg : 0 ≤ ∑ i : Fin d, ∑ j : Fin d, (a i * b j - a j * b i) ^ 2 := by
    apply Finset.sum_nonneg
    intro i _
    apply Finset.sum_nonneg
    intro j _
    exact sq_nonneg _
  have hid :
      ∑ i : Fin d, ∑ j : Fin d, (a i * b j - a j * b i) ^ 2 =
        2 * ((∑ i : Fin d, (a i) ^ 2) * (∑ j : Fin d, (b j) ^ 2) -
          (∑ i : Fin d, a i * b i) ^ 2) := by
    have hsplit :
        ∑ i : Fin d, ∑ j : Fin d, (a i * b j - a j * b i) ^ 2 =
          (∑ i : Fin d, ∑ j : Fin d, (a i) ^ 2 * (b j) ^ 2) -
          2 * (∑ i : Fin d, ∑ j : Fin d, (a i * b i) * (a j * b j)) +
          (∑ i : Fin d, ∑ j : Fin d, (a j) ^ 2 * (b i) ^ 2) := by
      have hexp :
          ∑ i : Fin d, ∑ j : Fin d, (a i * b j - a j * b i) ^ 2 =
            ∑ i : Fin d, ∑ j : Fin d,
              ((a i) ^ 2 * (b j) ^ 2 - 2 * ((a i * b i) * (a j * b j)) +
                (a j) ^ 2 * (b i) ^ 2) := by
        apply Finset.sum_congr rfl
        intro i _
        apply Finset.sum_congr rfl
        intro j _
        ring
      rw [hexp]
      simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    have ht1 :
        ∑ i : Fin d, ∑ j : Fin d, (a i) ^ 2 * (b j) ^ 2 =
          (∑ i : Fin d, (a i) ^ 2) * (∑ j : Fin d, (b j) ^ 2) := by
      rw [Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro i _
      rw [← Finset.mul_sum]
    have ht2 :
        ∑ i : Fin d, ∑ j : Fin d, (a i * b i) * (a j * b j) =
          (∑ i : Fin d, a i * b i) ^ 2 := by
      rw [sq, Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro i _
      rw [← Finset.mul_sum]
    have ht3 :
        ∑ i : Fin d, ∑ j : Fin d, (a j) ^ 2 * (b i) ^ 2 =
          (∑ i : Fin d, (a i) ^ 2) * (∑ j : Fin d, (b j) ^ 2) := by
      rw [Finset.sum_comm]
      calc
        ∑ j : Fin d, ∑ i : Fin d, (a j) ^ 2 * (b i) ^ 2
            = ∑ j : Fin d, (a j) ^ 2 * (∑ i : Fin d, (b i) ^ 2) := by
              apply Finset.sum_congr rfl
              intro j _
              rw [← Finset.mul_sum]
        _ = (∑ j : Fin d, (a j) ^ 2) * (∑ i : Fin d, (b i) ^ 2) := by
              rw [← Finset.sum_mul]
    rw [hsplit, ht1, ht2, ht3]
    ring
  linarith

lemma l2Norm_add_le {d : ℕ} (a b : Fin d → ℝ) :
    l2Norm (a + b) ≤ l2Norm a + l2Norm b := by
  unfold l2Norm
  rw [Real.sqrt_le_iff]
  have ha : 0 ≤ ∑ i : Fin d, (a i) ^ 2 := Finset.sum_nonneg (fun i _ => sq_nonneg _)
  have hb : 0 ≤ ∑ i : Fin d, (b i) ^ 2 := Finset.sum_nonneg (fun i _ => sq_nonneg _)
  have hsum_nonneg :
      0 ≤ Real.sqrt (∑ i : Fin d, (a i) ^ 2) + Real.sqrt (∑ i : Fin d, (b i) ^ 2) := by
    positivity
  refine ⟨hsum_nonneg, ?_⟩
  have hcs : ∑ i : Fin d, a i * b i ≤
      Real.sqrt (∑ i : Fin d, (a i) ^ 2) * Real.sqrt (∑ i : Fin d, (b i) ^ 2) := by
    rw [← Real.sqrt_mul ha]
    exact Real.le_sqrt_of_sq_le (cauchy_schwarz_fin a b)
  have hsq_a : Real.sqrt (∑ i : Fin d, (a i) ^ 2) ^ 2 = ∑ i : Fin d, (a i) ^ 2 := Real.sq_sqrt ha
  have hsq_b : Real.sqrt (∑ i : Fin d, (b i) ^ 2) ^ 2 = ∑ i : Fin d, (b i) ^ 2 := Real.sq_sqrt hb
  have hexpand :
      ∑ i : Fin d, ((a + b) i) ^ 2 =
        (∑ i : Fin d, (a i) ^ 2) + 2 * (∑ i : Fin d, a i * b i) + (∑ i : Fin d, (b i) ^ 2) := by
    calc
      ∑ i : Fin d, ((a + b) i) ^ 2
          = ∑ i : Fin d, ((a i) ^ 2 + 2 * (a i * b i) + (b i) ^ 2) := by
            apply Finset.sum_congr rfl
            intro i _
            change (a i + b i) ^ 2 = (a i) ^ 2 + 2 * (a i * b i) + (b i) ^ 2
            ring
      _ = (∑ i : Fin d, (a i) ^ 2) + 2 * (∑ i : Fin d, a i * b i) + (∑ i : Fin d, (b i) ^ 2) := by
            simp only [Finset.sum_add_distrib, ← Finset.mul_sum]
  rw [hexpand]
  nlinarith

lemma l2Norm_sub_triangle {d : ℕ} (u v w : Fin d → ℝ) :
    l2Norm (u - w) ≤ l2Norm (u - v) + l2Norm (v - w) := by
  have hEq : u - w = (u - v) + (v - w) := by
    ext i
    change u i - w i = (u i - v i) + (v i - w i)
    ring
  rw [hEq]
  exact l2Norm_add_le (u - v) (v - w)

/-- Euclidean `L`-Lipschitz predicate on `(Fin d₁ → ℝ) → (Fin d₂ → ℝ)`. -/
def IsLip {d₁ d₂ : ℕ} (L : ℝ) (f : (Fin d₁ → ℝ) → (Fin d₂ → ℝ)) : Prop :=
  ∀ x y : Fin d₁ → ℝ, l2Norm (f x - f y) ≤ L * l2Norm (x - y)

/--
**Main Theorem 3 (`distillation_triangle_and_lipschitz_bound`)**:
1. Pointwise and uniform-over-domain generalization error triangle inequality:
   `‖F* - F_S‖₂ ≤ ‖F* - F_T‖₂ + ‖F_T - F_S‖₂`.
2. Biopsy perturbation Lipschitz bound: if the offline encoder `T_enc` is `L_enc`-Lipschitz and
   the distilled student readout `F_S` is `L`-Lipschitz, then biopsy measurement noise
   `‖e - e'‖₂ ≤ δ` perturbs student predictions by at most `L * L_enc * δ`.
-/
theorem distillation_triangle_and_lipschitz_bound :
    (∀ {d_out : ℕ} (F_star F_T F_S : Fin d_out → ℝ),
      l2Norm (F_star - F_S) ≤ l2Norm (F_star - F_T) + l2Norm (F_T - F_S)) ∧
    (∀ {ι : Type} {d_out : ℕ} (F_star F_T F_S : ι → Fin d_out → ℝ) (ε_T ε_S : ℝ),
      (∀ x : ι, l2Norm (F_star x - F_T x) ≤ ε_T) →
      (∀ x : ι, l2Norm (F_T x - F_S x) ≤ ε_S) →
      ∀ x : ι, l2Norm (F_star x - F_S x) ≤ ε_T + ε_S) ∧
    (∀ {d_bio d_out : ℕ} (L L_enc δ : ℝ)
      (T_enc : (Fin d_bio → ℝ) → (Fin 578 → ℝ))
      (F_S : (Fin 578 → ℝ) → (Fin d_out → ℝ))
      (e e' : Fin d_bio → ℝ),
      0 ≤ L → 0 ≤ L_enc → 0 ≤ δ →
      IsLip L_enc T_enc → IsLip L F_S → l2Norm (e - e') ≤ δ →
      l2Norm (F_S (T_enc e) - F_S (T_enc e')) ≤ L * L_enc * δ) := by
  refine ⟨?_, ?_, ?_⟩
  · intro d_out F_star F_T F_S
    exact l2Norm_sub_triangle F_star F_T F_S
  · intro ι d_out F_star F_T F_S ε_T ε_S hT hS x
    calc
      l2Norm (F_star x - F_S x)
          ≤ l2Norm (F_star x - F_T x) + l2Norm (F_T x - F_S x) :=
            l2Norm_sub_triangle (F_star x) (F_T x) (F_S x)
      _ ≤ ε_T + ε_S := add_le_add (hT x) (hS x)
  · intro d_bio d_out L L_enc δ T_enc F_S e e' hL hL_enc _hδ hLip_enc hLip_S hnoise
    have h1 : l2Norm (F_S (T_enc e) - F_S (T_enc e')) ≤ L * l2Norm (T_enc e - T_enc e') :=
      hLip_S (T_enc e) (T_enc e')
    have h2 : l2Norm (T_enc e - T_enc e') ≤ L_enc * l2Norm (e - e') :=
      hLip_enc e e'
    have h3 : L * l2Norm (T_enc e - T_enc e') ≤ L * (L_enc * l2Norm (e - e')) :=
      mul_le_mul_of_nonneg_left h2 hL
    have hLL : 0 ≤ L * L_enc := mul_nonneg hL hL_enc
    have h4 : (L * L_enc) * l2Norm (e - e') ≤ (L * L_enc) * δ :=
      mul_le_mul_of_nonneg_left hnoise hLL
    linarith

end DistillationErrorAndLipschitz

section ActiveLearningVarianceAcquisition

/-- Conjugate Gaussian posterior variance `(τ₀ + τ_obs)⁻¹`. -/
noncomputable def postVar (τ₀ τ_obs : ℝ) : ℝ :=
  (τ₀ + τ_obs)⁻¹

/-- Gaussian prior variance `τ₀⁻¹`. -/
noncomputable def priorVar (τ₀ : ℝ) : ℝ :=
  τ₀⁻¹

/-- Expected information gain (differential entropy reduction) `(1/2) * log(1 + σ₀² * τ_obs)`. -/
noncomputable def expectedInfoGain (σ0_sq τ_obs : ℝ) : ℝ :=
  (1 / 2 : ℝ) * Real.log (1 + σ0_sq * τ_obs)

/--
**Main Theorem 4 (`active_learning_posterior_variance_contraction`)**:
For conjugate Gaussian precision updates with prior precision `τ₀ > 0` and observation precision
`τ_obs > 0`:
1. Posterior variance `postVar τ₀ τ_obs` is strictly positive and less than `priorVar τ₀`.
2. Exact Woodbury/precision identity:
   `postVar τ₀ τ_obs = priorVar τ₀ / (1 + priorVar τ₀ * τ_obs)`.
3. Exact entropy reduction identity:
   `expectedInfoGain (priorVar τ₀) τ_obs = (1/2) * log(priorVar τ₀ / postVar τ₀ τ_obs)`.
4. Strict positivity of expected information gain for `σ₀² > 0, τ_obs > 0`.
5. Strict monotonicity of expected information gain in prior variance `σ₀²`, justifying
   maximum-variance / ensemble-disagreement query selection.
-/
theorem active_learning_posterior_variance_contraction :
    (∀ τ₀ τ_obs : ℝ, 0 < τ₀ → 0 < τ_obs →
      0 < postVar τ₀ τ_obs ∧
      postVar τ₀ τ_obs < priorVar τ₀ ∧
      postVar τ₀ τ_obs = priorVar τ₀ / (1 + priorVar τ₀ * τ_obs) ∧
      expectedInfoGain (priorVar τ₀) τ_obs =
        (1 / 2 : ℝ) * Real.log (priorVar τ₀ / postVar τ₀ τ_obs)) ∧
    (∀ σ0_sq τ_obs : ℝ, 0 < σ0_sq → 0 < τ_obs →
      0 < expectedInfoGain σ0_sq τ_obs) ∧
    (∀ σA_sq σB_sq τ_obs : ℝ, 0 < σA_sq → σA_sq < σB_sq → 0 < τ_obs →
      expectedInfoGain σA_sq τ_obs < expectedInfoGain σB_sq τ_obs) := by
  refine ⟨?_, ?_, ?_⟩
  · intro τ₀ τ_obs hτ₀ hτ_obs
    have hsum_pos : 0 < τ₀ + τ_obs := by linarith
    have hτ₀_ne : τ₀ ≠ 0 := ne_of_gt hτ₀
    have hsum_ne : τ₀ + τ_obs ≠ 0 := ne_of_gt hsum_pos
    have hpost_pos : 0 < postVar τ₀ τ_obs := by
      unfold postVar
      positivity
    have hpost_lt : postVar τ₀ τ_obs < priorVar τ₀ := by
      unfold postVar priorVar
      exact inv_strictAnti₀ hτ₀ (by linarith)
    have hwoodbury : postVar τ₀ τ_obs = priorVar τ₀ / (1 + priorVar τ₀ * τ_obs) := by
      unfold postVar priorVar
      have hden_pos : 0 < 1 + τ₀⁻¹ * τ_obs := by positivity
      have hden_ne : 1 + τ₀⁻¹ * τ_obs ≠ 0 := ne_of_gt hden_pos
      field_simp [hτ₀_ne, hsum_ne, hden_ne]
    have hentropy :
        expectedInfoGain (priorVar τ₀) τ_obs =
          (1 / 2 : ℝ) * Real.log (priorVar τ₀ / postVar τ₀ τ_obs) := by
      unfold expectedInfoGain
      have hratio : 1 + priorVar τ₀ * τ_obs = priorVar τ₀ / postVar τ₀ τ_obs := by
        unfold priorVar postVar
        field_simp [hτ₀_ne, hsum_ne]
      rw [hratio]
    exact ⟨hpost_pos, hpost_lt, hwoodbury, hentropy⟩
  · intro σ0_sq τ_obs hσ hτ
    unfold expectedInfoGain
    have hprod_pos : 0 < σ0_sq * τ_obs := mul_pos hσ hτ
    have harg_gt : 1 < 1 + σ0_sq * τ_obs := by linarith
    have hlog_pos : 0 < Real.log (1 + σ0_sq * τ_obs) := Real.log_pos harg_gt
    linarith
  · intro σA_sq σB_sq τ_obs hσA hAB hτ
    unfold expectedInfoGain
    have hA_pos : 0 < 1 + σA_sq * τ_obs := by
      have : 0 < σA_sq * τ_obs := mul_pos hσA hτ
      linarith
    have hlt_arg : 1 + σA_sq * τ_obs < 1 + σB_sq * τ_obs := by
      have hmul : σA_sq * τ_obs < σB_sq * τ_obs := mul_lt_mul_of_pos_right hAB hτ
      linarith
    have hlog_lt : Real.log (1 + σA_sq * τ_obs) < Real.log (1 + σB_sq * τ_obs) :=
      Real.log_lt_log hA_pos hlt_arg
    linarith

end ActiveLearningVarianceAcquisition

section TriModalIdentifiability

/-- Euclidean inner product on `ℝ³` (`Fin 3 → ℝ`). -/
def dot3 (u v : Fin 3 → ℝ) : ℝ :=
  ∑ i : Fin 3, u i * v i

/-- Squared Euclidean norm on `ℝ³`. -/
def sqNorm3 (v : Fin 3 → ℝ) : ℝ :=
  dot3 v v

/-- Rank-1 outer-product sensitivity Gram matrix `g gᵀ` in `ℝ^{3×3}`. -/
def rank1Gram (g : Fin 3 → ℝ) (i j : Fin 3) : ℝ :=
  g i * g j

/-- Matrix quadratic form `vᵀ G v` in `ℝ³`. -/
def quadForm3 (G : Fin 3 → Fin 3 → ℝ) (v : Fin 3 → ℝ) : ℝ :=
  ∑ i : Fin 3, ∑ j : Fin 3, v i * G i j * v j

/-- Canonical orthogonal probe vector along axis `m ∈ {0=hypoxia, 1=drug, 2=density}`. -/
def probeVec (m : Fin 3) (α : ℝ) : Fin 3 → ℝ :=
  fun i => if i = m then α else 0

/-- Single-modality sensitivity Gram matrix `g_m g_mᵀ`. -/
def gramSingle (m : Fin 3) (α : ℝ) : Fin 3 → Fin 3 → ℝ :=
  rank1Gram (probeVec m α)

/-- Tri-modal sensitivity Gram matrix `∑_{m=0}^2 g_m g_mᵀ`. -/
def gramTrimodal (α₁ α₂ α₃ : ℝ) (i j : Fin 3) : ℝ :=
  gramSingle 0 α₁ i j + gramSingle 1 α₂ i j + gramSingle 2 α₃ i j

/--
**Main Theorem 5 (`trimodal_perturbation_rank_and_identifiability`)**:
1. Exact rank-1 quadratic form identity `vᵀ (g gᵀ) v = (g ⋅ v)²`.
2. Every single rank-1 sensitivity probe `g ∈ ℝ³` has a non-zero nullspace perturbation
   `v ≠ 0` with `vᵀ (g gᵀ) v = 0` (including every canonical single-axis probe `gramSingle m α`).
3. Tri-modal probing yields `vᵀ G_tri v = α₁² v₀² + α₂² v₁² + α₃² v₂² ≥ min(α₁², α₂², α₃²) ‖v‖²`,
   which is strictly positive for all `v ≠ 0` whenever `α₁, α₂, α₃ > 0`, closing gauge degeneracy.
-/
theorem trimodal_perturbation_rank_and_identifiability :
    (∀ g v : Fin 3 → ℝ, quadForm3 (rank1Gram g) v = (dot3 g v) ^ 2) ∧
    (∀ g : Fin 3 → ℝ, ∃ v : Fin 3 → ℝ, v ≠ 0 ∧ quadForm3 (rank1Gram g) v = 0) ∧
    (∀ (m : Fin 3) (α : ℝ), ∃ v : Fin 3 → ℝ, v ≠ 0 ∧ quadForm3 (gramSingle m α) v = 0) ∧
    (∀ (α₁ α₂ α₃ : ℝ) (v : Fin 3 → ℝ),
      quadForm3 (gramTrimodal α₁ α₂ α₃) v =
        α₁ ^ 2 * (v 0) ^ 2 + α₂ ^ 2 * (v 1) ^ 2 + α₃ ^ 2 * (v 2) ^ 2) ∧
    (∀ (α₁ α₂ α₃ : ℝ) (v : Fin 3 → ℝ),
      min (α₁ ^ 2) (min (α₂ ^ 2) (α₃ ^ 2)) * sqNorm3 v ≤
        quadForm3 (gramTrimodal α₁ α₂ α₃) v) ∧
    (∀ (α₁ α₂ α₃ : ℝ) (v : Fin 3 → ℝ),
      0 < α₁ → 0 < α₂ → 0 < α₃ → v ≠ 0 →
      0 < min (α₁ ^ 2) (min (α₂ ^ 2) (α₃ ^ 2)) * sqNorm3 v ∧
      0 < quadForm3 (gramTrimodal α₁ α₂ α₃) v) := by
  have hrank1 : ∀ g v : Fin 3 → ℝ, quadForm3 (rank1Gram g) v = (dot3 g v) ^ 2 := by
    intro g v
    unfold quadForm3 rank1Gram dot3
    simp only [Fin.sum_univ_three]
    ring
  refine ⟨hrank1, ?_, ?_, ?_, ?_, ?_⟩
  · intro g
    by_cases h01 : g 0 = 0 ∧ g 1 = 0
    · let v : Fin 3 → ℝ := fun i => if i = 0 then 1 else 0
      refine ⟨v, ?_, ?_⟩
      · intro hv
        have h0 : v 0 = (0 : Fin 3 → ℝ) 0 := congrFun hv 0
        simp [v] at h0
      · rw [hrank1 g v]
        unfold dot3
        simp only [Fin.sum_univ_three, v]
        simp [h01.1, h01.2]
    · let v : Fin 3 → ℝ := fun i =>
        match i with
        | ⟨0, _⟩ => -g 1
        | ⟨1, _⟩ => g 0
        | ⟨2, _⟩ => 0
      refine ⟨v, ?_, ?_⟩
      · intro hv
        have h0 : v 0 = (0 : Fin 3 → ℝ) 0 := congrFun hv 0
        have h1 : v 1 = (0 : Fin 3 → ℝ) 1 := congrFun hv 1
        have hg1 : g 1 = 0 := by
          have : -g 1 = 0 := by simpa [v] using h0
          linarith
        have hg0 : g 0 = 0 := by simpa [v] using h1
        exact h01 ⟨hg0, hg1⟩
      · rw [hrank1 g v]
        unfold dot3
        simp only [Fin.sum_univ_three]
        have hv0 : v 0 = -g 1 := rfl
        have hv1 : v 1 = g 0 := rfl
        have hv2 : v 2 = 0 := rfl
        rw [hv0, hv1, hv2]
        ring
  · intro m α
    fin_cases m
    · let v : Fin 3 → ℝ := fun i => if i = 1 then 1 else 0
      refine ⟨v, ?_, ?_⟩
      · intro hv
        have h1 : v 1 = (0 : Fin 3 → ℝ) 1 := congrFun hv 1
        simp [v] at h1
      · unfold gramSingle
        rw [hrank1]
        unfold dot3 probeVec
        simp [v]
    · let v : Fin 3 → ℝ := fun i => if i = 0 then 1 else 0
      refine ⟨v, ?_, ?_⟩
      · intro hv
        have h0 : v 0 = (0 : Fin 3 → ℝ) 0 := congrFun hv 0
        simp [v] at h0
      · unfold gramSingle
        rw [hrank1]
        unfold dot3 probeVec
        simp [v]
    · let v : Fin 3 → ℝ := fun i => if i = 0 then 1 else 0
      refine ⟨v, ?_, ?_⟩
      · intro hv
        have h0 : v 0 = (0 : Fin 3 → ℝ) 0 := congrFun hv 0
        simp [v] at h0
      · unfold gramSingle
        rw [hrank1]
        unfold dot3 probeVec
        simp [v]
  · intro α₁ α₂ α₃ v
    unfold quadForm3 gramTrimodal gramSingle rank1Gram probeVec
    simp [Fin.sum_univ_three]
    ring
  · intro α₁ α₂ α₃ v
    have hq :
        quadForm3 (gramTrimodal α₁ α₂ α₃) v =
          α₁ ^ 2 * (v 0) ^ 2 + α₂ ^ 2 * (v 1) ^ 2 + α₃ ^ 2 * (v 2) ^ 2 := by
      unfold quadForm3 gramTrimodal gramSingle rank1Gram probeVec
      simp [Fin.sum_univ_three]
      ring
    have hnorm : sqNorm3 v = (v 0) ^ 2 + (v 1) ^ 2 + (v 2) ^ 2 := by
      unfold sqNorm3 dot3
      simp only [Fin.sum_univ_three]
      ring
    rw [hq, hnorm]
    set lam := min (α₁ ^ 2) (min (α₂ ^ 2) (α₃ ^ 2))
    have h1 : lam ≤ α₁ ^ 2 := min_le_left _ _
    have h2 : lam ≤ α₂ ^ 2 := le_trans (min_le_right _ _) (min_le_left _ _)
    have h3 : lam ≤ α₃ ^ 2 := le_trans (min_le_right _ _) (min_le_right _ _)
    have hv0 : 0 ≤ (v 0) ^ 2 := sq_nonneg _
    have hv1 : 0 ≤ (v 1) ^ 2 := sq_nonneg _
    have hv2 : 0 ≤ (v 2) ^ 2 := sq_nonneg _
    nlinarith
  · intro α₁ α₂ α₃ v hα₁ hα₂ hα₃ hv_ne
    have hq_ge :
        min (α₁ ^ 2) (min (α₂ ^ 2) (α₃ ^ 2)) * sqNorm3 v ≤
          quadForm3 (gramTrimodal α₁ α₂ α₃) v := by
      have hq :
          quadForm3 (gramTrimodal α₁ α₂ α₃) v =
            α₁ ^ 2 * (v 0) ^ 2 + α₂ ^ 2 * (v 1) ^ 2 + α₃ ^ 2 * (v 2) ^ 2 := by
        unfold quadForm3 gramTrimodal gramSingle rank1Gram probeVec
        simp [Fin.sum_univ_three]
        ring
      have hnorm : sqNorm3 v = (v 0) ^ 2 + (v 1) ^ 2 + (v 2) ^ 2 := by
        unfold sqNorm3 dot3
        simp only [Fin.sum_univ_three]
        ring
      rw [hq, hnorm]
      set lam := min (α₁ ^ 2) (min (α₂ ^ 2) (α₃ ^ 2))
      have h1 : lam ≤ α₁ ^ 2 := min_le_left _ _
      have h2 : lam ≤ α₂ ^ 2 := le_trans (min_le_right _ _) (min_le_left _ _)
      have h3 : lam ≤ α₃ ^ 2 := le_trans (min_le_right _ _) (min_le_right _ _)
      have hv0 : 0 ≤ (v 0) ^ 2 := sq_nonneg _
      have hv1 : 0 ≤ (v 1) ^ 2 := sq_nonneg _
      have hv2 : 0 ≤ (v 2) ^ 2 := sq_nonneg _
      nlinarith
    have hlam_pos : 0 < min (α₁ ^ 2) (min (α₂ ^ 2) (α₃ ^ 2)) := by
      have ha1 : 0 < α₁ ^ 2 := sq_pos_of_pos hα₁
      have ha2 : 0 < α₂ ^ 2 := sq_pos_of_pos hα₂
      have ha3 : 0 < α₃ ^ 2 := sq_pos_of_pos hα₃
      exact lt_min ha1 (lt_min ha2 ha3)
    have hnorm_pos : 0 < sqNorm3 v := by
      have hne_coord : ∃ i : Fin 3, v i ≠ 0 := Function.ne_iff.mp hv_ne
      rcases hne_coord with ⟨i, hi⟩
      have hv0 : 0 ≤ (v 0) ^ 2 := sq_nonneg _
      have hv1 : 0 ≤ (v 1) ^ 2 := sq_nonneg _
      have hv2 : 0 ≤ (v 2) ^ 2 := sq_nonneg _
      have hnorm : sqNorm3 v = (v 0) ^ 2 + (v 1) ^ 2 + (v 2) ^ 2 := by
        unfold sqNorm3 dot3
        simp only [Fin.sum_univ_three]
        ring
      rw [hnorm]
      fin_cases i
      · have : 0 < (v 0) ^ 2 := sq_pos_of_ne_zero hi
        linarith
      · have : 0 < (v 1) ^ 2 := sq_pos_of_ne_zero hi
        linarith
      · have : 0 < (v 2) ^ 2 := sq_pos_of_ne_zero hi
        linarith
    have hlow_pos : 0 < min (α₁ ^ 2) (min (α₂ ^ 2) (α₃ ^ 2)) * sqNorm3 v :=
      mul_pos hlam_pos hnorm_pos
    exact ⟨hlow_pos, lt_of_lt_of_le hlow_pos hq_ge⟩

end TriModalIdentifiability

section SramCompressionRatio

/-- Reference `100M`-parameter Foundation-Model teacher parameter count. -/
def fmParamCount : ℕ := 100000000

/-- Reference `100M`-parameter FP32 Foundation-Model teacher footprint (`400,000,000` bytes). -/
def fmBytes : ℕ := fmParamCount * fp32ByteSize

/-- `M3TANCell` FP32 memory footprint (`2,312` bytes). -/
def tanBytes : ℕ := tanParamCount * fp32ByteSize

/-- On-chip L2/SRAM budget (`2.32 MB = 2,320,000` bytes). -/
def sramLimitBytes : ℕ := 2320000

/--
**Main Theorem 6 (`fm_to_tan_compression_ratio`)**:
Exact arithmetic compression ratio between a `100M`-parameter FP32 foundation model (`400 MB`)
and the distilled `578`-parameter FP32 `M3TANCell` (`2,312 B`):
1. `fmBytes = 400000000` and `tanBytes = 2312`.
2. Integer compression ratio `fmBytes / tanBytes = 173010 > 173000`.
3. Real compression ratio `(fmBytes : ℝ) / (tanBytes : ℝ) > 173000`.
4. `1,000` heterogeneous distilled cell-type student parameter sets occupy `2,312,000 B ≤ 2.32 MB`.
-/
theorem fm_to_tan_compression_ratio :
    fmBytes = 400000000 ∧
    tanBytes = 2312 ∧
    173000 < fmBytes / tanBytes ∧
    fmBytes / tanBytes = 173010 ∧
    (173000 : ℝ) < (fmBytes : ℝ) / (tanBytes : ℝ) ∧
    1000 * tanBytes = 2312000 ∧
    1000 * tanBytes ≤ sramLimitBytes ∧
    sramLimitBytes = 2320000 := by
  unfold fmBytes fmParamCount tanBytes tanParamCount fp32ByteSize sramLimitBytes
  norm_num

end SramCompressionRatio

#print axioms distillation_zero_runtime_overhead
#print axioms distilled_student_zero_conservation_violation
#print axioms distillation_triangle_and_lipschitz_bound
#print axioms active_learning_posterior_variance_contraction
#print axioms trimodal_perturbation_rank_and_identifiability
#print axioms fm_to_tan_compression_ratio

end TANTissue.FMDistillationAndActiveLearning
