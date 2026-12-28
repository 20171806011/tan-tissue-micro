import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Data.Finset.Card
import Mathlib.Data.Fintype.Fin
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FinCases

/-!
# Module 17: 3D Stem-Cell Organoid Morphogenesis, Spatial Patterns & `OrganoidTANCell`

Self-contained, zero-`sorry`, standard-axioms-only Lean 4.36.0 formalization of
`research_organoid_morphogenesis/organoid_tan_model.py`:
1. Coupled 3D Patankar-IMEX Oxygen & Wnt Morphogen Positivity, Strict Positivity,
   Closed-Form Substep DMP Bound, and `[0, C_star]` / `[0, W_star]` Box Invariance
   (`patankar_wnt_oxygen_positivity_and_box`)
2. 26-Cone Morphological Budding Index Vanishing on Uniform Cysts vs Strict Positivity
   and Explicit Lower Bound under Localized Wnt-Focal Protrusion
   (`budding_asymmetry_vs_uniform_cyst`)
3. Monotone Wnt-Niche Maintenance, Crypt-Tip `Lgr5+` Enrichment, and Wnt-Withdrawal
   Differentiation Collapse (`wnt_niche_tip_enrichment_monotone`)
4. Hypoxic Core Lumen Cavitation Decoupled from Maximal Uniform Wnt
   (`hypoxic_core_cavitation_decoupled_from_wnt`)
5. Unconditional Exponential-Euler Dissipative Invariant Ball & 4D `OrganoidTANCell`
   Latent State Boundedness (`organoid_tan_exp_euler_invariant_ball`)
6. `OrganoidTANCell` Exact `772`-Parameter Budget (`3,088 B < 3.5 KB`), Strict `O(1)`-in-`W`,
   Branchless 32-Lane SIMT FiLM Across `3` Developmental Fates, Locked Physics Readouts,
   and `3`-Fate Simplex Conservation (`organoid_film_budget_and_o1_in_w`)
-/

namespace TANTissue.OrganoidMorphogenesisAndSpatialPatterns

open scoped BigOperators

section SharedCore

/-- Positive-part uptake operator `V_+ = max(v, 0)`. -/
def vPos (v : ℝ) : ℝ := max v 0

/-- Negative-part uptake operator `V_- = max(-v, 0)`. -/
def vNeg (v : ℝ) : ℝ := max (-v) 0

lemma vPos_nonneg (v : ℝ) : 0 ≤ vPos v :=
  le_max_right v 0

lemma vNeg_eq_zero_of_nonneg {v : ℝ} (hv : 0 ≤ v) : vNeg v = 0 := by
  unfold vNeg
  exact max_eq_right (by linarith)

/-- Analytic logistic sigmoid activation `σ(x) = (1 + exp(-x))⁻¹`. -/
noncomputable def sigmoid (x : ℝ) : ℝ :=
  (1 + Real.exp (-x))⁻¹

/-- Analytic hyperbolic tangent `tanh(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))`. -/
noncomputable def tanhReal (x : ℝ) : ℝ :=
  (Real.exp x - Real.exp (-x)) / (Real.exp x + Real.exp (-x))

lemma sigmoid_pos (x : ℝ) : 0 < sigmoid x := by
  unfold sigmoid
  positivity

lemma sigmoid_lt_one (x : ℝ) : sigmoid x < 1 := by
  unfold sigmoid
  exact inv_lt_one_of_one_lt₀ (by linarith [Real.exp_pos (-x)])

lemma sigmoid_strictMono : StrictMono sigmoid := by
  intro x₁ x₂ hx
  unfold sigmoid
  have hexp : Real.exp (-x₂) < Real.exp (-x₁) := Real.exp_strictMono (by linarith)
  have hden_pos : 0 < 1 + Real.exp (-x₂) := by positivity
  have hden_lt : 1 + Real.exp (-x₂) < 1 + Real.exp (-x₁) := by linarith
  exact inv_strictAnti₀ hden_pos hden_lt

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

end SharedCore

section PatankarWntOxygen

/-- 3D 6-neighbor Patankar-IMEX oxygen node update (`_prepare_substep_3d` / `_rbgs_3d_phase`). -/
noncomputable def patankarOxygen3DNode
    (c_prev c_ext : ℝ) (c_nbr : Fin 6 → ℝ)
    (dt_sub alpha_c gamma_bath kappa_c s_c_minus : ℝ) : ℝ :=
  (c_prev + dt_sub * (gamma_bath * c_ext + s_c_minus) + alpha_c * ∑ k : Fin 6, c_nbr k) /
    (1 + dt_sub * (gamma_bath + kappa_c) + 6 * alpha_c)

/-- 3D 6-neighbor Patankar-IMEX Wnt morphogen node update with clearance `lambda_w` and
niche source `s_w_plus`. -/
noncomputable def patankarWnt3DNode
    (w_prev w_ext : ℝ) (w_nbr : Fin 6 → ℝ)
    (dt_sub alpha_w gamma_bath kappa_w lambda_w s_w_plus : ℝ) : ℝ :=
  (w_prev + dt_sub * (gamma_bath * w_ext + s_w_plus) + alpha_w * ∑ k : Fin 6, w_nbr k) /
    (1 + dt_sub * (gamma_bath + kappa_w + lambda_w) + 6 * alpha_w)

/-- Explicit 3D CIC volumetric negative-uptake oxygen source `s_{c,-}` (`_cic_splat_3d`). -/
noncomputable def oxygenNegSource3D {N : ℕ}
    (V_O2 cicW w_cell c_cell : Fin N → ℝ) (K_m dx : ℝ) : ℝ :=
  ∑ i : Fin N, (cicW i / dx ^ 3) * w_cell i * (vNeg (V_O2 i) * c_cell i / (K_m + c_cell i))

/-- Implicit 3D CIC volumetric positive-uptake oxygen sink `κ_c` (`_cic_splat_3d`). -/
noncomputable def oxygenPosSink3D {N : ℕ}
    (V_O2 cicW w_cell c_cell : Fin N → ℝ) (K_m dx : ℝ) : ℝ :=
  ∑ i : Fin N, (cicW i / dx ^ 3) * w_cell i * (vPos (V_O2 i) / (K_m + c_cell i))

lemma oxygenNegSource3D_eq_zero_of_nonneg {N : ℕ}
    (V_O2 cicW w_cell c_cell : Fin N → ℝ) (K_m dx : ℝ)
    (hV : ∀ i : Fin N, 0 ≤ V_O2 i) :
    oxygenNegSource3D V_O2 cicW w_cell c_cell K_m dx = 0 := by
  unfold oxygenNegSource3D
  apply Finset.sum_eq_zero
  intro i _
  rw [vNeg_eq_zero_of_nonneg (hV i)]
  ring

lemma oxygenPosSink3D_nonneg {N : ℕ}
    (V_O2 cicW w_cell c_cell : Fin N → ℝ) (K_m dx : ℝ)
    (hcic : ∀ i : Fin N, 0 ≤ cicW i)
    (hw : ∀ i : Fin N, 0 ≤ w_cell i)
    (hc : ∀ i : Fin N, 0 ≤ c_cell i)
    (hKm : 0 < K_m) (hdx : 0 < dx) :
    0 ≤ oxygenPosSink3D V_O2 cicW w_cell c_cell K_m dx := by
  unfold oxygenPosSink3D
  apply Finset.sum_nonneg
  intro i _
  have hden : 0 < K_m + c_cell i := by linarith [hKm, hc i]
  have hdx3 : 0 < dx ^ 3 := pow_pos hdx 3
  have hcic_vol : 0 ≤ cicW i / dx ^ 3 := div_nonneg (hcic i) hdx3.le
  have hvfrac : 0 ≤ vPos (V_O2 i) / (K_m + c_cell i) :=
    div_nonneg (vPos_nonneg (V_O2 i)) hden.le
  exact mul_nonneg (mul_nonneg hcic_vol (hw i)) hvfrac

lemma patankarOxygen3DNode_box_and_pos
    (C_star c_prev c_ext dt_sub alpha_c gamma_bath kappa_c : ℝ)
    (c_nbr : Fin 6 → ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 < alpha_c)
    (hgamma : 0 ≤ gamma_bath) (hkappa : 0 ≤ kappa_c)
    (hc_prev : 0 ≤ c_prev ∧ c_prev ≤ C_star)
    (hc_ext : 0 ≤ c_ext ∧ c_ext ≤ C_star)
    (hc_nbr : ∀ k : Fin 6, 0 ≤ c_nbr k ∧ c_nbr k ≤ C_star) :
    let c_next := patankarOxygen3DNode c_prev c_ext c_nbr dt_sub alpha_c gamma_bath kappa_c 0
    0 ≤ c_next ∧ c_next ≤ C_star ∧
    ((0 < c_prev ∨ (0 < gamma_bath ∧ 0 < c_ext) ∨ ∃ k : Fin 6, 0 < c_nbr k) → 0 < c_next) := by
  dsimp only
  unfold patankarOxygen3DNode
  have hC : 0 ≤ C_star := le_trans hc_prev.1 hc_prev.2
  have hdt_gk : 0 ≤ dt_sub * (gamma_bath + kappa_c) := mul_nonneg hdt.le (add_nonneg hgamma hkappa)
  have hden_pos : 0 < 1 + dt_sub * (gamma_bath + kappa_c) + 6 * alpha_c := by linarith
  have hsum_nonneg : 0 ≤ ∑ k : Fin 6, c_nbr k :=
    Finset.sum_nonneg (fun k _ => (hc_nbr k).1)
  have hsum_le : ∑ k : Fin 6, c_nbr k ≤ 6 * C_star := by
    calc
      ∑ k : Fin 6, c_nbr k ≤ ∑ _k : Fin 6, C_star :=
        Finset.sum_le_sum (fun k _ => (hc_nbr k).2)
      _ = 6 * C_star := by norm_num
  have hbath_nonneg : 0 ≤ dt_sub * (gamma_bath * c_ext + 0) :=
    mul_nonneg hdt.le (by nlinarith [hgamma, hc_ext.1])
  have hnbr_term_nonneg : 0 ≤ alpha_c * ∑ k : Fin 6, c_nbr k :=
    mul_nonneg halpha.le hsum_nonneg
  have hnum_nonneg :
      0 ≤ c_prev + dt_sub * (gamma_bath * c_ext + 0) + alpha_c * ∑ k : Fin 6, c_nbr k := by
    linarith [hc_prev.1]
  have hle_C :
      (c_prev + dt_sub * (gamma_bath * c_ext + 0) + alpha_c * ∑ k : Fin 6, c_nbr k) /
          (1 + dt_sub * (gamma_bath + kappa_c) + 6 * alpha_c) ≤
        C_star := by
    rw [div_le_iff₀ hden_pos]
    have hdiff1 : dt_sub * (gamma_bath * c_ext + 0) ≤ dt_sub * gamma_bath * C_star := by
      have hg : 0 ≤ dt_sub * gamma_bath := mul_nonneg hdt.le hgamma
      calc
        dt_sub * (gamma_bath * c_ext + 0) = (dt_sub * gamma_bath) * c_ext := by ring
        _ ≤ (dt_sub * gamma_bath) * C_star := mul_le_mul_of_nonneg_left hc_ext.2 hg
        _ = dt_sub * gamma_bath * C_star := by ring
    have hdiff2 : 0 ≤ dt_sub * kappa_c * C_star :=
      mul_nonneg (mul_nonneg hdt.le hkappa) hC
    have hdiff3 : alpha_c * ∑ k : Fin 6, c_nbr k ≤ alpha_c * (6 * C_star) :=
      mul_le_mul_of_nonneg_left hsum_le halpha.le
    linarith [hc_prev.2]
  have hstrict :
      (0 < c_prev ∨ (0 < gamma_bath ∧ 0 < c_ext) ∨ ∃ k : Fin 6, 0 < c_nbr k) →
      0 < (c_prev + dt_sub * (gamma_bath * c_ext + 0) + alpha_c * ∑ k : Fin 6, c_nbr k) /
          (1 + dt_sub * (gamma_bath + kappa_c) + 6 * alpha_c) := by
    intro hsrc
    apply div_pos _ hden_pos
    rcases hsrc with hcpos | ⟨hgpos, hextpos⟩ | ⟨k, hkpos⟩
    · linarith
    · have h1 : 0 < dt_sub * (gamma_bath * c_ext + 0) :=
        mul_pos hdt (by nlinarith)
      linarith [hc_prev.1]
    · have hle_sum : c_nbr k ≤ ∑ j : Fin 6, c_nbr j :=
        Finset.single_le_sum (fun j _ => (hc_nbr j).1) (Finset.mem_univ k)
      have h1 : 0 < alpha_c * ∑ j : Fin 6, c_nbr j :=
        mul_pos halpha (lt_of_lt_of_le hkpos hle_sum)
      linarith [hc_prev.1]
  exact ⟨div_nonneg hnum_nonneg hden_pos.le, hle_C, hstrict⟩

lemma patankarWnt3DNode_bounds
    (w_prev w_ext dt_sub alpha_w gamma_bath kappa_w lambda_w s_w_plus : ℝ)
    (w_nbr : Fin 6 → ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 < alpha_w)
    (hgamma : 0 ≤ gamma_bath) (hkappa : 0 ≤ kappa_w) (hlam : 0 < lambda_w)
    (hsw : 0 ≤ s_w_plus) (hw_prev : 0 ≤ w_prev) (hw_ext : 0 ≤ w_ext)
    (hw_nbr : ∀ k : Fin 6, 0 ≤ w_nbr k) :
    let w_next :=
      patankarWnt3DNode w_prev w_ext w_nbr dt_sub alpha_w gamma_bath kappa_w lambda_w s_w_plus
    0 ≤ w_next ∧
    ((0 < w_prev ∨ (0 < gamma_bath ∧ 0 < w_ext) ∨ 0 < s_w_plus ∨ ∃ k : Fin 6, 0 < w_nbr k) →
      0 < w_next) ∧
    (∀ W_0 : ℝ, 0 ≤ W_0 → w_prev ≤ W_0 → w_ext ≤ W_0 → (∀ k : Fin 6, w_nbr k ≤ W_0) →
      w_next ≤ W_0 + (dt_sub * s_w_plus) / (1 + dt_sub * lambda_w) ∧
      W_0 + (dt_sub * s_w_plus) / (1 + dt_sub * lambda_w) ≤ W_0 + dt_sub * s_w_plus) ∧
    (∀ W_star : ℝ, 0 ≤ W_star → w_prev ≤ W_star → w_ext ≤ W_star →
      (∀ k : Fin 6, w_nbr k ≤ W_star) → s_w_plus ≤ (kappa_w + lambda_w) * W_star →
      0 ≤ w_next ∧ w_next ≤ W_star) := by
  dsimp only
  unfold patankarWnt3DNode
  set D_w : ℝ := 1 + dt_sub * (gamma_bath + kappa_w + lambda_w) + 6 * alpha_w
  have hdt_gkl : 0 ≤ dt_sub * (gamma_bath + kappa_w + lambda_w) :=
    mul_nonneg hdt.le (by linarith)
  have hDw_pos : 0 < D_w := by
    dsimp [D_w]
    linarith
  have hsum_nonneg : 0 ≤ ∑ k : Fin 6, w_nbr k :=
    Finset.sum_nonneg (fun k _ => hw_nbr k)
  have hbath_src_nonneg : 0 ≤ dt_sub * (gamma_bath * w_ext + s_w_plus) :=
    mul_nonneg hdt.le (by nlinarith)
  have hnbr_term_nonneg : 0 ≤ alpha_w * ∑ k : Fin 6, w_nbr k :=
    mul_nonneg halpha.le hsum_nonneg
  have hnum_nonneg :
      0 ≤ w_prev + dt_sub * (gamma_bath * w_ext + s_w_plus) + alpha_w * ∑ k : Fin 6, w_nbr k := by
    linarith
  have hnonneg :
      0 ≤ (w_prev + dt_sub * (gamma_bath * w_ext + s_w_plus) + alpha_w * ∑ k : Fin 6, w_nbr k) /
          D_w :=
    div_nonneg hnum_nonneg hDw_pos.le
  have hstrict :
      (0 < w_prev ∨ (0 < gamma_bath ∧ 0 < w_ext) ∨ 0 < s_w_plus ∨ ∃ k : Fin 6, 0 < w_nbr k) →
      0 < (w_prev + dt_sub * (gamma_bath * w_ext + s_w_plus) + alpha_w * ∑ k : Fin 6, w_nbr k) /
          D_w := by
    intro hsrc
    apply div_pos _ hDw_pos
    rcases hsrc with hwpos | ⟨hgpos, hextpos⟩ | hswpos | ⟨k, hkpos⟩
    · linarith
    · have h1 : 0 < dt_sub * (gamma_bath * w_ext + s_w_plus) :=
        mul_pos hdt (by nlinarith)
      linarith
    · have h1 : 0 < dt_sub * (gamma_bath * w_ext + s_w_plus) :=
        mul_pos hdt (by nlinarith)
      linarith
    · have hle_sum : w_nbr k ≤ ∑ j : Fin 6, w_nbr j :=
        Finset.single_le_sum (fun j _ => hw_nbr j) (Finset.mem_univ k)
      have h1 : 0 < alpha_w * ∑ j : Fin 6, w_nbr j :=
        mul_pos halpha (lt_of_lt_of_le hkpos hle_sum)
      linarith
  have hdmp :
      ∀ W_0 : ℝ, 0 ≤ W_0 → w_prev ≤ W_0 → w_ext ≤ W_0 → (∀ k : Fin 6, w_nbr k ≤ W_0) →
      (w_prev + dt_sub * (gamma_bath * w_ext + s_w_plus) + alpha_w * ∑ k : Fin 6, w_nbr k) / D_w ≤
          W_0 + (dt_sub * s_w_plus) / (1 + dt_sub * lambda_w) ∧
        W_0 + (dt_sub * s_w_plus) / (1 + dt_sub * lambda_w) ≤ W_0 + dt_sub * s_w_plus := by
    intro W_0 hW0 hwp hwe hwn
    set D_lam : ℝ := 1 + dt_sub * lambda_w
    have hDlam_pos : 0 < D_lam := by
      dsimp [D_lam]
      positivity
    have hDlam_ge1 : 1 ≤ D_lam := by
      dsimp [D_lam]
      have h1 : 0 ≤ dt_sub * lambda_w := mul_nonneg hdt.le hlam.le
      linarith
    have hDlam_le_Dw : D_lam ≤ D_w := by
      dsimp [D_lam, D_w]
      have h1 : 0 ≤ dt_sub * gamma_bath := mul_nonneg hdt.le hgamma
      have h2 : 0 ≤ dt_sub * kappa_w := mul_nonneg hdt.le hkappa
      linarith
    have hsum_le : ∑ k : Fin 6, w_nbr k ≤ 6 * W_0 := by
      calc
        ∑ k : Fin 6, w_nbr k ≤ ∑ _k : Fin 6, W_0 := Finset.sum_le_sum (fun k _ => hwn k)
        _ = 6 * W_0 := by norm_num
    have hbath_le : dt_sub * (gamma_bath * w_ext + s_w_plus) ≤
        dt_sub * gamma_bath * W_0 + dt_sub * s_w_plus := by
      have hg : 0 ≤ dt_sub * gamma_bath := mul_nonneg hdt.le hgamma
      have h1 : (dt_sub * gamma_bath) * w_ext ≤ (dt_sub * gamma_bath) * W_0 :=
        mul_le_mul_of_nonneg_left hwe hg
      linarith
    have hnbr_le : alpha_w * ∑ k : Fin 6, w_nbr k ≤ 6 * alpha_w * W_0 := by
      have h1 : alpha_w * ∑ k : Fin 6, w_nbr k ≤ alpha_w * (6 * W_0) :=
        mul_le_mul_of_nonneg_left hsum_le halpha.le
      linarith
    have hkl_nonneg : 0 ≤ dt_sub * (kappa_w + lambda_w) * W_0 :=
      mul_nonneg (mul_nonneg hdt.le (add_nonneg hkappa hlam.le)) hW0
    have hnum_le :
        w_prev + dt_sub * (gamma_bath * w_ext + s_w_plus) + alpha_w * ∑ k : Fin 6, w_nbr k ≤
          D_w * W_0 + dt_sub * s_w_plus := by
      dsimp [D_w]
      linarith
    have hstep1 :
        (w_prev + dt_sub * (gamma_bath * w_ext + s_w_plus) + alpha_w * ∑ k : Fin 6, w_nbr k) /
            D_w ≤
          W_0 + (dt_sub * s_w_plus) / D_w := by
      rw [div_le_iff₀ hDw_pos]
      have hmul_eq : (W_0 + (dt_sub * s_w_plus) / D_w) * D_w = D_w * W_0 + dt_sub * s_w_plus := by
        field_simp [hDw_pos.ne']
      linarith
    have hstep2 : (dt_sub * s_w_plus) / D_w ≤ (dt_sub * s_w_plus) / D_lam := by
      rw [div_le_div_iff₀ hDw_pos hDlam_pos]
      exact mul_le_mul_of_nonneg_left hDlam_le_Dw (mul_nonneg hdt.le hsw)
    have hstep3 : (dt_sub * s_w_plus) / D_lam ≤ dt_sub * s_w_plus := by
      rw [div_le_iff₀ hDlam_pos]
      have hprod_nonneg : 0 ≤ dt_sub * s_w_plus := mul_nonneg hdt.le hsw
      calc
        dt_sub * s_w_plus = (dt_sub * s_w_plus) * 1 := (mul_one _).symm
        _ ≤ (dt_sub * s_w_plus) * D_lam := mul_le_mul_of_nonneg_left hDlam_ge1 hprod_nonneg
    exact ⟨by linarith, by linarith⟩
  have hbox :
      ∀ W_star : ℝ, 0 ≤ W_star → w_prev ≤ W_star → w_ext ≤ W_star →
      (∀ k : Fin 6, w_nbr k ≤ W_star) → s_w_plus ≤ (kappa_w + lambda_w) * W_star →
      0 ≤ (w_prev + dt_sub * (gamma_bath * w_ext + s_w_plus) + alpha_w * ∑ k : Fin 6, w_nbr k) /
            D_w ∧
        (w_prev + dt_sub * (gamma_bath * w_ext + s_w_plus) + alpha_w * ∑ k : Fin 6, w_nbr k) /
            D_w ≤ W_star := by
    intro W_star _hWs hwp hwe hwn hsrc_le
    refine ⟨hnonneg, ?_⟩
    rw [div_le_iff₀ hDw_pos]
    have hsum_le : ∑ k : Fin 6, w_nbr k ≤ 6 * W_star := by
      calc
        ∑ k : Fin 6, w_nbr k ≤ ∑ _k : Fin 6, W_star := Finset.sum_le_sum (fun k _ => hwn k)
        _ = 6 * W_star := by norm_num
    have hbath_le : dt_sub * (gamma_bath * w_ext) ≤ dt_sub * gamma_bath * W_star := by
      have hg : 0 ≤ dt_sub * gamma_bath := mul_nonneg hdt.le hgamma
      calc
        dt_sub * (gamma_bath * w_ext) = (dt_sub * gamma_bath) * w_ext := by ring
        _ ≤ (dt_sub * gamma_bath) * W_star := mul_le_mul_of_nonneg_left hwe hg
        _ = dt_sub * gamma_bath * W_star := by ring
    have hsrc_dt : dt_sub * s_w_plus ≤ dt_sub * ((kappa_w + lambda_w) * W_star) :=
      mul_le_mul_of_nonneg_left hsrc_le hdt.le
    have hnbr_le : alpha_w * ∑ k : Fin 6, w_nbr k ≤ alpha_w * (6 * W_star) :=
      mul_le_mul_of_nonneg_left hsum_le halpha.le
    dsimp [D_w]
    linarith
  exact ⟨hnonneg, hstrict, hdmp, hbox⟩

/--
**Main Theorem 1 (`patankar_wnt_oxygen_positivity_and_box`)**:
1. Unconditional 3D Patankar-IMEX oxygen `[0, C_star]` box invariance and strict positivity.
2. Unconditional 3D Patankar-IMEX Wnt non-negativity, strict positivity, closed-form substep DMP
   upper bound `W_0 + (dt_sub * s_w_plus) / (1 + dt_sub * lambda_w) ≤ W_0 + dt_sub * s_w_plus`,
   and source-bounded `[0, W_star]` box invariance.
3. Coupled physics-locked 2-field reduction: sigmoid-locked `V_O2` drives `oxygenNegSource3D = 0`
   and `0 ≤ oxygenPosSink3D`, preserving both `[0, C_star]` and `[0, W_star]` simultaneously.
-/
theorem patankar_wnt_oxygen_positivity_and_box :
    (∀ (C_star c_prev c_ext dt_sub alpha_c gamma_bath kappa_c : ℝ) (c_nbr : Fin 6 → ℝ),
      0 < dt_sub → 0 < alpha_c → 0 ≤ gamma_bath → 0 ≤ kappa_c →
      (0 ≤ c_prev ∧ c_prev ≤ C_star) → (0 ≤ c_ext ∧ c_ext ≤ C_star) →
      (∀ k : Fin 6, 0 ≤ c_nbr k ∧ c_nbr k ≤ C_star) →
      let c_next := patankarOxygen3DNode c_prev c_ext c_nbr dt_sub alpha_c gamma_bath kappa_c 0
      0 ≤ c_next ∧ c_next ≤ C_star ∧
      ((0 < c_prev ∨ (0 < gamma_bath ∧ 0 < c_ext) ∨ ∃ k : Fin 6, 0 < c_nbr k) → 0 < c_next)) ∧
    (∀ (w_prev w_ext dt_sub alpha_w gamma_bath kappa_w lambda_w s_w_plus : ℝ) (w_nbr : Fin 6 → ℝ),
      0 < dt_sub → 0 < alpha_w → 0 ≤ gamma_bath → 0 ≤ kappa_w → 0 < lambda_w →
      0 ≤ s_w_plus → 0 ≤ w_prev → 0 ≤ w_ext → (∀ k : Fin 6, 0 ≤ w_nbr k) →
      let w_next :=
        patankarWnt3DNode w_prev w_ext w_nbr dt_sub alpha_w gamma_bath kappa_w lambda_w s_w_plus
      0 ≤ w_next ∧
      ((0 < w_prev ∨ (0 < gamma_bath ∧ 0 < w_ext) ∨ 0 < s_w_plus ∨ ∃ k : Fin 6, 0 < w_nbr k) →
        0 < w_next) ∧
      (∀ W_0 : ℝ, 0 ≤ W_0 → w_prev ≤ W_0 → w_ext ≤ W_0 → (∀ k : Fin 6, w_nbr k ≤ W_0) →
        w_next ≤ W_0 + (dt_sub * s_w_plus) / (1 + dt_sub * lambda_w) ∧
        W_0 + (dt_sub * s_w_plus) / (1 + dt_sub * lambda_w) ≤ W_0 + dt_sub * s_w_plus) ∧
      (∀ W_star : ℝ, 0 ≤ W_star → w_prev ≤ W_star → w_ext ≤ W_star →
        (∀ k : Fin 6, w_nbr k ≤ W_star) → s_w_plus ≤ (kappa_w + lambda_w) * W_star →
        0 ≤ w_next ∧ w_next ≤ W_star)) ∧
    (∀ {N : ℕ} (V_O2_cap K_m dx dt_sub alpha_c alpha_w gamma_bath kappa_w lambda_w s_w_plus : ℝ)
      (C_star W_star c_prev c_ext w_prev w_ext : ℝ)
      (logits cicW w_cell c_cell : Fin N → ℝ) (c_nbr w_nbr : Fin 6 → ℝ),
      0 < V_O2_cap → 0 < K_m → 0 < dx →
      0 < dt_sub → 0 < alpha_c → 0 < alpha_w →
      0 ≤ gamma_bath → 0 ≤ kappa_w → 0 < lambda_w →
      0 ≤ s_w_plus → s_w_plus ≤ (kappa_w + lambda_w) * W_star →
      (∀ i : Fin N, 0 ≤ cicW i) → (∀ i : Fin N, 0 ≤ w_cell i) → (∀ i : Fin N, 0 ≤ c_cell i) →
      (0 ≤ c_prev ∧ c_prev ≤ C_star) → (0 ≤ c_ext ∧ c_ext ≤ C_star) →
      (∀ k : Fin 6, 0 ≤ c_nbr k ∧ c_nbr k ≤ C_star) →
      (0 ≤ w_prev ∧ w_prev ≤ W_star) → (0 ≤ w_ext ∧ w_ext ≤ W_star) →
      (∀ k : Fin 6, 0 ≤ w_nbr k ∧ w_nbr k ≤ W_star) →
      let V_O2 := fun i : Fin N => V_O2_cap * sigmoid (logits i)
      let s_c_minus := oxygenNegSource3D V_O2 cicW w_cell c_cell K_m dx
      let kappa_c := oxygenPosSink3D V_O2 cicW w_cell c_cell K_m dx
      let c_next := patankarOxygen3DNode c_prev c_ext c_nbr dt_sub alpha_c gamma_bath kappa_c s_c_minus
      let w_next :=
        patankarWnt3DNode w_prev w_ext w_nbr dt_sub alpha_w gamma_bath kappa_w lambda_w s_w_plus
      (∀ i : Fin N, 0 < V_O2 i ∧ V_O2 i < V_O2_cap) ∧
      s_c_minus = 0 ∧
      0 ≤ kappa_c ∧
      0 ≤ c_next ∧ c_next ≤ C_star ∧
      0 ≤ w_next ∧ w_next ≤ W_star) := by
  refine ⟨?_, ?_, ?_⟩
  · intro C_star c_prev c_ext dt_sub alpha_c gamma_bath kappa_c c_nbr
      hdt halpha hgamma hkappa hcprev hcext hcnbr
    exact patankarOxygen3DNode_box_and_pos C_star c_prev c_ext dt_sub alpha_c gamma_bath kappa_c
      c_nbr hdt halpha hgamma hkappa hcprev hcext hcnbr
  · intro w_prev w_ext dt_sub alpha_w gamma_bath kappa_w lambda_w s_w_plus w_nbr
      hdt halpha hgamma hkappa hlam hsw hwp hwe hwn
    exact patankarWnt3DNode_bounds w_prev w_ext dt_sub alpha_w gamma_bath kappa_w lambda_w s_w_plus
      w_nbr hdt halpha hgamma hkappa hlam hsw hwp hwe hwn
  · intro N V_O2_cap K_m dx dt_sub alpha_c alpha_w gamma_bath kappa_w lambda_w s_w_plus
      C_star W_star c_prev c_ext w_prev w_ext logits cicW w_cell c_cell c_nbr w_nbr
      hVcap hKm hdx hdt hac haw hgb hkw hlam hsw hsw_le hcic hw hc hcprev hcext hcnbr
      hwprev hwext hwnbr
    dsimp only
    have hV_bounds : ∀ i : Fin N, 0 < V_O2_cap * sigmoid (logits i) ∧
        V_O2_cap * sigmoid (logits i) < V_O2_cap := by
      intro i
      have hs0 := sigmoid_pos (logits i)
      have hs1 := sigmoid_lt_one (logits i)
      refine ⟨mul_pos hVcap hs0, ?_⟩
      calc
        V_O2_cap * sigmoid (logits i) < V_O2_cap * 1 := mul_lt_mul_of_pos_left hs1 hVcap
        _ = V_O2_cap := mul_one V_O2_cap
    have hsc0 :
        oxygenNegSource3D (fun i => V_O2_cap * sigmoid (logits i)) cicW w_cell c_cell K_m dx = 0 :=
      oxygenNegSource3D_eq_zero_of_nonneg _ cicW w_cell c_cell K_m dx
        (fun i => (hV_bounds i).1.le)
    have hkc_nonneg :
        0 ≤ oxygenPosSink3D (fun i => V_O2_cap * sigmoid (logits i)) cicW w_cell c_cell K_m dx :=
      oxygenPosSink3D_nonneg _ cicW w_cell c_cell K_m dx hcic hw hc hKm hdx
    have hc_box := patankarOxygen3DNode_box_and_pos C_star c_prev c_ext dt_sub alpha_c gamma_bath
      (oxygenPosSink3D (fun i => V_O2_cap * sigmoid (logits i)) cicW w_cell c_cell K_m dx)
      c_nbr hdt hac hgb hkc_nonneg hcprev hcext hcnbr
    have hw_bounds := patankarWnt3DNode_bounds w_prev w_ext dt_sub alpha_w gamma_bath kappa_w
      lambda_w s_w_plus w_nbr hdt haw hgb hkw hlam hsw hwprev.1 hwext.1 (fun k => (hwnbr k).1)
    have hW_nonneg : 0 ≤ W_star := le_trans hwprev.1 hwprev.2
    have hw_box := hw_bounds.2.2.2 W_star hW_nonneg hwprev.2 hwext.2 (fun k => (hwnbr k).2) hsw_le
    refine ⟨hV_bounds, hsc0, hkc_nonneg, ?_, ?_, hw_box.1, hw_box.2⟩
    · rw [hsc0]
      exact hc_box.1
    · rw [hsc0]
      exact hc_box.2.1

end PatankarWntOxygen

section BuddingAsymmetry

/-- Arithmetic mean over `M` radial lattice cones (`compute_organoid_metrics`). -/
noncomputable def coneMean {M : ℕ} (R : Fin M → ℝ) : ℝ :=
  (∑ i : Fin M, R i) / (M : ℝ)

/-- Population variance over `M` radial lattice cones. -/
noncomputable def coneVariance {M : ℕ} (R : Fin M → ℝ) : ℝ :=
  (∑ i : Fin M, (R i - coneMean R) ^ 2) / (M : ℝ)

/-- Population standard deviation over `M` radial lattice cones. -/
noncomputable def coneStd {M : ℕ} (R : Fin M → ℝ) : ℝ :=
  Real.sqrt (coneVariance R)

/-- Recursive maximum over non-empty `Fin (m + 1) → ℝ` cone radii. -/
def finMax : {m : ℕ} → (Fin (m + 1) → ℝ) → ℝ
  | 0, f => f 0
  | _ + 1, f => max (f 0) (finMax (fun k => f k.succ))

/-- Exact median predicate on `Fin M → ℝ`: at least half of cones lie `≤ med` and `≥ med`. -/
def IsConeMedian {M : ℕ} (R : Fin M → ℝ) (med : ℝ) : Prop :=
  open Classical in
  M ≤ 2 * (Finset.univ.filter (fun i : Fin M => R i ≤ med)).card ∧
  M ≤ 2 * (Finset.univ.filter (fun i : Fin M => med ≤ R i)).card

/-- Morphological budding index `std(R) / mean(R) + 0.5 * (max(R) - med(R)) / mean(R)`
(`organoid_tan_model.py:2951`). -/
noncomputable def buddingIndex {m : ℕ} (R : Fin (m + 1) → ℝ) (med : ℝ) : ℝ :=
  coneStd R / coneMean R + (1 / 2 : ℝ) * (finMax R - med) / coneMean R

lemma finMax_ge {m : ℕ} (f : Fin (m + 1) → ℝ) (i : Fin (m + 1)) : f i ≤ finMax f := by
  induction m with
  | zero =>
      fin_cases i
      rfl
  | succ m ih =>
      rcases i with ⟨k, hk⟩
      cases k with
      | zero =>
          unfold finMax
          exact le_max_left _ _
      | succ k =>
          unfold finMax
          exact le_trans (ih (fun j => f j.succ) ⟨k, Nat.lt_of_succ_lt_succ hk⟩) (le_max_right _ _)

lemma finMax_const {m : ℕ} (c : ℝ) : finMax (fun _ : Fin (m + 1) => c) = c := by
  induction m with
  | zero => rfl
  | succ m ih =>
      unfold finMax
      rw [ih, max_self]

lemma coneMean_const {m : ℕ} (c : ℝ) : coneMean (fun _ : Fin (m + 1) => c) = c := by
  unfold coneMean
  have hm_pos : (0 : ℝ) < ((m + 1 : ℕ) : ℝ) := Nat.cast_pos.mpr (Nat.succ_pos m)
  have hsum : ∑ _i : Fin (m + 1), c = ((m + 1 : ℕ) : ℝ) * c := by
    rw [Finset.sum_const, Finset.card_fin, nsmul_eq_mul]
  rw [hsum]
  exact mul_div_cancel_left₀ c hm_pos.ne'

lemma coneVariance_const {m : ℕ} (c : ℝ) : coneVariance (fun _ : Fin (m + 1) => c) = 0 := by
  unfold coneVariance
  rw [coneMean_const]
  simp

/--
**Main Theorem 2 (`budding_asymmetry_vs_uniform_cyst`)**:
1. On any uniform-radius cyst (`R_i = R_0 > 0`), the unique median is `R_0`, `coneStd = 0`,
   `finMax = R_0`, and `buddingIndex R med = 0`.
2. Whenever a localized Wnt-focal bud set `B` (`1 ≤ B.card`, `2 * B.card < m + 1`) elevates
   cone radii by `δ > 0` (`R_0 + δ ≤ R i` on `B`, `R i = R_0` outside `B`):
   - the unique median remains `R_0`;
   - `coneVariance R ≥ (((m + 1 : ℝ) - (B.card : ℝ)) * (B.card : ℝ) / ((m + 1 : ℝ) ^ 2)) * δ ^ 2 > 0`;
   - `0 < coneMean R`, `0 < coneStd R`, `0 < buddingIndex R R_0`, and strictly
     `(1 / 2 : ℝ) * δ / coneMean R < buddingIndex R R_0`.
3. Concrete 26-cone (`DIRS_26`, `n_foci = 5`) non-vacuous witness separating uniform cyst (`0`)
   from 5-foci protruding budding organoid (`> 0`).
-/
theorem budding_asymmetry_vs_uniform_cyst :
    (∀ (m : ℕ) (R_0 : ℝ), 0 < R_0 →
      let R : Fin (m + 1) → ℝ := fun _ => R_0
      coneMean R = R_0 ∧
      coneVariance R = 0 ∧
      coneStd R = 0 ∧
      finMax R = R_0 ∧
      (∀ med : ℝ, IsConeMedian R med ↔ med = R_0) ∧
      buddingIndex R R_0 = 0 ∧
      (∀ med : ℝ, IsConeMedian R med → buddingIndex R med = 0)) ∧
    (∀ (m : ℕ) (R_0 δ : ℝ) (B : Finset (Fin (m + 1))) (R : Fin (m + 1) → ℝ),
      0 < R_0 → 0 < δ → 1 ≤ B.card → 2 * B.card < m + 1 →
      (∀ i : Fin (m + 1), i ∉ B → R i = R_0) →
      (∀ i : Fin (m + 1), i ∈ B → R_0 + δ ≤ R i) →
      (∀ med : ℝ, IsConeMedian R med ↔ med = R_0) ∧
      0 < coneMean R ∧
      ((((m + 1 : ℝ) - (B.card : ℝ)) * (B.card : ℝ) / ((m + 1 : ℝ) ^ 2)) * δ ^ 2 ≤
        coneVariance R) ∧
      0 < coneVariance R ∧
      0 < coneStd R ∧
      (1 / 2 : ℝ) * δ / coneMean R < buddingIndex R R_0 ∧
      0 < buddingIndex R R_0) ∧
    (∃ (R_cyst R_bud : Fin 26 → ℝ),
      buddingIndex R_cyst (1 / 2) = 0 ∧
      (∀ med : ℝ, IsConeMedian R_cyst med ↔ med = 1 / 2) ∧
      (∀ med : ℝ, IsConeMedian R_bud med ↔ med = 1 / 2) ∧
      (1 / 2 : ℝ) * (1 / 4) / coneMean R_bud < buddingIndex R_bud (1 / 2) ∧
      0 < buddingIndex R_bud (1 / 2)) := by
  have hcyst :
      ∀ (m : ℕ) (R_0 : ℝ), 0 < R_0 →
        let R : Fin (m + 1) → ℝ := fun _ => R_0
        coneMean R = R_0 ∧
        coneVariance R = 0 ∧
        coneStd R = 0 ∧
        finMax R = R_0 ∧
        (∀ med : ℝ, IsConeMedian R med ↔ med = R_0) ∧
        buddingIndex R R_0 = 0 ∧
        (∀ med : ℝ, IsConeMedian R med → buddingIndex R med = 0) := by
    intro m R_0 _hR0
    dsimp only
    set R : Fin (m + 1) → ℝ := fun _ => R_0
    have hmean : coneMean R = R_0 := coneMean_const R_0
    have hvar : coneVariance R = 0 := coneVariance_const R_0
    have hstd : coneStd R = 0 := by
      unfold coneStd
      rw [hvar, Real.sqrt_zero]
    have hmax : finMax R = R_0 := finMax_const R_0
    have hmed : ∀ med : ℝ, IsConeMedian R med ↔ med = R_0 := by
      intro med
      classical
      constructor
      · intro ⟨hlo, hhi⟩
        rcases lt_trichotomy med R_0 with hlt | rfl | hgt
        · have hemp : Finset.univ.filter (fun i : Fin (m + 1) => R i ≤ med) = ∅ := by
            rw [Finset.filter_eq_empty_iff]
            intro i _
            dsimp [R]
            linarith
          rw [hemp, Finset.card_empty] at hlo
          omega
        · rfl
        · have hemp : Finset.univ.filter (fun i : Fin (m + 1) => med ≤ R i) = ∅ := by
            rw [Finset.filter_eq_empty_iff]
            intro i _
            dsimp [R]
            linarith
          rw [hemp, Finset.card_empty] at hhi
          omega
      · intro hEq
        rw [hEq]
        unfold IsConeMedian
        have hf1 : Finset.univ.filter (fun i : Fin (m + 1) => R i ≤ R_0) = Finset.univ := by
          ext i
          simp [R]
        rw [hf1, Finset.card_fin]
        omega
    have hbud : buddingIndex R R_0 = 0 := by
      unfold buddingIndex
      rw [hstd, hmax, hmean]
      ring
    refine ⟨hmean, hvar, hstd, hmax, hmed, hbud, ?_⟩
    intro med hm
    rw [(hmed med).mp hm]
    exact hbud
  have hbud_gen :
      ∀ (m : ℕ) (R_0 δ : ℝ) (B : Finset (Fin (m + 1))) (R : Fin (m + 1) → ℝ),
        0 < R_0 → 0 < δ → 1 ≤ B.card → 2 * B.card < m + 1 →
        (∀ i : Fin (m + 1), i ∉ B → R i = R_0) →
        (∀ i : Fin (m + 1), i ∈ B → R_0 + δ ≤ R i) →
        (∀ med : ℝ, IsConeMedian R med ↔ med = R_0) ∧
        0 < coneMean R ∧
        ((((m + 1 : ℝ) - (B.card : ℝ)) * (B.card : ℝ) / ((m + 1 : ℝ) ^ 2)) * δ ^ 2 ≤
          coneVariance R) ∧
        0 < coneVariance R ∧
        0 < coneStd R ∧
        (1 / 2 : ℝ) * δ / coneMean R < buddingIndex R R_0 ∧
        0 < buddingIndex R R_0 := by
    intro m R_0 δ B R hR0 hdelta hB1 hB2 hOut hIn
    classical
    set Bc : Finset (Fin (m + 1)) := Finset.univ.filter (fun i : Fin (m + 1) => i ∉ B)
    have hdisj : Disjoint B Bc := by
      rw [Finset.disjoint_left]
      intro i hiB hiBc
      exact (Finset.mem_filter.mp hiBc).2 hiB
    have hunion : B ∪ Bc = Finset.univ := by
      ext i
      simp only [Finset.mem_union, Finset.mem_univ, iff_true, Bc, Finset.mem_filter, true_and]
      exact em (i ∈ B)
    have hcard_sum : B.card + Bc.card = m + 1 := by
      have h1 := Finset.card_union_of_disjoint hdisj
      rw [hunion, Finset.card_fin] at h1
      exact h1.symm
    have hR_ge : ∀ i : Fin (m + 1), R_0 ≤ R i := by
      intro i
      by_cases hi : i ∈ B
      · linarith [hIn i hi]
      · rw [hOut i hi]
    have hmed : ∀ med : ℝ, IsConeMedian R med ↔ med = R_0 := by
      intro med
      constructor
      · intro ⟨hlo, hhi⟩
        rcases lt_trichotomy med R_0 with hlt | rfl | hgt
        · have hemp : Finset.univ.filter (fun i : Fin (m + 1) => R i ≤ med) = ∅ := by
            rw [Finset.filter_eq_empty_iff]
            intro i _
            linarith [hR_ge i]
          rw [hemp, Finset.card_empty] at hlo
          omega
        · rfl
        · have hsub : Finset.univ.filter (fun i : Fin (m + 1) => med ≤ R i) ⊆ B := by
            intro i hi
            have hle : med ≤ R i := (Finset.mem_filter.mp hi).2
            by_contra hnot
            rw [hOut i hnot] at hle
            linarith
          have hcard_le := Finset.card_le_card hsub
          omega
      · intro hEq
        rw [hEq]
        unfold IsConeMedian
        have hsub1 : Bc ⊆ Finset.univ.filter (fun i : Fin (m + 1) => R i ≤ R_0) := by
          intro i hi
          have hnot : i ∉ B := (Finset.mem_filter.mp hi).2
          exact Finset.mem_filter.mpr ⟨Finset.mem_univ i, by rw [hOut i hnot]⟩
        have hf2 : Finset.univ.filter (fun i : Fin (m + 1) => R_0 ≤ R i) = Finset.univ := by
          ext i
          simp [hR_ge i]
        have hcard1 : Bc.card ≤ (Finset.univ.filter (fun i : Fin (m + 1) => R i ≤ R_0)).card :=
          Finset.card_le_card hsub1
        rw [hf2, Finset.card_fin]
        omega
    set μ : ℝ := coneMean R
    have hn_pos : (0 : ℝ) < (m + 1 : ℝ) := by
      have hnat : (0 : ℝ) < ((m + 1 : ℕ) : ℝ) := Nat.cast_pos.mpr (Nat.succ_pos m)
      push_cast at hnat
      exact hnat
    have hn_cast : ((m + 1 : ℕ) : ℝ) = (m + 1 : ℝ) := by push_cast; ring
    have hsum_R_ge : (m + 1 : ℝ) * R_0 ≤ ∑ i : Fin (m + 1), R i := by
      calc
        (m + 1 : ℝ) * R_0 = ∑ _i : Fin (m + 1), R_0 := by
          rw [Finset.sum_const, Finset.card_fin, nsmul_eq_mul, hn_cast]
        _ ≤ ∑ i : Fin (m + 1), R i := Finset.sum_le_sum (fun i _ => hR_ge i)
    have hmean_ge : R_0 ≤ μ := by
      dsimp [μ]
      unfold coneMean
      rw [hn_cast]
      exact (le_div_iff₀ hn_pos).mpr (by linarith)
    have hmean_pos : 0 < μ := lt_of_lt_of_le hR0 hmean_ge
    have hsum_split : ∀ f : Fin (m + 1) → ℝ,
        ∑ i : Fin (m + 1), f i = (∑ i ∈ B, f i) + (∑ i ∈ Bc, f i) := by
      intro f
      rw [← hunion, Finset.sum_union hdisj]
    have hsum_dev_zero : ∑ i : Fin (m + 1), (R i - μ) = 0 := by
      rw [Finset.sum_sub_distrib]
      have hsum_R : ∑ i : Fin (m + 1), R i = (m + 1 : ℝ) * μ := by
        dsimp [μ]
        unfold coneMean
        rw [hn_cast]
        exact (mul_div_cancel₀ _ hn_pos.ne').symm
      have hsum_mu : ∑ _i : Fin (m + 1), μ = (m + 1 : ℝ) * μ := by
        rw [Finset.sum_const, Finset.card_fin, nsmul_eq_mul, hn_cast]
      linarith
    have hsum_Bc_dev : ∑ i ∈ Bc, (R i - μ) = (Bc.card : ℝ) * (R_0 - μ) := by
      calc
        ∑ i ∈ Bc, (R i - μ) = ∑ _i ∈ Bc, (R_0 - μ) := by
          apply Finset.sum_congr rfl
          intro i hi
          rw [hOut i (Finset.mem_filter.mp hi).2]
        _ = (Bc.card : ℝ) * (R_0 - μ) := by rw [Finset.sum_const, nsmul_eq_mul]
    have hSB_eq : ∑ i ∈ B, (R i - μ) = (Bc.card : ℝ) * (μ - R_0) := by
      have hsp := hsum_split (fun i => R i - μ)
      rw [hsum_dev_zero, hsum_Bc_dev] at hsp
      linarith
    have hmean_diff_lb : (B.card : ℝ) * δ ≤ (m + 1 : ℝ) * (μ - R_0) := by
      have hsp := hsum_split R
      have hsum_Bc_R : ∑ i ∈ Bc, R i = (Bc.card : ℝ) * R_0 := by
        calc
          ∑ i ∈ Bc, R i = ∑ _i ∈ Bc, R_0 := by
            apply Finset.sum_congr rfl
            intro i hi
            rw [hOut i (Finset.mem_filter.mp hi).2]
          _ = (Bc.card : ℝ) * R_0 := by rw [Finset.sum_const, nsmul_eq_mul]
      have hsum_B_R : (B.card : ℝ) * (R_0 + δ) ≤ ∑ i ∈ B, R i := by
        calc
          (B.card : ℝ) * (R_0 + δ) = ∑ _i ∈ B, (R_0 + δ) := by
            rw [Finset.sum_const, nsmul_eq_mul]
          _ ≤ ∑ i ∈ B, R i := Finset.sum_le_sum (fun i hi => hIn i hi)
      have hsum_tot : ∑ i : Fin (m + 1), R i = (m + 1 : ℝ) * μ := by
        dsimp [μ]
        unfold coneMean
        rw [hn_cast]
        exact (mul_div_cancel₀ _ hn_pos.ne').symm
      have hcard_real : (B.card : ℝ) + (Bc.card : ℝ) = (m + 1 : ℝ) := by
        exact_mod_cast hcard_sum
      nlinarith
    have hb_pos : (0 : ℝ) < (B.card : ℝ) := Nat.cast_pos.mpr hB1
    have hcs_B : (∑ i ∈ B, (R i - μ)) ^ 2 ≤ (B.card : ℝ) * ∑ i ∈ B, (R i - μ) ^ 2 := by
      set S_B : ℝ := ∑ i ∈ B, (R i - μ)
      have hsq_nonneg : 0 ≤ ∑ i ∈ B, ((B.card : ℝ) * (R i - μ) - S_B) ^ 2 :=
        Finset.sum_nonneg (fun _ _ => sq_nonneg _)
      have hexpand :
          ∑ i ∈ B, ((B.card : ℝ) * (R i - μ) - S_B) ^ 2 =
            (B.card : ℝ) * ((B.card : ℝ) * ∑ i ∈ B, (R i - μ) ^ 2 - S_B ^ 2) := by
        have hterm :
            ∀ i : Fin (m + 1),
              ((B.card : ℝ) * (R i - μ) - S_B) ^ 2 =
                (B.card : ℝ) ^ 2 * (R i - μ) ^ 2 - 2 * (B.card : ℝ) * S_B * (R i - μ) + S_B ^ 2 := by
          intro i
          ring
        calc
          ∑ i ∈ B, ((B.card : ℝ) * (R i - μ) - S_B) ^ 2
              = ∑ i ∈ B, ((B.card : ℝ) ^ 2 * (R i - μ) ^ 2 -
                  2 * (B.card : ℝ) * S_B * (R i - μ) + S_B ^ 2) :=
                Finset.sum_congr rfl (fun i _ => hterm i)
          _ = ∑ i ∈ B, ((B.card : ℝ) ^ 2 * (R i - μ) ^ 2 - 2 * (B.card : ℝ) * S_B * (R i - μ)) +
                ∑ _i ∈ B, S_B ^ 2 := Finset.sum_add_distrib
          _ = (∑ i ∈ B, (B.card : ℝ) ^ 2 * (R i - μ) ^ 2) -
                (∑ i ∈ B, 2 * (B.card : ℝ) * S_B * (R i - μ)) + (B.card : ℝ) * S_B ^ 2 := by
                rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]
          _ = (B.card : ℝ) ^ 2 * (∑ i ∈ B, (R i - μ) ^ 2) -
                2 * (B.card : ℝ) * S_B * (∑ i ∈ B, (R i - μ)) + (B.card : ℝ) * S_B ^ 2 := by
                rw [← Finset.mul_sum, ← Finset.mul_sum]
          _ = (B.card : ℝ) * ((B.card : ℝ) * ∑ i ∈ B, (R i - μ) ^ 2 - S_B ^ 2) := by
                dsimp [S_B]
                ring
      rw [hexpand] at hsq_nonneg
      have hfactor : 0 ≤ (B.card : ℝ) * ∑ i ∈ B, (R i - μ) ^ 2 - S_B ^ 2 :=
        nonneg_of_mul_nonneg_right hsq_nonneg hb_pos
      dsimp [S_B] at hfactor
      linarith
    have hsum_Bc_sq : ∑ i ∈ Bc, (R i - μ) ^ 2 = (Bc.card : ℝ) * (R_0 - μ) ^ 2 := by
      calc
        ∑ i ∈ Bc, (R i - μ) ^ 2 = ∑ _i ∈ Bc, (R_0 - μ) ^ 2 := by
          apply Finset.sum_congr rfl
          intro i hi
          rw [hOut i (Finset.mem_filter.mp hi).2]
        _ = (Bc.card : ℝ) * (R_0 - μ) ^ 2 := by rw [Finset.sum_const, nsmul_eq_mul]
    have hsum_B_lb :
        ((Bc.card : ℝ) ^ 2 / (B.card : ℝ)) * (μ - R_0) ^ 2 ≤ ∑ i ∈ B, (R i - μ) ^ 2 := by
      rw [hSB_eq] at hcs_B
      rw [div_mul_eq_mul_div, div_le_iff₀ hb_pos]
      have hsq_eq : ((Bc.card : ℝ) * (μ - R_0)) ^ 2 = (Bc.card : ℝ) ^ 2 * (μ - R_0) ^ 2 := by ring
      linarith [hcs_B, hsq_eq]
    have hcard_real : (B.card : ℝ) + (Bc.card : ℝ) = (m + 1 : ℝ) := by
      exact_mod_cast hcard_sum
    have hbc_eq : (Bc.card : ℝ) = (m + 1 : ℝ) - (B.card : ℝ) := by linarith
    have htot_sq_lb :
        ((Bc.card : ℝ) * (m + 1 : ℝ) / (B.card : ℝ)) * (μ - R_0) ^ 2 ≤
          ∑ i : Fin (m + 1), (R i - μ) ^ 2 := by
      have hsp := hsum_split (fun i => (R i - μ) ^ 2)
      have hid :
          ((Bc.card : ℝ) ^ 2 / (B.card : ℝ)) * (μ - R_0) ^ 2 + (Bc.card : ℝ) * (R_0 - μ) ^ 2 =
            ((Bc.card : ℝ) * (m + 1 : ℝ) / (B.card : ℝ)) * (μ - R_0) ^ 2 := by
        rw [← hcard_real]
        field_simp [hb_pos.ne']
        ring
      linarith [hsp, hsum_Bc_sq, hsum_B_lb]
    have hsq_mean_lb :
        ((B.card : ℝ) ^ 2 * δ ^ 2) / ((m + 1 : ℝ) ^ 2) ≤ (μ - R_0) ^ 2 := by
      have hsq : ((B.card : ℝ) * δ) ^ 2 ≤ ((m + 1 : ℝ) * (μ - R_0)) ^ 2 := by
        have h1 : 0 ≤ (B.card : ℝ) * δ := mul_nonneg hb_pos.le hdelta.le
        nlinarith
      have hpow1 : ((B.card : ℝ) * δ) ^ 2 = (B.card : ℝ) ^ 2 * δ ^ 2 := by ring
      have hpow2 : ((m + 1 : ℝ) * (μ - R_0)) ^ 2 = (m + 1 : ℝ) ^ 2 * (μ - R_0) ^ 2 := by ring
      rw [div_le_iff₀ (sq_pos_of_pos hn_pos)]
      linarith
    have hvar_lb :
        (((m + 1 : ℝ) - (B.card : ℝ)) * (B.card : ℝ) / ((m + 1 : ℝ) ^ 2)) * δ ^ 2 ≤
          coneVariance R := by
      unfold coneVariance
      rw [hn_cast]
      have hcoeff_nonneg : 0 ≤ (Bc.card : ℝ) * (m + 1 : ℝ) / (B.card : ℝ) := by positivity
      have hmul_lb :
          ((Bc.card : ℝ) * (m + 1 : ℝ) / (B.card : ℝ)) *
              (((B.card : ℝ) ^ 2 * δ ^ 2) / ((m + 1 : ℝ) ^ 2)) ≤
            ∑ i : Fin (m + 1), (R i - μ) ^ 2 :=
        le_trans (mul_le_mul_of_nonneg_left hsq_mean_lb hcoeff_nonneg) htot_sq_lb
      have hdiv_lb :
          (((Bc.card : ℝ) * (m + 1 : ℝ) / (B.card : ℝ)) *
              (((B.card : ℝ) ^ 2 * δ ^ 2) / ((m + 1 : ℝ) ^ 2))) / (m + 1 : ℝ) ≤
            (∑ i : Fin (m + 1), (R i - μ) ^ 2) / (m + 1 : ℝ) :=
        div_le_div_of_nonneg_right hmul_lb hn_pos.le
      have hsimp :
          (((Bc.card : ℝ) * (m + 1 : ℝ) / (B.card : ℝ)) *
              (((B.card : ℝ) ^ 2 * δ ^ 2) / ((m + 1 : ℝ) ^ 2))) / (m + 1 : ℝ) =
            (((m + 1 : ℝ) - (B.card : ℝ)) * (B.card : ℝ) / ((m + 1 : ℝ) ^ 2)) * δ ^ 2 := by
        rw [hbc_eq]
        field_simp [hb_pos.ne', hn_pos.ne']
      dsimp [μ] at hdiv_lb
      rw [hsimp] at hdiv_lb
      exact hdiv_lb
    have hvar_pos : 0 < coneVariance R := by
      have hbc_pos : (0 : ℝ) < (Bc.card : ℝ) := by
        have hbc_nat : 0 < Bc.card := by omega
        exact Nat.cast_pos.mpr hbc_nat
      have hlb_pos :
          0 < (((m + 1 : ℝ) - (B.card : ℝ)) * (B.card : ℝ) / ((m + 1 : ℝ) ^ 2)) * δ ^ 2 := by
        rw [← hbc_eq]
        positivity
      exact lt_of_lt_of_le hlb_pos hvar_lb
    have hstd_pos : 0 < coneStd R := by
      unfold coneStd
      exact Real.sqrt_pos.mpr hvar_pos
    have hB_nonempty : B.Nonempty := Finset.card_pos.mp (Nat.lt_of_lt_of_le Nat.zero_lt_one hB1)
    obtain ⟨i_b, hi_b⟩ := hB_nonempty
    have hmax_ge : R_0 + δ ≤ finMax R :=
      le_trans (hIn i_b hi_b) (finMax_ge R i_b)
    have hbud_gt : (1 / 2 : ℝ) * δ / coneMean R < buddingIndex R R_0 := by
      unfold buddingIndex
      have h1 : 0 < coneStd R / coneMean R := div_pos hstd_pos hmean_pos
      have h2 : (1 / 2 : ℝ) * δ / coneMean R ≤ (1 / 2 : ℝ) * (finMax R - R_0) / coneMean R := by
        apply div_le_div_of_nonneg_right _ hmean_pos.le
        linarith
      linarith
    have hbud_pos : 0 < buddingIndex R R_0 := by
      have hlb_pos : 0 < (1 / 2 : ℝ) * δ / coneMean R := by positivity
      exact lt_trans hlb_pos hbud_gt
    exact ⟨hmed, hmean_pos, hvar_lb, hvar_pos, hstd_pos, hbud_gt, hbud_pos⟩
  refine ⟨hcyst, hbud_gen, ?_⟩
  set B26 : Finset (Fin 26) := Finset.univ.filter (fun i : Fin 26 => i.1 < 5)
  let R_cyst : Fin 26 → ℝ := fun _ => 1 / 2
  let R_bud : Fin 26 → ℝ := fun i => if i.1 < 5 then 3 / 4 else 1 / 2
  have hB26_card : B26.card = 5 := by
    dsimp [B26]
    decide
  have hOut26 : ∀ i : Fin 26, i ∉ B26 → R_bud i = 1 / 2 := by
    intro i hi
    have hnot : ¬ i.1 < 5 := by
      intro hlt
      exact hi (Finset.mem_filter.mpr ⟨Finset.mem_univ i, hlt⟩)
    simp [R_bud, hnot]
  have hIn26 : ∀ i : Fin 26, i ∈ B26 → (1 / 2 : ℝ) + 1 / 4 ≤ R_bud i := by
    intro i hi
    have hlt : i.1 < 5 := (Finset.mem_filter.mp hi).2
    simp [R_bud, hlt]
    norm_num
  have hcyst26 := hcyst 25 (1 / 2) (by norm_num)
  have hbud26 := hbud_gen 25 (1 / 2) (1 / 4) B26 R_bud (by norm_num) (by norm_num)
    (by omega) (by omega) hOut26 hIn26
  refine ⟨R_cyst, R_bud, hcyst26.2.2.2.2.2.1, hcyst26.2.2.2.2.1,
    hbud26.1, hbud26.2.2.2.2.2.1, hbud26.2.2.2.2.2.2⟩

end BuddingAsymmetry

section WntNicheEnrichment

/-- Wnt-regulated stem-to-TA differentiation rate `γ₀₁(w) = cap * σ(a - b * w)`. -/
noncomputable def gamma01OfWnt (cap a b w : ℝ) : ℝ :=
  cap * sigmoid (a - b * w)

/-- Wnt-regulated TA-to-differentiated rate `γ₁₂(w) = cap * σ(a - b * w)`. -/
noncomputable def gamma12OfWnt (cap a b w : ℝ) : ℝ :=
  cap * sigmoid (a - b * w)

/-- Single-step Lgr5+ stem maintenance factor `exp(-γ₀₁ * dt)` (`organoid_tan_model.py:3586`). -/
noncomputable def stemKeepProb (gamma_01 dt : ℝ) : ℝ :=
  Real.exp (-(gamma_01 * dt))

/-- Single-step lineage transition probability `1 - exp(-γ * dt)` (`organoid_tan_model.py:3586-3587`). -/
noncomputable def lineageDiffProb (gamma dt : ℝ) : ℝ :=
  1 - Real.exp (-(gamma * dt))

/-- Discrete 3-fate Markov lineage transition step over `(Lgr5, TA, Diff)`. -/
def lineageStep (p01 p12 L T D : ℝ) : ℝ × ℝ × ℝ :=
  ((1 - p01) * L, (1 - p12) * T + p01 * L, D + p12 * T)

lemma gamma_of_wnt_bounds {cap a b w₁ w₂ : ℝ}
    (hcap : 0 < cap) (hb : 0 < b) (hw : w₁ < w₂) :
    0 < gamma01OfWnt cap a b w₂ ∧
    gamma01OfWnt cap a b w₂ < gamma01OfWnt cap a b w₁ ∧
    gamma01OfWnt cap a b w₁ < cap := by
  unfold gamma01OfWnt
  have harg : a - b * w₂ < a - b * w₁ := by nlinarith
  have hs_lt : sigmoid (a - b * w₂) < sigmoid (a - b * w₁) := sigmoid_strictMono harg
  refine ⟨mul_pos hcap (sigmoid_pos _), mul_lt_mul_of_pos_left hs_lt hcap, ?_⟩
  calc
    cap * sigmoid (a - b * w₁) < cap * 1 := mul_lt_mul_of_pos_left (sigmoid_lt_one _) hcap
    _ = cap := mul_one cap

/--
**Main Theorem 3 (`wnt_niche_tip_enrichment_monotone`)**:
1. Local Wnt `w` strictly suppresses `gamma01OfWnt` and `gamma12OfWnt` (`0 < γ(w₂) < γ(w₁) < cap`
   for `w₁ < w₂`, `b > 0`, `cap > 0`).
2. High-Wnt crypt tips (`w_body < w_tip`) strictly maintain higher Lgr5+ stem fraction than the
   low-Wnt organoid body (`body_stem_frac < tip_stem_frac`, `0 < tip_stem_frac - body_stem_frac`),
   with both fractions in `(0, 1]`.
3. Wnt withdrawal (`w_niche > 0 → 0`) strictly elevates `γ₀₁`, `γ₁₂` and `p₀₁`, `p₁₂`, strictly
   reduces Lgr5+ stem maintenance, and strictly increases terminal differentiation (`D₁` when
   `T₀ > 0`, and 2-step cascade `D₂` whenever `L₀ > 0` and `T₀ ≥ 0`).
-/
theorem wnt_niche_tip_enrichment_monotone :
    (∀ (cap a b w₁ w₂ : ℝ), 0 < cap → 0 < b → w₁ < w₂ →
      0 < gamma01OfWnt cap a b w₂ ∧
      gamma01OfWnt cap a b w₂ < gamma01OfWnt cap a b w₁ ∧
      gamma01OfWnt cap a b w₁ < cap ∧
      0 < gamma12OfWnt cap a b w₂ ∧
      gamma12OfWnt cap a b w₂ < gamma12OfWnt cap a b w₁ ∧
      gamma12OfWnt cap a b w₁ < cap) ∧
    (∀ (cap a b w_body w_tip dt L₀ : ℝ),
      0 < cap → 0 < b → w_body < w_tip → 0 < dt → 0 < L₀ → L₀ ≤ 1 →
      let tip_stem_frac := stemKeepProb (gamma01OfWnt cap a b w_tip) dt * L₀
      let body_stem_frac := stemKeepProb (gamma01OfWnt cap a b w_body) dt * L₀
      0 < body_stem_frac ∧ body_stem_frac < tip_stem_frac ∧ tip_stem_frac ≤ 1 ∧
      0 < tip_stem_frac - body_stem_frac) ∧
    (∀ (cap01 a01 b01 cap12 a12 b12 w_niche dt L₀ T₀ D₀ : ℝ),
      0 < cap01 → 0 < b01 → 0 < cap12 → 0 < b12 → 0 < w_niche → 0 < dt →
      0 < L₀ → 0 ≤ T₀ →
      let g01_niche := gamma01OfWnt cap01 a01 b01 w_niche
      let g01_zero := gamma01OfWnt cap01 a01 b01 0
      let g12_niche := gamma12OfWnt cap12 a12 b12 w_niche
      let g12_zero := gamma12OfWnt cap12 a12 b12 0
      let p01_niche := lineageDiffProb g01_niche dt
      let p01_zero := lineageDiffProb g01_zero dt
      let p12_niche := lineageDiffProb g12_niche dt
      let p12_zero := lineageDiffProb g12_zero dt
      let st1_niche := lineageStep p01_niche p12_niche L₀ T₀ D₀
      let st1_zero := lineageStep p01_zero p12_zero L₀ T₀ D₀
      let st2_niche := lineageStep p01_niche p12_niche st1_niche.1 st1_niche.2.1 st1_niche.2.2
      let st2_zero := lineageStep p01_zero p12_zero st1_zero.1 st1_zero.2.1 st1_zero.2.2
      g01_niche < g01_zero ∧ g12_niche < g12_zero ∧
      0 < p01_niche ∧ p01_niche < p01_zero ∧ p01_zero < 1 ∧
      0 < p12_niche ∧ p12_niche < p12_zero ∧ p12_zero < 1 ∧
      stemKeepProb g01_zero dt * L₀ < stemKeepProb g01_niche dt * L₀ ∧
      (0 < T₀ → st1_niche.2.2 < st1_zero.2.2) ∧
      st2_niche.2.2 < st2_zero.2.2) := by
  refine ⟨?_, ?_, ?_⟩
  · intro cap a b w₁ w₂ hcap hb hw
    have hg := gamma_of_wnt_bounds (a := a) hcap hb hw
    exact ⟨hg.1, hg.2.1, hg.2.2, hg.1, hg.2.1, hg.2.2⟩
  · intro cap a b w_body w_tip dt L₀ hcap hb hw hdt hL0 hL1
    dsimp only
    have hg := gamma_of_wnt_bounds (a := a) hcap hb hw
    have harg_lt : -(gamma01OfWnt cap a b w_body * dt) < -(gamma01OfWnt cap a b w_tip * dt) := by
      nlinarith [hg.2.1]
    have htip_neg : -(gamma01OfWnt cap a b w_tip * dt) < 0 := by
      have h1 : 0 < gamma01OfWnt cap a b w_tip * dt := mul_pos hg.1 hdt
      linarith
    have hkeep_lt :
        stemKeepProb (gamma01OfWnt cap a b w_body) dt <
          stemKeepProb (gamma01OfWnt cap a b w_tip) dt := by
      unfold stemKeepProb
      exact Real.exp_strictMono harg_lt
    have hkeep_body_pos : 0 < stemKeepProb (gamma01OfWnt cap a b w_body) dt := by
      unfold stemKeepProb
      exact Real.exp_pos _
    have hkeep_tip_lt1 : stemKeepProb (gamma01OfWnt cap a b w_tip) dt < 1 := by
      unfold stemKeepProb
      exact Real.exp_lt_one_iff.mpr htip_neg
    have hbody_pos : 0 < stemKeepProb (gamma01OfWnt cap a b w_body) dt * L₀ :=
      mul_pos hkeep_body_pos hL0
    have hfrac_lt :
        stemKeepProb (gamma01OfWnt cap a b w_body) dt * L₀ <
          stemKeepProb (gamma01OfWnt cap a b w_tip) dt * L₀ :=
      mul_lt_mul_of_pos_right hkeep_lt hL0
    have htip_le1 : stemKeepProb (gamma01OfWnt cap a b w_tip) dt * L₀ ≤ 1 := by
      nlinarith [hkeep_tip_lt1.le, hL0, hL1]
    exact ⟨hbody_pos, hfrac_lt, htip_le1, sub_pos.mpr hfrac_lt⟩
  · intro cap01 a01 b01 cap12 a12 b12 w_niche dt L₀ T₀ D₀
      hc01 hb01 hc12 hb12 hw hdt hL0 hT0
    dsimp only
    have hg01 := gamma_of_wnt_bounds (a := a01) hc01 hb01 hw
    have hg12 := gamma_of_wnt_bounds (a := a12) hc12 hb12 hw
    have hg01_pos : 0 < gamma01OfWnt cap01 a01 b01 w_niche := hg01.1
    have hg12_pos : 0 < gamma12OfWnt cap12 a12 b12 w_niche := hg12.1
    have hg01_lt : gamma01OfWnt cap01 a01 b01 w_niche < gamma01OfWnt cap01 a01 b01 0 := hg01.2.1
    have hg12_lt : gamma12OfWnt cap12 a12 b12 w_niche < gamma12OfWnt cap12 a12 b12 0 := hg12.2.1
    have hexp01_lt :
        Real.exp (-(gamma01OfWnt cap01 a01 b01 0 * dt)) <
          Real.exp (-(gamma01OfWnt cap01 a01 b01 w_niche * dt)) :=
      Real.exp_strictMono (by nlinarith)
    have hexp12_lt :
        Real.exp (-(gamma12OfWnt cap12 a12 b12 0 * dt)) <
          Real.exp (-(gamma12OfWnt cap12 a12 b12 w_niche * dt)) :=
      Real.exp_strictMono (by nlinarith)
    have hexp01_zero_pos : 0 < Real.exp (-(gamma01OfWnt cap01 a01 b01 0 * dt)) := Real.exp_pos _
    have hexp12_zero_pos : 0 < Real.exp (-(gamma12OfWnt cap12 a12 b12 0 * dt)) := Real.exp_pos _
    have hexp01_niche_lt1 : Real.exp (-(gamma01OfWnt cap01 a01 b01 w_niche * dt)) < 1 :=
      Real.exp_lt_one_iff.mpr (by nlinarith [hg01_pos])
    have hexp12_niche_lt1 : Real.exp (-(gamma12OfWnt cap12 a12 b12 w_niche * dt)) < 1 :=
      Real.exp_lt_one_iff.mpr (by nlinarith [hg12_pos])
    have hp01_niche_pos : 0 < lineageDiffProb (gamma01OfWnt cap01 a01 b01 w_niche) dt := by
      unfold lineageDiffProb; linarith
    have hp01_lt :
        lineageDiffProb (gamma01OfWnt cap01 a01 b01 w_niche) dt <
          lineageDiffProb (gamma01OfWnt cap01 a01 b01 0) dt := by
      unfold lineageDiffProb; linarith
    have hp01_zero_lt1 : lineageDiffProb (gamma01OfWnt cap01 a01 b01 0) dt < 1 := by
      unfold lineageDiffProb; linarith
    have hp12_niche_pos : 0 < lineageDiffProb (gamma12OfWnt cap12 a12 b12 w_niche) dt := by
      unfold lineageDiffProb; linarith
    have hp12_lt :
        lineageDiffProb (gamma12OfWnt cap12 a12 b12 w_niche) dt <
          lineageDiffProb (gamma12OfWnt cap12 a12 b12 0) dt := by
      unfold lineageDiffProb; linarith
    have hp12_zero_lt1 : lineageDiffProb (gamma12OfWnt cap12 a12 b12 0) dt < 1 := by
      unfold lineageDiffProb; linarith
    have hstem_drop :
        stemKeepProb (gamma01OfWnt cap01 a01 b01 0) dt * L₀ <
          stemKeepProb (gamma01OfWnt cap01 a01 b01 w_niche) dt * L₀ := by
      unfold stemKeepProb
      exact mul_lt_mul_of_pos_right hexp01_lt hL0
    have hstep1_D :
        0 < T₀ →
        (lineageStep (lineageDiffProb (gamma01OfWnt cap01 a01 b01 w_niche) dt)
            (lineageDiffProb (gamma12OfWnt cap12 a12 b12 w_niche) dt) L₀ T₀ D₀).2.2 <
          (lineageStep (lineageDiffProb (gamma01OfWnt cap01 a01 b01 0) dt)
            (lineageDiffProb (gamma12OfWnt cap12 a12 b12 0) dt) L₀ T₀ D₀).2.2 := by
      intro hT0_pos
      unfold lineageStep
      dsimp only
      have hmul : lineageDiffProb (gamma12OfWnt cap12 a12 b12 w_niche) dt * T₀ <
          lineageDiffProb (gamma12OfWnt cap12 a12 b12 0) dt * T₀ :=
        mul_lt_mul_of_pos_right hp12_lt hT0_pos
      linarith
    have hstep2_D :
        (lineageStep (lineageDiffProb (gamma01OfWnt cap01 a01 b01 w_niche) dt)
            (lineageDiffProb (gamma12OfWnt cap12 a12 b12 w_niche) dt)
            (lineageStep (lineageDiffProb (gamma01OfWnt cap01 a01 b01 w_niche) dt)
              (lineageDiffProb (gamma12OfWnt cap12 a12 b12 w_niche) dt) L₀ T₀ D₀).1
            (lineageStep (lineageDiffProb (gamma01OfWnt cap01 a01 b01 w_niche) dt)
              (lineageDiffProb (gamma12OfWnt cap12 a12 b12 w_niche) dt) L₀ T₀ D₀).2.1
            (lineageStep (lineageDiffProb (gamma01OfWnt cap01 a01 b01 w_niche) dt)
              (lineageDiffProb (gamma12OfWnt cap12 a12 b12 w_niche) dt) L₀ T₀ D₀).2.2).2.2 <
          (lineageStep (lineageDiffProb (gamma01OfWnt cap01 a01 b01 0) dt)
            (lineageDiffProb (gamma12OfWnt cap12 a12 b12 0) dt)
            (lineageStep (lineageDiffProb (gamma01OfWnt cap01 a01 b01 0) dt)
              (lineageDiffProb (gamma12OfWnt cap12 a12 b12 0) dt) L₀ T₀ D₀).1
            (lineageStep (lineageDiffProb (gamma01OfWnt cap01 a01 b01 0) dt)
              (lineageDiffProb (gamma12OfWnt cap12 a12 b12 0) dt) L₀ T₀ D₀).2.1
            (lineageStep (lineageDiffProb (gamma01OfWnt cap01 a01 b01 0) dt)
              (lineageDiffProb (gamma12OfWnt cap12 a12 b12 0) dt) L₀ T₀ D₀).2.2).2.2 := by
      set p01n := lineageDiffProb (gamma01OfWnt cap01 a01 b01 w_niche) dt
      set p01z := lineageDiffProb (gamma01OfWnt cap01 a01 b01 0) dt
      set p12n := lineageDiffProb (gamma12OfWnt cap12 a12 b12 w_niche) dt
      set p12z := lineageDiffProb (gamma12OfWnt cap12 a12 b12 0) dt
      have hid_n :
          (lineageStep p01n p12n (lineageStep p01n p12n L₀ T₀ D₀).1
            (lineageStep p01n p12n L₀ T₀ D₀).2.1 (lineageStep p01n p12n L₀ T₀ D₀).2.2).2.2 =
          D₀ + p12n * (2 - p12n) * T₀ + p12n * p01n * L₀ := by
        unfold lineageStep
        dsimp only
        ring
      have hid_z :
          (lineageStep p01z p12z (lineageStep p01z p12z L₀ T₀ D₀).1
            (lineageStep p01z p12z L₀ T₀ D₀).2.1 (lineageStep p01z p12z L₀ T₀ D₀).2.2).2.2 =
          D₀ + p12z * (2 - p12z) * T₀ + p12z * p01z * L₀ := by
        unfold lineageStep
        dsimp only
        ring
      rw [hid_n, hid_z]
      have hquad : p12n * (2 - p12n) ≤ p12z * (2 - p12z) := by
        have hdiff : p12z * (2 - p12z) - p12n * (2 - p12n) = (p12z - p12n) * (2 - p12z - p12n) := by
          ring
        have hpos : 0 ≤ (p12z - p12n) * (2 - p12z - p12n) :=
          mul_nonneg (by linarith) (by linarith)
        linarith
      have hT_term : p12n * (2 - p12n) * T₀ ≤ p12z * (2 - p12z) * T₀ :=
        mul_le_mul_of_nonneg_right hquad hT0
      have hL_term : p12n * p01n * L₀ < p12z * p01z * L₀ := by
        have h1 : p12n * p01n < p12z * p01z := by nlinarith
        exact mul_lt_mul_of_pos_right h1 hL0
      linarith
    exact ⟨hg01_lt, hg12_lt, hp01_niche_pos, hp01_lt, hp01_zero_lt1,
      hp12_niche_pos, hp12_lt, hp12_zero_lt1, hstem_drop, hstep1_D, hstep2_D⟩

end WntNicheEnrichment

section HypoxicCoreCavitation

/-- Single Patankar biomass step `w * (1 + dt * r_prol) / (1 + dt * r_apop)` (`_biomass_debris_3d`). -/
noncomputable def patankarBiomassStep (w r_prol r_apop dt : ℝ) : ℝ :=
  w * (1 + dt * r_prol) / (1 + dt * r_apop)

/-- Multi-step Patankar biomass trajectory over `t : ℕ`. -/
noncomputable def patankarBiomassTraj (r_prol r_apop dt w₀ : ℝ) : ℕ → ℝ
  | 0 => w₀
  | t + 1 => patankarBiomassStep (patankarBiomassTraj r_prol r_apop dt w₀ t) r_prol r_apop dt

/-- Central lumen cavitation ratio `1 - min(1, ρ_core / ρ_shell)` (`compute_organoid_metrics:2965`). -/
noncomputable def lumenCavitationRatio (rho_core rho_shell : ℝ) : ℝ :=
  1 - min 1 (rho_core / rho_shell)

/-- Net single-step Patankar biomass multiplier `(1 + dt * r_prol) / (1 + dt * r_apop)`. -/
noncomputable def coreGrowthFactor (r_prol r_apop dt : ℝ) : ℝ :=
  (1 + dt * r_prol) / (1 + dt * r_apop)

/-- Wnt-decoupled hypoxic apoptosis rate (`organoid_tan_model.py:3448-3454`). -/
noncomputable def hypoxicApopRate (r_apop_base c c_cavitation boost : ℝ) : ℝ :=
  r_apop_base + boost * max 0 ((c_cavitation - c) / c_cavitation)

lemma coreGrowthFactor_pos_lt_one {r_prol r_apop dt : ℝ}
    (hdt : 0 < dt) (hrp : 0 ≤ r_prol) (hgt : r_prol < r_apop) :
    0 < coreGrowthFactor r_prol r_apop dt ∧ coreGrowthFactor r_prol r_apop dt < 1 := by
  unfold coreGrowthFactor
  have hnum_pos : 0 < 1 + dt * r_prol := by nlinarith
  have hden_pos : 0 < 1 + dt * r_apop := by nlinarith
  refine ⟨div_pos hnum_pos hden_pos, (div_lt_one hden_pos).mpr ?_⟩
  nlinarith

lemma coreGrowthFactor_lt_shell {r_prol_c r_apop_c r_prol_s r_apop_s dt : ℝ}
    (hdt : 0 < dt) (hrpc : 0 ≤ r_prol_c) (hcore : r_prol_c < r_apop_c)
    (hras : 0 ≤ r_apop_s) (hshell : r_apop_s ≤ r_prol_s) :
    0 < coreGrowthFactor r_prol_c r_apop_c dt ∧
    coreGrowthFactor r_prol_c r_apop_c dt < 1 ∧
    1 ≤ coreGrowthFactor r_prol_s r_apop_s dt ∧
    coreGrowthFactor r_prol_c r_apop_c dt < coreGrowthFactor r_prol_s r_apop_s dt := by
  have hc := coreGrowthFactor_pos_lt_one hdt hrpc hcore
  have hs_ge1 : 1 ≤ coreGrowthFactor r_prol_s r_apop_s dt := by
    unfold coreGrowthFactor
    have hden_pos : 0 < 1 + dt * r_apop_s := by nlinarith
    exact (one_le_div hden_pos).mpr (by nlinarith)
  exact ⟨hc.1, hc.2, hs_ge1, lt_of_lt_of_le hc.2 hs_ge1⟩

lemma cavitation_step_strict {rho_c rho_s g_c g_s : ℝ}
    (hrc : 0 < rho_c) (hrs : 0 < rho_s) (hle : rho_c ≤ rho_s)
    (hgc : 0 < g_c) (hg_lt : g_c < g_s) :
    let rho_c' := rho_c * g_c
    let rho_s' := rho_s * g_s
    0 < rho_c' ∧ rho_c' < rho_s' ∧
    rho_c' / rho_s' < rho_c / rho_s ∧
    lumenCavitationRatio rho_c rho_s < lumenCavitationRatio rho_c' rho_s' ∧
    0 < lumenCavitationRatio rho_c' rho_s' ∧
    lumenCavitationRatio rho_c' rho_s' ≤ 1 := by
  dsimp only
  have hgs : 0 < g_s := lt_trans hgc hg_lt
  have hrc' : 0 < rho_c * g_c := mul_pos hrc hgc
  have hrs' : 0 < rho_s * g_s := mul_pos hrs hgs
  have hlt' : rho_c * g_c < rho_s * g_s := by nlinarith
  have hratio_lt : (rho_c * g_c) / (rho_s * g_s) < rho_c / rho_s := by
    rw [div_lt_div_iff₀ hrs' hrs]
    have hprod : 0 < rho_c * rho_s := mul_pos hrc hrs
    have hmul : (rho_c * rho_s) * g_c < (rho_c * rho_s) * g_s :=
      mul_lt_mul_of_pos_left hg_lt hprod
    have h1 : (rho_c * g_c) * rho_s = (rho_c * rho_s) * g_c := by ring
    have h2 : rho_c * (rho_s * g_s) = (rho_c * rho_s) * g_s := by ring
    linarith
  have hratio_le1 : rho_c / rho_s ≤ 1 := (div_le_one hrs).mpr hle
  have hratio'_lt1 : (rho_c * g_c) / (rho_s * g_s) < 1 := (div_lt_one hrs').mpr hlt'
  have hmin_old : min 1 (rho_c / rho_s) = rho_c / rho_s := min_eq_right hratio_le1
  have hmin_new : min 1 ((rho_c * g_c) / (rho_s * g_s)) = (rho_c * g_c) / (rho_s * g_s) :=
    min_eq_right hratio'_lt1.le
  have hcav_lt :
      lumenCavitationRatio rho_c rho_s < lumenCavitationRatio (rho_c * g_c) (rho_s * g_s) := by
    unfold lumenCavitationRatio
    rw [hmin_old, hmin_new]
    linarith
  have hcav_pos : 0 < lumenCavitationRatio (rho_c * g_c) (rho_s * g_s) := by
    unfold lumenCavitationRatio
    rw [hmin_new]
    linarith
  have hcav_le1 : lumenCavitationRatio (rho_c * g_c) (rho_s * g_s) ≤ 1 := by
    unfold lumenCavitationRatio
    rw [hmin_new]
    have hdiv_nonneg : 0 ≤ (rho_c * g_c) / (rho_s * g_s) := div_nonneg hrc'.le hrs'.le
    linarith
  exact ⟨hrc', hlt', hratio_lt, hcav_lt, hcav_pos, hcav_le1⟩

/--
**Main Theorem 4 (`hypoxic_core_cavitation_decoupled_from_wnt`)**:
1. Hypoxic apoptosis boost depends strictly on oxygen deficit (`c < c_cavitation`) and is
   completely invariant to local Wnt `w` (including maximal uniform Wnt `w = 1`).
2. Whenever `0 ≤ r_prol_core < r_apop_core`, core viable biomass strictly contracts
   (`0 < rho_core_next < rho_core`) even at `w = 1`.
3. Under hypoxic core apoptosis exceeding proliferation (`r_prol_core < r_apop_core`) and
   normoxic shell survival (`r_apop_shell ≤ r_prol_shell`), single-step and all-time (`t : ℕ`)
   central lumen cavitation ratio `1 - min(1, ρ_core / ρ_shell)` strictly increases and remains
   in `(0, 1]`.
-/
theorem hypoxic_core_cavitation_decoupled_from_wnt :
    (∀ (r_apop_base c c_cavitation boost w₁ w₂ : ℝ),
      0 < c_cavitation → 0 < boost → c < c_cavitation →
      (fun _ : ℝ => hypoxicApopRate r_apop_base c c_cavitation boost) w₁ =
        (fun _ : ℝ => hypoxicApopRate r_apop_base c c_cavitation boost) w₂ ∧
      r_apop_base < hypoxicApopRate r_apop_base c c_cavitation boost) ∧
    (∀ (rho_core r_prol_core r_apop_core dt : ℝ),
      0 < rho_core → 0 < dt → 0 ≤ r_prol_core → r_prol_core < r_apop_core →
      0 < coreGrowthFactor r_prol_core r_apop_core dt ∧
      coreGrowthFactor r_prol_core r_apop_core dt < 1 ∧
      0 < patankarBiomassStep rho_core r_prol_core r_apop_core dt ∧
      patankarBiomassStep rho_core r_prol_core r_apop_core dt < rho_core) ∧
    (∀ (rho_core rho_shell r_prol_core r_apop_core r_prol_shell r_apop_shell dt : ℝ),
      0 < rho_core → 0 < rho_shell → rho_core ≤ rho_shell →
      0 < dt → 0 ≤ r_prol_core → r_prol_core < r_apop_core →
      0 ≤ r_apop_shell → r_apop_shell ≤ r_prol_shell →
      let rho_core_next := patankarBiomassStep rho_core r_prol_core r_apop_core dt
      let rho_shell_next := patankarBiomassStep rho_shell r_prol_shell r_apop_shell dt
      0 < rho_core_next ∧ rho_core_next < rho_shell_next ∧
      rho_core_next / rho_shell_next < rho_core / rho_shell ∧
      lumenCavitationRatio rho_core rho_shell <
        lumenCavitationRatio rho_core_next rho_shell_next ∧
      0 < lumenCavitationRatio rho_core_next rho_shell_next ∧
      lumenCavitationRatio rho_core_next rho_shell_next ≤ 1) ∧
    (∀ (rho_core_0 rho_shell_0 r_prol_core r_apop_core r_prol_shell r_apop_shell dt : ℝ),
      0 < rho_core_0 → 0 < rho_shell_0 → rho_core_0 ≤ rho_shell_0 →
      0 < dt → 0 ≤ r_prol_core → r_prol_core < r_apop_core →
      0 ≤ r_apop_shell → r_apop_shell ≤ r_prol_shell →
      let core := patankarBiomassTraj r_prol_core r_apop_core dt rho_core_0
      let shell := patankarBiomassTraj r_prol_shell r_apop_shell dt rho_shell_0
      ∀ t : ℕ,
        0 < core t ∧ 0 < shell t ∧ core t ≤ shell t ∧
        lumenCavitationRatio (core t) (shell t) <
          lumenCavitationRatio (core (t + 1)) (shell (t + 1)) ∧
        0 < lumenCavitationRatio (core (t + 1)) (shell (t + 1)) ∧
        lumenCavitationRatio (core (t + 1)) (shell (t + 1)) ≤ 1) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro r_apop_base c c_cavitation boost _w₁ _w₂ hcav hboost hhyp
    refine ⟨rfl, ?_⟩
    unfold hypoxicApopRate
    have hdef_pos : 0 < (c_cavitation - c) / c_cavitation :=
      div_pos (sub_pos.mpr hhyp) hcav
    have hmax_pos : 0 < max 0 ((c_cavitation - c) / c_cavitation) :=
      lt_of_lt_of_le hdef_pos (le_max_right _ _)
    have hterm_pos : 0 < boost * max 0 ((c_cavitation - c) / c_cavitation) :=
      mul_pos hboost hmax_pos
    linarith
  · intro rho_core r_prol_core r_apop_core dt hrc hdt hrp hlt
    have hg := coreGrowthFactor_pos_lt_one hdt hrp hlt
    have hstep_eq :
        patankarBiomassStep rho_core r_prol_core r_apop_core dt =
          rho_core * coreGrowthFactor r_prol_core r_apop_core dt := by
      unfold patankarBiomassStep coreGrowthFactor
      ring
    refine ⟨hg.1, hg.2, ?_, ?_⟩
    · rw [hstep_eq]
      exact mul_pos hrc hg.1
    · rw [hstep_eq]
      calc
        rho_core * coreGrowthFactor r_prol_core r_apop_core dt < rho_core * 1 :=
          mul_lt_mul_of_pos_left hg.2 hrc
        _ = rho_core := mul_one rho_core
  · intro rho_core rho_shell r_prol_core r_apop_core r_prol_shell r_apop_shell dt
      hrc hrs hle hdt hrpc hcore hras hshell
    dsimp only
    have hg := coreGrowthFactor_lt_shell hdt hrpc hcore hras hshell
    have hstep_c :
        patankarBiomassStep rho_core r_prol_core r_apop_core dt =
          rho_core * coreGrowthFactor r_prol_core r_apop_core dt := by
      unfold patankarBiomassStep coreGrowthFactor
      ring
    have hstep_s :
        patankarBiomassStep rho_shell r_prol_shell r_apop_shell dt =
          rho_shell * coreGrowthFactor r_prol_shell r_apop_shell dt := by
      unfold patankarBiomassStep coreGrowthFactor
      ring
    rw [hstep_c, hstep_s]
    exact cavitation_step_strict hrc hrs hle hg.1 hg.2.2.2
  · intro rho_core_0 rho_shell_0 r_prol_core r_apop_core r_prol_shell r_apop_shell dt
      hrc0 hrs0 hle0 hdt hrpc hcore hras hshell
    dsimp only
    have hg := coreGrowthFactor_lt_shell hdt hrpc hcore hras hshell
    have hstep_inv :
        ∀ t : ℕ,
          0 < patankarBiomassTraj r_prol_core r_apop_core dt rho_core_0 t ∧
          0 < patankarBiomassTraj r_prol_shell r_apop_shell dt rho_shell_0 t ∧
          patankarBiomassTraj r_prol_core r_apop_core dt rho_core_0 t ≤
            patankarBiomassTraj r_prol_shell r_apop_shell dt rho_shell_0 t := by
      intro t
      induction t with
      | zero => exact ⟨hrc0, hrs0, hle0⟩
      | succ t ih =>
          have hc_eq :
              patankarBiomassTraj r_prol_core r_apop_core dt rho_core_0 (t + 1) =
                patankarBiomassTraj r_prol_core r_apop_core dt rho_core_0 t *
                  coreGrowthFactor r_prol_core r_apop_core dt := by
            change patankarBiomassStep
                (patankarBiomassTraj r_prol_core r_apop_core dt rho_core_0 t)
                r_prol_core r_apop_core dt = _
            unfold patankarBiomassStep coreGrowthFactor
            ring
          have hs_eq :
              patankarBiomassTraj r_prol_shell r_apop_shell dt rho_shell_0 (t + 1) =
                patankarBiomassTraj r_prol_shell r_apop_shell dt rho_shell_0 t *
                  coreGrowthFactor r_prol_shell r_apop_shell dt := by
            change patankarBiomassStep
                (patankarBiomassTraj r_prol_shell r_apop_shell dt rho_shell_0 t)
                r_prol_shell r_apop_shell dt = _
            unfold patankarBiomassStep coreGrowthFactor
            ring
          have hstep := cavitation_step_strict ih.1 ih.2.1 ih.2.2 hg.1 hg.2.2.2
          rw [hc_eq, hs_eq]
          exact ⟨hstep.1, mul_pos ih.2.1 (lt_trans hg.1 hg.2.2.2), hstep.2.1.le⟩
    intro t
    have ht := hstep_inv t
    have hc_eq :
        patankarBiomassTraj r_prol_core r_apop_core dt rho_core_0 (t + 1) =
          patankarBiomassTraj r_prol_core r_apop_core dt rho_core_0 t *
            coreGrowthFactor r_prol_core r_apop_core dt := by
      change patankarBiomassStep
          (patankarBiomassTraj r_prol_core r_apop_core dt rho_core_0 t)
          r_prol_core r_apop_core dt = _
      unfold patankarBiomassStep coreGrowthFactor
      ring
    have hs_eq :
        patankarBiomassTraj r_prol_shell r_apop_shell dt rho_shell_0 (t + 1) =
          patankarBiomassTraj r_prol_shell r_apop_shell dt rho_shell_0 t *
            coreGrowthFactor r_prol_shell r_apop_shell dt := by
      change patankarBiomassStep
          (patankarBiomassTraj r_prol_shell r_apop_shell dt rho_shell_0 t)
          r_prol_shell r_apop_shell dt = _
      unfold patankarBiomassStep coreGrowthFactor
      ring
    have hstep := cavitation_step_strict ht.1 ht.2.1 ht.2.2 hg.1 hg.2.2.2
    refine ⟨ht.1, ht.2.1, ht.2.2, ?_, ?_, ?_⟩
    · rw [hc_eq, hs_eq]
      exact hstep.2.2.2.1
    · rw [hc_eq, hs_eq]
      exact hstep.2.2.2.2.1
    · rw [hc_eq, hs_eq]
      exact hstep.2.2.2.2.2

end HypoxicCoreCavitation

section ExpEulerInvariantBall

/-- Exact dissipative exponential-Euler latent step (`OrganoidTANCell.forward_step:811-818`). -/
noncomputable def expEulerLatentStep (alpha dt z g : ℝ) : ℝ :=
  Real.exp (-alpha * dt) * z + ((1 - Real.exp (-alpha * dt)) / alpha) * g

/-- Discrete exponential-Euler latent trajectory over `t : ℕ`. -/
noncomputable def expEulerLatentTraj (alpha dt z₀ : ℝ) (g : ℕ → ℝ) : ℕ → ℝ
  | 0 => z₀
  | t + 1 => expEulerLatentStep alpha dt (expEulerLatentTraj alpha dt z₀ g t) (g t)

/-- Lyapunov excess outside invariant ball `B` (`max(|z| - B, 0)`). -/
noncomputable def lyapunovExcessBall (B z : ℝ) : ℝ :=
  max (|z| - B) 0

private lemma lyapunovExcessBall_nonneg (B z : ℝ) : 0 ≤ lyapunovExcessBall B z :=
  le_max_right _ _

private lemma abs_le_add_lyapunovExcessBall (B z : ℝ) : |z| ≤ B + lyapunovExcessBall B z := by
  unfold lyapunovExcessBall
  have h : |z| - B ≤ max (|z| - B) 0 := le_max_left _ _
  linarith

private lemma add_lyapunovExcessBall_eq_max (B z : ℝ) : B + lyapunovExcessBall B z = max |z| B := by
  unfold lyapunovExcessBall
  rcases le_total |z| B with h | h
  · have h1 : |z| - B ≤ 0 := by linarith
    rw [max_eq_right h1, max_eq_right h]
    ring
  · have h1 : 0 ≤ |z| - B := by linarith
    rw [max_eq_left h1, max_eq_left h]
    ring

private lemma lyapunovExcessBall_eq_zero_of_le {B z : ℝ} (h : |z| ≤ B) :
    lyapunovExcessBall B z = 0 := by
  unfold lyapunovExcessBall
  exact max_eq_right (by linarith)

lemma expEulerLatent_traj_bounds
    (alpha G_max dt z₀ : ℝ) (g : ℕ → ℝ)
    (halpha : 0 < alpha) (hG : 0 ≤ G_max) (hdt : 0 < dt)
    (hg : ∀ t : ℕ, |g t| ≤ G_max) :
    let r := Real.exp (-alpha * dt)
    let B_z := G_max / alpha
    let z := expEulerLatentTraj alpha dt z₀ g
    (0 < r ∧ r < 1 ∧ 0 < 1 - r) ∧
    (∀ z_in g_val : ℝ, |z_in| ≤ B_z → |g_val| ≤ G_max →
      |expEulerLatentStep alpha dt z_in g_val| ≤ B_z) ∧
    (∀ t : ℕ, lyapunovExcessBall B_z (z (t + 1)) ≤ r * lyapunovExcessBall B_z (z t)) ∧
    (∀ t : ℕ, lyapunovExcessBall B_z (z t) ≤ r ^ t * lyapunovExcessBall B_z z₀) ∧
    (∀ t : ℕ, |z t| ≤ max |z₀| B_z) ∧
    (|z₀| ≤ B_z → ∀ t : ℕ, |z t| ≤ B_z) := by
  dsimp only
  set r : ℝ := Real.exp (-alpha * dt)
  set B_z : ℝ := G_max / alpha
  set z : ℕ → ℝ := expEulerLatentTraj alpha dt z₀ g
  have hr_pos : 0 < r := Real.exp_pos (-alpha * dt)
  have hr_lt1 : r < 1 := Real.exp_lt_one_iff.mpr (by nlinarith)
  have h1r_pos : 0 < 1 - r := by linarith
  have hcoeff_eq : (1 - r) / alpha * G_max = (1 - r) * B_z := by
    dsimp [B_z]
    field_simp [halpha.ne'] <;> ring
  have hstep_ball :
      ∀ z_in g_val : ℝ, |z_in| ≤ B_z → |g_val| ≤ G_max →
        |expEulerLatentStep alpha dt z_in g_val| ≤ B_z := by
    intro z_in g_val hzin hgval
    unfold expEulerLatentStep
    have htri :
        |r * z_in + ((1 - r) / alpha) * g_val| ≤
          |r * z_in| + |((1 - r) / alpha) * g_val| := abs_add_le _ _
    have h1 : |r * z_in| = r * |z_in| := by rw [abs_mul, abs_of_pos hr_pos]
    have hcoeff_nonneg : 0 ≤ (1 - r) / alpha := div_nonneg h1r_pos.le halpha.le
    have h2 : |((1 - r) / alpha) * g_val| ≤ (1 - r) * B_z := by
      rw [abs_mul, abs_of_nonneg hcoeff_nonneg]
      calc
        ((1 - r) / alpha) * |g_val| ≤ ((1 - r) / alpha) * G_max :=
          mul_le_mul_of_nonneg_left hgval hcoeff_nonneg
        _ = (1 - r) * B_z := hcoeff_eq
    have h3 : r * |z_in| ≤ r * B_z := mul_le_mul_of_nonneg_left hzin hr_pos.le
    linarith
  have h_step_contr :
      ∀ t : ℕ, lyapunovExcessBall B_z (z (t + 1)) ≤ r * lyapunovExcessBall B_z (z t) := by
    intro t
    have hz_def : z (t + 1) = r * z t + ((1 - r) / alpha) * g t := rfl
    have hcoeff_nonneg : 0 ≤ (1 - r) / alpha := div_nonneg h1r_pos.le halpha.le
    have htri : |z (t + 1)| ≤ r * |z t| + (1 - r) * B_z := by
      rw [hz_def]
      have h1 : |r * z t + ((1 - r) / alpha) * g t| ≤
          |r * z t| + |((1 - r) / alpha) * g t| := abs_add_le _ _
      have h2 : |r * z t| = r * |z t| := by rw [abs_mul, abs_of_pos hr_pos]
      have h3 : |((1 - r) / alpha) * g t| ≤ (1 - r) * B_z := by
        rw [abs_mul, abs_of_nonneg hcoeff_nonneg]
        calc
          ((1 - r) / alpha) * |g t| ≤ ((1 - r) / alpha) * G_max :=
            mul_le_mul_of_nonneg_left (hg t) hcoeff_nonneg
          _ = (1 - r) * B_z := hcoeff_eq
      linarith
    have hsub : |z (t + 1)| - B_z ≤ r * (|z t| - B_z) := by linarith
    have hle_exc : |z (t + 1)| - B_z ≤ r * lyapunovExcessBall B_z (z t) := by
      calc
        |z (t + 1)| - B_z ≤ r * (|z t| - B_z) := hsub
        _ ≤ r * lyapunovExcessBall B_z (z t) :=
          mul_le_mul_of_nonneg_left (le_max_left _ _) hr_pos.le
    unfold lyapunovExcessBall
    exact max_le hle_exc (mul_nonneg hr_pos.le (lyapunovExcessBall_nonneg B_z (z t)))
  have h_geom : ∀ t : ℕ, lyapunovExcessBall B_z (z t) ≤ r ^ t * lyapunovExcessBall B_z z₀ := by
    intro t
    induction t with
    | zero => simp [z, expEulerLatentTraj]
    | succ t ih =>
        calc
          lyapunovExcessBall B_z (z (t + 1)) ≤ r * lyapunovExcessBall B_z (z t) := h_step_contr t
          _ ≤ r * (r ^ t * lyapunovExcessBall B_z z₀) :=
            mul_le_mul_of_nonneg_left ih hr_pos.le
          _ = r ^ (t + 1) * lyapunovExcessBall B_z z₀ := by ring
  have h_bound : ∀ t : ℕ, |z t| ≤ max |z₀| B_z := by
    intro t
    have hpow_le : r ^ t ≤ 1 := pow_le_one₀ hr_pos.le hr_lt1.le
    have h1 : |z t| ≤ B_z + lyapunovExcessBall B_z (z t) := abs_le_add_lyapunovExcessBall B_z (z t)
    have h2 : lyapunovExcessBall B_z (z t) ≤ lyapunovExcessBall B_z z₀ := by
      calc
        lyapunovExcessBall B_z (z t) ≤ r ^ t * lyapunovExcessBall B_z z₀ := h_geom t
        _ ≤ 1 * lyapunovExcessBall B_z z₀ :=
          mul_le_mul_of_nonneg_right hpow_le (lyapunovExcessBall_nonneg B_z z₀)
        _ = lyapunovExcessBall B_z z₀ := one_mul _
    have h3 : B_z + lyapunovExcessBall B_z z₀ = max |z₀| B_z := add_lyapunovExcessBall_eq_max B_z z₀
    linarith
  have h_inv : |z₀| ≤ B_z → ∀ t : ℕ, |z t| ≤ B_z := by
    intro hz0 t
    have hV0 : lyapunovExcessBall B_z z₀ = 0 := lyapunovExcessBall_eq_zero_of_le hz0
    have hVt : lyapunovExcessBall B_z (z t) ≤ 0 := by
      have := h_geom t
      rw [hV0, mul_zero] at this
      exact this
    have h1 : |z t| ≤ B_z + lyapunovExcessBall B_z (z t) := abs_le_add_lyapunovExcessBall B_z (z t)
    linarith
  exact ⟨⟨hr_pos, hr_lt1, h1r_pos⟩, hstep_ball, h_step_contr, h_geom, h_bound, h_inv⟩

/--
**Main Theorem 5 (`organoid_tan_exp_euler_invariant_ball`)**:
1. Unconditional contraction (`0 < exp(-α dt) < 1`), single-step ball invariance, geometric
   Lyapunov excess contraction, global bound `|z t| ≤ max |z₀| (G_max / α)`, and invariant
   ball preservation `|z t| ≤ G_max / α` for **all** `dt > 0`, `α > 0`, `G_max ≥ 0`.
2. 4D `OrganoidTANCell` vector specialization (`Fin 4 → ℝ` with `lam k ≥ 1/10 > 0`,
   `alpha_z k ≥ 0`, `|phi_e t k| ≤ 1`, `g t k = alpha_z k * phi_e t k`, `B_{z,k} = alpha_z k / lam k`).
-/
theorem organoid_tan_exp_euler_invariant_ball :
    (∀ (alpha G_max dt z₀ : ℝ) (g : ℕ → ℝ),
      0 < alpha → 0 ≤ G_max → 0 < dt → (∀ t : ℕ, |g t| ≤ G_max) →
      let r := Real.exp (-alpha * dt)
      let B_z := G_max / alpha
      let z := expEulerLatentTraj alpha dt z₀ g
      (0 < r ∧ r < 1 ∧ 0 < 1 - r) ∧
      (∀ z_in g_val : ℝ, |z_in| ≤ B_z → |g_val| ≤ G_max →
        |expEulerLatentStep alpha dt z_in g_val| ≤ B_z) ∧
      (∀ t : ℕ, lyapunovExcessBall B_z (z (t + 1)) ≤ r * lyapunovExcessBall B_z (z t)) ∧
      (∀ t : ℕ, lyapunovExcessBall B_z (z t) ≤ r ^ t * lyapunovExcessBall B_z z₀) ∧
      (∀ t : ℕ, |z t| ≤ max |z₀| B_z) ∧
      (|z₀| ≤ B_z → ∀ t : ℕ, |z t| ≤ B_z)) ∧
    (∀ (lam alpha_z z₀ : Fin 4 → ℝ) (phi_e : ℕ → Fin 4 → ℝ) (dt : ℝ),
      (∀ k : Fin 4, (1 / 10 : ℝ) ≤ lam k) →
      (∀ k : Fin 4, 0 ≤ alpha_z k) →
      0 < dt →
      (∀ t : ℕ, ∀ k : Fin 4, |phi_e t k| ≤ 1) →
      let z_vec : ℕ → Fin 4 → ℝ := fun t k =>
        expEulerLatentTraj (lam k) dt (z₀ k) (fun s => alpha_z k * phi_e s k) t
      (∀ t : ℕ, ∀ k : Fin 4, |z_vec t k| ≤ max |z₀ k| (alpha_z k / lam k)) ∧
      ((∀ k : Fin 4, |z₀ k| ≤ alpha_z k / lam k) →
        ∀ t : ℕ, ∀ k : Fin 4, |z_vec t k| ≤ alpha_z k / lam k)) := by
  refine ⟨?_, ?_⟩
  · intro alpha G_max dt z₀ g halpha hG hdt hg
    exact expEulerLatent_traj_bounds alpha G_max dt z₀ g halpha hG hdt hg
  · intro lam alpha_z z₀ phi_e dt hlam halpha hdt hphi
    dsimp only
    have hcomp :
        ∀ k : Fin 4,
          (∀ t : ℕ,
            |expEulerLatentTraj (lam k) dt (z₀ k) (fun s => alpha_z k * phi_e s k) t| ≤
              max |z₀ k| (alpha_z k / lam k)) ∧
          (|z₀ k| ≤ alpha_z k / lam k →
            ∀ t : ℕ,
              |expEulerLatentTraj (lam k) dt (z₀ k) (fun s => alpha_z k * phi_e s k) t| ≤
                alpha_z k / lam k) := by
      intro k
      have hlam_pos : 0 < lam k := lt_of_lt_of_le (by norm_num) (hlam k)
      have hg_k : ∀ s : ℕ, |alpha_z k * phi_e s k| ≤ alpha_z k := by
        intro s
        rw [abs_mul, abs_of_nonneg (halpha k)]
        calc
          alpha_z k * |phi_e s k| ≤ alpha_z k * 1 :=
            mul_le_mul_of_nonneg_left (hphi s k) (halpha k)
          _ = alpha_z k := mul_one _
      have hb := expEulerLatent_traj_bounds (lam k) (alpha_z k) dt (z₀ k)
        (fun s => alpha_z k * phi_e s k) hlam_pos (halpha k) hdt hg_k
      exact ⟨hb.2.2.2.2.1, hb.2.2.2.2.2⟩
    refine ⟨fun t k => (hcomp k).1 t, ?_⟩
    intro hz0 t k
    exact (hcomp k).2 (hz0 k) t

end ExpEulerInvariantBall

section OrganoidFilmBudgetAndSimt

/-- Stage 1 rectified surprise gate parameters (`eps_raw`: `4`). -/
def organoidStage1SurpriseParams : ℕ := 4

/-- Stage 2 2-head 1D metric band-pass attention parameters (`18 + 10 + 20 + 2 = 50`). -/
def organoidStage2AttnParams : ℕ := 50

/-- Stage 3 bias-free surprise modulation parameters (`W_s`: `4 * 4 = 16`). -/
def organoidStage3ModParams : ℕ := 16

/-- Stage 4 base dissipative latent ODE parameters (`272 + 68 + 8 = 348`). -/
def organoidStage4BaseOdeParams : ℕ := 348

/-- Stage 4 branchless FiLM parameters over `3` fates (`2 * 3 * 16 = 96`). -/
def organoidStage4FilmParams : ℕ := 96

/-- Stage 4 total parameters (`348 + 96 = 444`). -/
def organoidStage4TotalParams : ℕ := organoidStage4BaseOdeParams + organoidStage4FilmParams

/-- Stage 5 base physics-locked readout parameters (`108 + 78 = 186`). -/
def organoidStage5BaseReadoutParams : ℕ := 186

/-- Stage 5 branchless FiLM parameters over `3` fates (`2 * 3 * 12 = 72`). -/
def organoidStage5FilmParams : ℕ := 72

/-- Stage 5 total parameters (`186 + 72 = 258`). -/
def organoidStage5TotalParams : ℕ := organoidStage5BaseReadoutParams + organoidStage5FilmParams

/-- Exact trainable parameter count of `OrganoidTANCell` (`772`), strictly `O(1)` in `W`. -/
def organoidParamCount (_W : ℕ) : ℕ :=
  organoidStage1SurpriseParams + organoidStage2AttnParams + organoidStage3ModParams +
    organoidStage4TotalParams + organoidStage5TotalParams

/-- General architectural parameter count formula matching `OrganoidTANCell`. -/
def organoidParamCountGeneral
    (d_u d_z n_heads d_v h_state h_ro d_out n_fates _W : ℕ) : ℕ :=
  let d_c := n_heads * d_v
  let d_e := d_u + 2 * d_c + d_z
  d_u +
  (n_heads * ((d_z + d_u + 1) + (d_u + 1) + (d_u * d_v + d_v)) + n_heads) +
  (d_u * d_c) +
  ((d_e * h_state + h_state) + (h_state * d_z + d_z) + 2 * d_z + 2 * n_fates * h_state) +
  (((d_z + d_u) * h_ro + h_ro) + (h_ro * d_out + d_out) + 2 * n_fates * h_ro)

/-- FP32 scalar size in bytes (`4`). -/
def fp32Bytes : ℕ := 4

/-- `3.5 KB` parameter footprint ceiling (`3,584` bytes). -/
def budget35KBBytes : ℕ := 3584

/-- GPU Shared Memory (SMEM) budget per SM (`128 KB = 131,072` bytes). -/
def smem128KBBytes : ℕ := 128 * 1024

/-- Branchless FiLM lookup table across `{0: Lgr5_Stem, 1: Transit_Amplifying, 2: Differentiated}`
for Stage 4 (`16`) and Stage 5 (`12`). -/
structure OrganoidFilmLUT where
  gammaState : Fin 3 → Fin 16 → ℝ
  betaState  : Fin 3 → Fin 16 → ℝ
  gammaRo    : Fin 3 → Fin 12 → ℝ
  betaRo     : Fin 3 → Fin 12 → ℝ

/-- SIMT lane register file for `OrganoidTANCell`. -/
structure OrganoidLaneRegs where
  hState : Fin 16 → ℝ
  hRo    : Fin 12 → ℝ
  zState : Fin 4 → ℝ
  logits : Fin 6 → ℝ

/-- SIMT instruction combining an optional branch predicate with register transition. -/
structure SimtOrganoidInstr where
  cond? : Option (Fin 32 → Bool)
  op    : OrganoidFilmLUT → Fin 3 → OrganoidLaneRegs → OrganoidLaneRegs

/-- Per-instruction active lane mask across a 32-lane SIMT warp. -/
def execMask (_tau : Fin 32 → Fin 3) (instr : SimtOrganoidInstr) : Fin 32 → Bool :=
  fun lane =>
    match instr.cond? with
    | none => true
    | some pred => pred lane

/-- Single-instruction SIMT warp state transition applying `execMask`. -/
def stepWarp (lut : OrganoidFilmLUT) (tau : Fin 32 → Fin 3)
    (instr : SimtOrganoidInstr) (regs : Fin 32 → OrganoidLaneRegs) : Fin 32 → OrganoidLaneRegs :=
  fun lane => if execMask tau instr lane then instr.op lut (tau lane) (regs lane) else regs lane

/-- Number of active lanes in a 32-lane SIMT warp mask. -/
def activeLanes (mask : Fin 32 → Bool) : ℕ :=
  ∑ lane : Fin 32, if mask lane then 1 else 0

/-- Number of divergent (masked-off) lanes in a 32-lane SIMT warp. -/
def divergentLanes (mask : Fin 32 → Bool) : ℕ :=
  32 - activeLanes mask

/-- Branchless FiLM affine modulation for Stage 4 (`hState`) and Stage 5 (`hRo`). -/
def filmModulate (lut : OrganoidFilmLUT) (f : Fin 3) (regs : OrganoidLaneRegs) : OrganoidLaneRegs :=
  { regs with
    hState := fun j => lut.gammaState f j * regs.hState j + lut.betaState f j
    hRo := fun j => lut.gammaRo f j * regs.hRo j + lut.betaRo f j }

/-- Branchless FiLM SIMT instruction (`cond? := none`). -/
def filmModulateInstr : SimtOrganoidInstr :=
  { cond? := none
    op := filmModulate }

lemma activeLanes_branchless (tau : Fin 32 → Fin 3) (instr : SimtOrganoidInstr)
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

/-- Physical upper caps for `OrganoidTANCell` readouts. -/
structure OrganoidCaps where
  V_O2_cap     : ℝ
  r_prol_cap   : ℝ
  r_apop_cap   : ℝ
  gamma_01_cap : ℝ
  gamma_12_cap : ℝ
  chi_cap      : ℝ

/-- 6-channel phenotypic readout of `OrganoidTANCell`. -/
structure OrganoidPhenotype where
  V_O2     : ℝ
  r_prol   : ℝ
  r_apop   : ℝ
  gamma_01 : ℝ
  gamma_12 : ℝ
  chi      : ℝ

/-- Physics-locked readout map (`sigmoid` on first 5 non-negative rates, `tanh` on `chi`). -/
noncomputable def lockedOrganoidReadout (caps : OrganoidCaps) (logits : Fin 6 → ℝ) :
    OrganoidPhenotype :=
  { V_O2     := caps.V_O2_cap * sigmoid (logits 0)
    r_prol   := caps.r_prol_cap * sigmoid (logits 1)
    r_apop   := caps.r_apop_cap * sigmoid (logits 2)
    gamma_01 := caps.gamma_01_cap * sigmoid (logits 3)
    gamma_12 := caps.gamma_12_cap * sigmoid (logits 4)
    chi      := caps.chi_cap * tanhReal (logits 5) }

lemma lockedOrganoidReadout_bounds (caps : OrganoidCaps) (logits : Fin 6 → ℝ)
    (hV : 0 < caps.V_O2_cap) (hrp : 0 < caps.r_prol_cap)
    (hra : 0 < caps.r_apop_cap) (hg01 : 0 < caps.gamma_01_cap)
    (hg12 : 0 < caps.gamma_12_cap) (hchi : 0 < caps.chi_cap) :
    let p := lockedOrganoidReadout caps logits
    0 < p.V_O2 ∧ p.V_O2 < caps.V_O2_cap ∧
    vNeg p.V_O2 = 0 ∧
    0 < p.r_prol ∧ p.r_prol < caps.r_prol_cap ∧
    0 < p.r_apop ∧ p.r_apop < caps.r_apop_cap ∧
    0 < p.gamma_01 ∧ p.gamma_01 < caps.gamma_01_cap ∧
    0 < p.gamma_12 ∧ p.gamma_12 < caps.gamma_12_cap ∧
    -caps.chi_cap < p.chi ∧ p.chi < caps.chi_cap := by
  dsimp only [lockedOrganoidReadout]
  have hs0 := sigmoid_pos (logits 0)
  have hs0' := sigmoid_lt_one (logits 0)
  have hs1 := sigmoid_pos (logits 1)
  have hs1' := sigmoid_lt_one (logits 1)
  have hs2 := sigmoid_pos (logits 2)
  have hs2' := sigmoid_lt_one (logits 2)
  have hs3 := sigmoid_pos (logits 3)
  have hs3' := sigmoid_lt_one (logits 3)
  have hs4 := sigmoid_pos (logits 4)
  have hs4' := sigmoid_lt_one (logits 4)
  have ht5_neg := tanhReal_gt_neg_one (logits 5)
  have ht5_pos := tanhReal_lt_one (logits 5)
  have hV_pos : 0 < caps.V_O2_cap * sigmoid (logits 0) := mul_pos hV hs0
  have hV_lt : caps.V_O2_cap * sigmoid (logits 0) < caps.V_O2_cap := by
    calc
      caps.V_O2_cap * sigmoid (logits 0) < caps.V_O2_cap * 1 :=
        mul_lt_mul_of_pos_left hs0' hV
      _ = caps.V_O2_cap := mul_one _
  have hrp_pos : 0 < caps.r_prol_cap * sigmoid (logits 1) := mul_pos hrp hs1
  have hrp_lt : caps.r_prol_cap * sigmoid (logits 1) < caps.r_prol_cap := by
    calc
      caps.r_prol_cap * sigmoid (logits 1) < caps.r_prol_cap * 1 :=
        mul_lt_mul_of_pos_left hs1' hrp
      _ = caps.r_prol_cap := mul_one _
  have hra_pos : 0 < caps.r_apop_cap * sigmoid (logits 2) := mul_pos hra hs2
  have hra_lt : caps.r_apop_cap * sigmoid (logits 2) < caps.r_apop_cap := by
    calc
      caps.r_apop_cap * sigmoid (logits 2) < caps.r_apop_cap * 1 :=
        mul_lt_mul_of_pos_left hs2' hra
      _ = caps.r_apop_cap := mul_one _
  have hg01_pos : 0 < caps.gamma_01_cap * sigmoid (logits 3) := mul_pos hg01 hs3
  have hg01_lt : caps.gamma_01_cap * sigmoid (logits 3) < caps.gamma_01_cap := by
    calc
      caps.gamma_01_cap * sigmoid (logits 3) < caps.gamma_01_cap * 1 :=
        mul_lt_mul_of_pos_left hs3' hg01
      _ = caps.gamma_01_cap := mul_one _
  have hg12_pos : 0 < caps.gamma_12_cap * sigmoid (logits 4) := mul_pos hg12 hs4
  have hg12_lt : caps.gamma_12_cap * sigmoid (logits 4) < caps.gamma_12_cap := by
    calc
      caps.gamma_12_cap * sigmoid (logits 4) < caps.gamma_12_cap * 1 :=
        mul_lt_mul_of_pos_left hs4' hg12
      _ = caps.gamma_12_cap := mul_one _
  have hchi_gt : -caps.chi_cap < caps.chi_cap * tanhReal (logits 5) := by
    calc
      -caps.chi_cap = caps.chi_cap * (-1) := by ring
      _ < caps.chi_cap * tanhReal (logits 5) := mul_lt_mul_of_pos_left ht5_neg hchi
  have hchi_lt : caps.chi_cap * tanhReal (logits 5) < caps.chi_cap := by
    calc
      caps.chi_cap * tanhReal (logits 5) < caps.chi_cap * 1 :=
        mul_lt_mul_of_pos_left ht5_pos hchi
      _ = caps.chi_cap := mul_one _
  exact ⟨hV_pos, hV_lt, vNeg_eq_zero_of_nonneg hV_pos.le,
    hrp_pos, hrp_lt, hra_pos, hra_lt, hg01_pos, hg01_lt, hg12_pos, hg12_lt, hchi_gt, hchi_lt⟩

/-- Empirical cohort fraction of cells in developmental fate `k : Fin 3`
(`{0: Lgr5_Stem, 1: Transit_Amplifying, 2: Differentiated_Epithelial}`). -/
noncomputable def fateFrac {N : ℕ} (fate : Fin N → Fin 3) (k : Fin 3) : ℝ :=
  ((Finset.univ.filter (fun i : Fin N => fate i = k)).card : ℝ) / (N : ℝ)

lemma fate_simplex_conservation {N : ℕ} (hN : 1 ≤ N) (fate : Fin N → Fin 3) :
    (∀ k : Fin 3, 0 ≤ fateFrac fate k ∧ fateFrac fate k ≤ 1) ∧
    fateFrac fate 0 + fateFrac fate 1 + fateFrac fate 2 = 1 := by
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (lt_of_lt_of_le Nat.zero_lt_one hN)
  have hbounds : ∀ k : Fin 3, 0 ≤ fateFrac fate k ∧ fateFrac fate k ≤ 1 := by
    intro k
    unfold fateFrac
    have hcard_le : (Finset.univ.filter (fun i : Fin N => fate i = k)).card ≤ N := by
      calc
        (Finset.univ.filter (fun i : Fin N => fate i = k)).card ≤
            (Finset.univ : Finset (Fin N)).card := Finset.card_le_card (Finset.filter_subset _ _)
        _ = N := Finset.card_fin N
    have hcard_real : ((Finset.univ.filter (fun i : Fin N => fate i = k)).card : ℝ) ≤ (N : ℝ) := by
      exact_mod_cast hcard_le
    exact ⟨div_nonneg (Nat.cast_nonneg _) hN_pos.le, (div_le_one hN_pos).mpr hcard_real⟩
  have hmaps : ∀ i ∈ (Finset.univ : Finset (Fin N)), fate i ∈ (Finset.univ : Finset (Fin 3)) :=
    fun _ _ => Finset.mem_univ _
  have hcard_nat := Finset.card_eq_sum_card_fiberwise hmaps
  rw [Finset.card_fin, Fin.sum_univ_three] at hcard_nat
  have hcard_real :
      ((Finset.univ.filter (fun i : Fin N => fate i = 0)).card : ℝ) +
        ((Finset.univ.filter (fun i : Fin N => fate i = 1)).card : ℝ) +
        ((Finset.univ.filter (fun i : Fin N => fate i = 2)).card : ℝ) = (N : ℝ) := by
    exact_mod_cast hcard_nat.symm
  have hsum_one : fateFrac fate 0 + fateFrac fate 1 + fateFrac fate 2 = 1 := by
    unfold fateFrac
    rw [← add_div, ← add_div, hcard_real, div_self hN_pos.ne']
  exact ⟨hbounds, hsum_one⟩

lemma lineageStep_simplex_conservation
    (gamma_01 gamma_12 dt L T D : ℝ)
    (hg01 : 0 ≤ gamma_01) (hg12 : 0 ≤ gamma_12) (hdt : 0 ≤ dt)
    (hL : 0 ≤ L) (hT : 0 ≤ T) (hD : 0 ≤ D) (hsum : L + T + D = 1) :
    let p01 := lineageDiffProb gamma_01 dt
    let p12 := lineageDiffProb gamma_12 dt
    let st := lineageStep p01 p12 L T D
    0 ≤ st.1 ∧ 0 ≤ st.2.1 ∧ 0 ≤ st.2.2 ∧ st.1 + st.2.1 + st.2.2 = 1 := by
  dsimp only [lineageStep, lineageDiffProb]
  have hp01_le1 : Real.exp (-(gamma_01 * dt)) ≤ 1 := by
    rw [Real.exp_le_one_iff]
    nlinarith
  have hp12_le1 : Real.exp (-(gamma_12 * dt)) ≤ 1 := by
    rw [Real.exp_le_one_iff]
    nlinarith
  have hp01_pos : 0 < Real.exp (-(gamma_01 * dt)) := Real.exp_pos _
  have hp12_pos : 0 < Real.exp (-(gamma_12 * dt)) := Real.exp_pos _
  have h1_nonneg : 0 ≤ (1 - (1 - Real.exp (-(gamma_01 * dt)))) * L := by nlinarith
  have h2_nonneg : 0 ≤ (1 - (1 - Real.exp (-(gamma_12 * dt)))) * T +
      (1 - Real.exp (-(gamma_01 * dt))) * L := by nlinarith
  have h3_nonneg : 0 ≤ D + (1 - Real.exp (-(gamma_12 * dt))) * T := by nlinarith
  refine ⟨h1_nonneg, h2_nonneg, h3_nonneg, ?_⟩
  linarith

/--
**Main Theorem 6 (`organoid_film_budget_and_o1_in_w`)**:
1. Exact `OrganoidTANCell` trainable budget (`4 + 50 + 16 + 444 + 258 = 772` params),
   FP32 footprint `3,088 B < 3,584 B` (`3.5 KB`) and `< 2.4%` of `128 KB` GPU SMEM, and strict
   `O(1)` independence of history window `W`.
2. Branchless SIMT FiLM across `3` developmental fates `{0: Lgr5_Stem, 1: TA, 2: Differentiated}`:
   `activeLanes = 32` and `divergentLanes = 0` for any mixed warp assignment `tau : Fin 32 → Fin 3`,
   with exact affine FiLM output equations.
3. Physics-locked readout bounds (`0 < V_O2 < V_O2_cap`, `vNeg V_O2 = 0`, positive bounded rates,
   and `-chi_cap < chi < chi_cap`).
4. 3-fate simplex conservation (`Lgr5 + TA + Diff = 1`) for both empirical cohorts (`N ≥ 1`) and
   continuous Markov lineage transitions.
-/
theorem organoid_film_budget_and_o1_in_w :
    (organoidStage1SurpriseParams = 4 ∧
      organoidStage2AttnParams = 50 ∧
      organoidStage3ModParams = 16 ∧
      organoidStage4TotalParams = 444 ∧
      organoidStage5TotalParams = 258 ∧
      4 + 50 + 16 + 444 + 258 = 772 ∧
      organoidParamCount 5 = 772 ∧
      organoidParamCountGeneral 4 4 2 2 16 12 6 3 5 = 772 ∧
      (∀ W : ℕ, organoidParamCount W = 772) ∧
      (∀ W₁ W₂ : ℕ, organoidParamCount W₁ = organoidParamCount W₂) ∧
      organoidParamCount 5 * fp32Bytes = 3088 ∧
      3088 < budget35KBBytes ∧
      3088 * 1000 < 24 * smem128KBBytes) ∧
    (∀ (tau : Fin 32 → Fin 3) (lut : OrganoidFilmLUT) (regs : Fin 32 → OrganoidLaneRegs),
      (∀ instr : SimtOrganoidInstr, instr.cond? = none →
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
    (∀ (caps : OrganoidCaps) (logits : Fin 6 → ℝ),
      0 < caps.V_O2_cap → 0 < caps.r_prol_cap → 0 < caps.r_apop_cap →
      0 < caps.gamma_01_cap → 0 < caps.gamma_12_cap → 0 < caps.chi_cap →
      let p := lockedOrganoidReadout caps logits
      0 < p.V_O2 ∧ p.V_O2 < caps.V_O2_cap ∧
      vNeg p.V_O2 = 0 ∧
      0 < p.r_prol ∧ p.r_prol < caps.r_prol_cap ∧
      0 < p.r_apop ∧ p.r_apop < caps.r_apop_cap ∧
      0 < p.gamma_01 ∧ p.gamma_01 < caps.gamma_01_cap ∧
      0 < p.gamma_12 ∧ p.gamma_12 < caps.gamma_12_cap ∧
      -caps.chi_cap < p.chi ∧ p.chi < caps.chi_cap) ∧
    ((∀ {N : ℕ}, 1 ≤ N → ∀ (fate : Fin N → Fin 3),
        (∀ k : Fin 3, 0 ≤ fateFrac fate k ∧ fateFrac fate k ≤ 1) ∧
        fateFrac fate 0 + fateFrac fate 1 + fateFrac fate 2 = 1) ∧
      (∀ (gamma_01 gamma_12 dt L T D : ℝ),
        0 ≤ gamma_01 → 0 ≤ gamma_12 → 0 ≤ dt →
        0 ≤ L → 0 ≤ T → 0 ≤ D → L + T + D = 1 →
        let p01 := lineageDiffProb gamma_01 dt
        let p12 := lineageDiffProb gamma_12 dt
        let st := lineageStep p01 p12 L T D
        0 ≤ st.1 ∧ 0 ≤ st.2.1 ∧ 0 ≤ st.2.2 ∧ st.1 + st.2.1 + st.2.2 = 1)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · refine ⟨rfl, rfl, rfl, rfl, rfl, by norm_num, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · norm_num [organoidParamCount, organoidStage1SurpriseParams, organoidStage2AttnParams,
        organoidStage3ModParams, organoidStage4TotalParams, organoidStage4BaseOdeParams,
        organoidStage4FilmParams, organoidStage5TotalParams, organoidStage5BaseReadoutParams,
        organoidStage5FilmParams]
    · norm_num [organoidParamCountGeneral]
    · intro _W
      norm_num [organoidParamCount, organoidStage1SurpriseParams, organoidStage2AttnParams,
        organoidStage3ModParams, organoidStage4TotalParams, organoidStage4BaseOdeParams,
        organoidStage4FilmParams, organoidStage5TotalParams, organoidStage5BaseReadoutParams,
        organoidStage5FilmParams]
    · intro _W₁ _W₂
      rfl
    · norm_num [organoidParamCount, organoidStage1SurpriseParams, organoidStage2AttnParams,
        organoidStage3ModParams, organoidStage4TotalParams, organoidStage4BaseOdeParams,
        organoidStage4FilmParams, organoidStage5TotalParams, organoidStage5BaseReadoutParams,
        organoidStage5FilmParams, fp32Bytes]
    · norm_num [budget35KBBytes]
    · norm_num [smem128KBBytes]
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
  · intro caps logits hV hrp hra hg01 hg12 hchi
    exact lockedOrganoidReadout_bounds caps logits hV hrp hra hg01 hg12 hchi
  · refine ⟨?_, ?_⟩
    · intro N hN fate
      exact fate_simplex_conservation hN fate
    · intro gamma_01 gamma_12 dt L T D hg01 hg12 hdt hL hT hD hsum
      exact lineageStep_simplex_conservation gamma_01 gamma_12 dt L T D hg01 hg12 hdt hL hT hD hsum

end OrganoidFilmBudgetAndSimt

#print axioms patankar_wnt_oxygen_positivity_and_box
#print axioms budding_asymmetry_vs_uniform_cyst
#print axioms wnt_niche_tip_enrichment_monotone
#print axioms hypoxic_core_cavitation_decoupled_from_wnt
#print axioms organoid_tan_exp_euler_invariant_ball
#print axioms organoid_film_budget_and_o1_in_w

end TANTissue.OrganoidMorphogenesisAndSpatialPatterns
