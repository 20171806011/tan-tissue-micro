import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Data.Fintype.Basic
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Fin
import Mathlib.Data.Finset.Card
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.GCongr

/-!
# Module 7: End-to-End Coupled Tissue Invariance & Hardware/Biological Scaling (`TANTissue.CoupledAndScaling`)

Formalizes the end-to-end coupled multi-stage tissue invariance, 2D-vs-3D diffusive scaling,
Morton-RLE and multi-rate hardware scaling, heterogeneous SRAM residency & Phase 4 modular
parameter budgets, and teacher-to-student foundation-model distillation safety locks:

1. **Group 1**: `coupled_tissue_all_time_invariance` + `coupled_tissue_active_mitosis_witness`
2. **Group 2**: `surface_to_volume_3d_gt_2d`, `radial_diffusion_2d_3d_profiles`, `necrotic_onset_radius_3d_vs_2d`
3. **Group 3**: `dense_bins_1e8_exceeds_24gb`, `morton_rle_1e8_under_2gb`, `morton_rle_compression_gt_24x`, `multirate_strict_work_reduction`
4. **Group 4**: `heterogeneous_50type_film_sram_resident`, `heterogeneous_lora_r1_sram_resident`, `phase4_modular_budget_le_2000`
5. **Group 5**: `teacher_distillation_preserves_physics_locks`
-/

namespace TANTissue.CoupledAndScaling

open scoped BigOperators

/-! ## Shared Physics-Locked Operators, Patankar-IMEX Solver & Cell Coupling -/

section SharedCore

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
  have hexp : 0 < Real.exp (-x) := Real.exp_pos (-x)
  have hden : 1 < 1 + Real.exp (-x) := by linarith
  exact inv_lt_one_of_one_lt₀ hden

lemma sigmoid_nonneg (x : ℝ) : 0 ≤ sigmoid x :=
  (sigmoid_pos x).le

lemma sigmoid_le_one (x : ℝ) : sigmoid x ≤ 1 :=
  (sigmoid_lt_one x).le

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
  V_max   : ℝ
  r_prol  : ℝ
  r_death : ℝ
  chi     : ℝ

/-- Physics-locked phenotypic readout for `M3TANCell`. -/
noncomputable def m3LockedReadout (logits : Fin 4 → ℝ) : M3Phenotype :=
  { V_max   := V_max_cap * sigmoid (logits 0)
    r_prol  := r_prol_cap * sigmoid (logits 1)
    r_death := r_death_cap * sigmoid (logits 2)
    chi     := chi_cap * tanhReal (logits 3) }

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

/-- Explicit positive nutrient-creation source `s_{c,-}` at a grid node driven by cells. -/
noncomputable def nodeNegativeSource {N : ℕ}
    (phenos : Fin N → M3Phenotype)
    (cicW w_cell c_cell : Fin N → ℝ) (K_m : ℝ) : ℝ :=
  min 20 (max 0 (∑ i : Fin N, cicW i * w_cell i * (vNeg (phenos i).V_max * c_cell i / (K_m + c_cell i))))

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
      ∑ i : Fin N, cicW i * w_cell i * (vNeg (phenos i).V_max * c_cell i / (K_m + c_cell i)) = 0 := by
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

/-- 2D 4-neighbor Patankar-IMEX node update with explicit negative-source slot `s_neg`. -/
noncomputable def patankarUpdate2D (c_m c_ext s_neg s1 s2 s3 s4 dt_sub alpha gamma kappa : ℝ) : ℝ :=
  (c_m + dt_sub * (gamma * c_ext + s_neg) + alpha * (s1 + s2 + s3 + s4)) /
    (1 + dt_sub * (gamma + kappa) + 4 * alpha)

lemma patankar_2d_node_box_invariance
    (C_star c_m c_ext s1 s2 s3 s4 dt_sub alpha gamma kappa : ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 ≤ alpha)
    (hgamma : 0 ≤ gamma) (hkappa : 0 ≤ kappa)
    (hcm : 0 ≤ c_m ∧ c_m ≤ C_star)
    (hcext : 0 ≤ c_ext ∧ c_ext ≤ C_star)
    (hs1 : 0 ≤ s1 ∧ s1 ≤ C_star)
    (hs2 : 0 ≤ s2 ∧ s2 ≤ C_star)
    (hs3 : 0 ≤ s3 ∧ s3 ≤ C_star)
    (hs4 : 0 ≤ s4 ∧ s4 ≤ C_star) :
    0 ≤ patankarUpdate2D c_m c_ext 0 s1 s2 s3 s4 dt_sub alpha gamma kappa ∧
      patankarUpdate2D c_m c_ext 0 s1 s2 s3 s4 dt_sub alpha gamma kappa ≤ C_star := by
  unfold patankarUpdate2D
  have hC : 0 ≤ C_star := le_trans hcm.1 hcm.2
  have hdt_gk : 0 ≤ dt_sub * (gamma + kappa) := mul_nonneg hdt.le (add_nonneg hgamma hkappa)
  have hden : 0 < 1 + dt_sub * (gamma + kappa) + 4 * alpha := by linarith
  have hnum_nonneg : 0 ≤ c_m + dt_sub * (gamma * c_ext + 0) + alpha * (s1 + s2 + s3 + s4) := by
    have h1 : 0 ≤ dt_sub * (gamma * c_ext + 0) :=
      mul_nonneg hdt.le (by nlinarith [hgamma, hcext.1])
    have h2 : 0 ≤ alpha * (s1 + s2 + s3 + s4) :=
      mul_nonneg halpha (by linarith [hs1.1, hs2.1, hs3.1, hs4.1])
    linarith [hcm.1]
  refine ⟨div_nonneg hnum_nonneg hden.le, ?_⟩
  rw [div_le_iff₀ hden]
  have hdiff1 : 0 ≤ dt_sub * gamma * (C_star - c_ext) :=
    mul_nonneg (mul_nonneg hdt.le hgamma) (sub_nonneg.mpr hcext.2)
  have hdiff2 : 0 ≤ dt_sub * kappa * C_star :=
    mul_nonneg (mul_nonneg hdt.le hkappa) hC
  have hdiff3 : 0 ≤ alpha * ((C_star - s1) + (C_star - s2) + (C_star - s3) + (C_star - s4)) :=
    mul_nonneg halpha (by linarith [hs1.2, hs2.2, hs3.2, hs4.2])
  linarith [hcm.2]

end SharedCore

/-! ## Group 1: End-to-End Coupled Multi-Stage Tissue Global Invariance -/

section Group1CoupledInvariance

/-- Interior node predicate on a `G × G` grid. -/
def isInterior (G : ℕ) (i j : Fin G) : Prop :=
  1 ≤ i.val ∧ i.val + 1 < G ∧ 1 ≤ j.val ∧ j.val + 1 < G

instance (G : ℕ) (i j : Fin G) : Decidable (isInterior G i j) :=
  inferInstanceAs (Decidable (1 ≤ i.val ∧ i.val + 1 < G ∧ 1 ≤ j.val ∧ j.val + 1 < G))

/-- Red checkerboard interior mask. -/
def isRed (G : ℕ) (i j : Fin G) : Prop :=
  isInterior G i j ∧ (i.val + j.val) % 2 = 0

instance (G : ℕ) (i j : Fin G) : Decidable (isRed G i j) :=
  inferInstanceAs (Decidable (isInterior G i j ∧ (i.val + j.val) % 2 = 0))

/-- Black checkerboard interior mask. -/
def isBlack (G : ℕ) (i j : Fin G) : Prop :=
  isInterior G i j ∧ (i.val + j.val) % 2 = 1

instance (G : ℕ) (i j : Fin G) : Decidable (isBlack G i j) :=
  inferInstanceAs (Decidable (isInterior G i j ∧ (i.val + j.val) % 2 = 1))

/-- 4-neighbor values `(u[i+1,j], u[i-1,j], u[i,j+1], u[i,j-1])` at interior nodes. -/
def nbrValues (G : ℕ) (u : Fin G → Fin G → ℝ) (i j : Fin G) : ℝ × ℝ × ℝ × ℝ :=
  if h : isInterior G i j then
    (u ⟨i.val + 1, h.2.1⟩ j,
     u ⟨i.val - 1, by omega⟩ j,
     u i ⟨j.val + 1, h.2.2.2⟩,
     u i ⟨j.val - 1, by omega⟩)
  else
    (0, 0, 0, 0)

/-- Dirichlet boundary imposition: interior retains `u`, boundary set to `c_ext`. -/
def applyDirichlet (G : ℕ) (u : Fin G → Fin G → ℝ) (c_ext : ℝ) (i j : Fin G) : ℝ :=
  if isInterior G i j then u i j else c_ext

/-- Red pass of Red-Black Gauss-Seidel with per-node explicit source `s_neg`. -/
noncomputable def rbGsRedPass (G : ℕ) (u_m u_curr : Fin G → Fin G → ℝ)
    (c_ext dt_sub alpha : ℝ) (gamma kappa s_neg : Fin G → Fin G → ℝ)
    (i j : Fin G) : ℝ :=
  if isRed G i j then
    let (s1, s2, s3, s4) := nbrValues G u_curr i j
    patankarUpdate2D (u_m i j) c_ext (s_neg i j) s1 s2 s3 s4 dt_sub alpha (gamma i j) (kappa i j)
  else
    u_curr i j

/-- Black pass of Red-Black Gauss-Seidel reading neighbors from `u_red`. -/
noncomputable def rbGsBlackPass (G : ℕ) (u_m u_red : Fin G → Fin G → ℝ)
    (c_ext dt_sub alpha : ℝ) (gamma kappa s_neg : Fin G → Fin G → ℝ)
    (i j : Fin G) : ℝ :=
  if isBlack G i j then
    let (s1, s2, s3, s4) := nbrValues G u_red i j
    patankarUpdate2D (u_m i j) c_ext (s_neg i j) s1 s2 s3 s4 dt_sub alpha (gamma i j) (kappa i j)
  else
    u_red i j

/-- Single sequential Red-then-Black Gauss-Seidel sweep. -/
noncomputable def rbGsSweep (G : ℕ) (u_m u_curr : Fin G → Fin G → ℝ)
    (c_ext dt_sub alpha : ℝ) (gamma kappa s_neg : Fin G → Fin G → ℝ) :
    Fin G → Fin G → ℝ :=
  rbGsBlackPass G u_m (rbGsRedPass G u_m u_curr c_ext dt_sub alpha gamma kappa s_neg)
    c_ext dt_sub alpha gamma kappa s_neg

/-- `K_rb` sequential RB-GS sweeps with frozen substep-start field `u_m`. -/
noncomputable def rbGsSweeps : ℕ → (G : ℕ) → (Fin G → Fin G → ℝ) → (Fin G → Fin G → ℝ) →
    ℝ → ℝ → ℝ → (Fin G → Fin G → ℝ) → (Fin G → Fin G → ℝ) → (Fin G → Fin G → ℝ) →
    (Fin G → Fin G → ℝ)
  | 0, _, _, u_curr, _, _, _, _, _, _ => u_curr
  | k + 1, G, u_m, u_curr, c_ext, dt_sub, alpha, gamma, kappa, s_neg =>
      rbGsSweeps k G u_m (rbGsSweep G u_m u_curr c_ext dt_sub alpha gamma kappa s_neg)
        c_ext dt_sub alpha gamma kappa s_neg

/-- `M_pde` Patankar-IMEX substeps, each running `K_rb` RB-GS sweeps. -/
noncomputable def patankarSubsteps : ℕ → ℕ → (G : ℕ) → (Fin G → Fin G → ℝ) →
    ℝ → ℝ → ℝ → (Fin G → Fin G → ℝ) → (Fin G → Fin G → ℝ) → (Fin G → Fin G → ℝ) →
    (Fin G → Fin G → ℝ)
  | 0, _, _, u_curr, _, _, _, _, _, _ => u_curr
  | m + 1, K_rb, G, u_curr, c_ext, dt_sub, alpha, gamma, kappa, s_neg =>
      patankarSubsteps m K_rb G
        (rbGsSweeps K_rb G u_curr u_curr c_ext dt_sub alpha gamma kappa s_neg)
        c_ext dt_sub alpha gamma kappa s_neg

/-- Full `M_pde`-substep, `K_rb`-sweep Patankar-IMEX RB-GS solver with initial Dirichlet imposition. -/
noncomputable def patankarMultistep (M_pde K_rb G : ℕ) (u_init : Fin G → Fin G → ℝ)
    (c_ext dt_sub alpha : ℝ) (gamma kappa s_neg : Fin G → Fin G → ℝ) :
    Fin G → Fin G → ℝ :=
  patankarSubsteps M_pde K_rb G (applyDirichlet G u_init c_ext) c_ext dt_sub alpha gamma kappa s_neg

private lemma nbrValues_box {G : ℕ} {C_star : ℝ} (u : Fin G → Fin G → ℝ)
    (hu : ∀ i j, 0 ≤ u i j ∧ u i j ≤ C_star) (i j : Fin G) (_hi : isInterior G i j) :
    let (s1, s2, s3, s4) := nbrValues G u i j
    (0 ≤ s1 ∧ s1 ≤ C_star) ∧ (0 ≤ s2 ∧ s2 ≤ C_star) ∧
      (0 ≤ s3 ∧ s3 ≤ C_star) ∧ (0 ≤ s4 ∧ s4 ≤ C_star) := by
  unfold nbrValues
  split_ifs
  exact ⟨hu _ _, hu _ _, hu _ _, hu _ _⟩

private lemma rb_gs_red_pass_box_invariance
    (G : ℕ) (C_star : ℝ)
    (u_m u_curr : Fin G → Fin G → ℝ)
    (c_ext dt_sub alpha : ℝ) (gamma kappa s_neg : Fin G → Fin G → ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 < alpha)
    (hgamma : ∀ i j, 0 ≤ gamma i j) (hkappa : ∀ i j, 0 ≤ kappa i j)
    (hsneg : ∀ i j, s_neg i j = 0)
    (hcext : 0 ≤ c_ext ∧ c_ext ≤ C_star)
    (hum : ∀ i j, 0 ≤ u_m i j ∧ u_m i j ≤ C_star)
    (huc : ∀ i j, 0 ≤ u_curr i j ∧ u_curr i j ≤ C_star)
    (hbnd : ∀ i j, ¬ isInterior G i j → u_curr i j = c_ext) :
    let u_red := rbGsRedPass G u_m u_curr c_ext dt_sub alpha gamma kappa s_neg
    (∀ i j, 0 ≤ u_red i j ∧ u_red i j ≤ C_star) ∧
      (∀ i j, ¬ isInterior G i j → u_red i j = c_ext) := by
  dsimp only
  constructor
  · intro i j
    unfold rbGsRedPass
    split_ifs with hr
    · have hnbr := nbrValues_box u_curr huc i j hr.1
      dsimp only at hnbr
      rw [hsneg i j]
      exact patankar_2d_node_box_invariance C_star (u_m i j) c_ext
        (nbrValues G u_curr i j).1 (nbrValues G u_curr i j).2.1
        (nbrValues G u_curr i j).2.2.1 (nbrValues G u_curr i j).2.2.2
        dt_sub alpha (gamma i j) (kappa i j)
        hdt halpha.le (hgamma i j) (hkappa i j)
        (hum i j) hcext hnbr.1 hnbr.2.1 hnbr.2.2.1 hnbr.2.2.2
    · exact huc i j
  · intro i j hnot
    unfold rbGsRedPass
    split_ifs with hr
    · exact absurd hr.1 hnot
    · exact hbnd i j hnot

private lemma rb_gs_black_pass_box_invariance
    (G : ℕ) (C_star : ℝ)
    (u_m u_red : Fin G → Fin G → ℝ)
    (c_ext dt_sub alpha : ℝ) (gamma kappa s_neg : Fin G → Fin G → ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 < alpha)
    (hgamma : ∀ i j, 0 ≤ gamma i j) (hkappa : ∀ i j, 0 ≤ kappa i j)
    (hsneg : ∀ i j, s_neg i j = 0)
    (hcext : 0 ≤ c_ext ∧ c_ext ≤ C_star)
    (hum : ∀ i j, 0 ≤ u_m i j ∧ u_m i j ≤ C_star)
    (hur : ∀ i j, 0 ≤ u_red i j ∧ u_red i j ≤ C_star)
    (hbnd : ∀ i j, ¬ isInterior G i j → u_red i j = c_ext) :
    let u_black := rbGsBlackPass G u_m u_red c_ext dt_sub alpha gamma kappa s_neg
    (∀ i j, 0 ≤ u_black i j ∧ u_black i j ≤ C_star) ∧
      (∀ i j, ¬ isInterior G i j → u_black i j = c_ext) := by
  dsimp only
  constructor
  · intro i j
    unfold rbGsBlackPass
    split_ifs with hb
    · have hnbr := nbrValues_box u_red hur i j hb.1
      dsimp only at hnbr
      rw [hsneg i j]
      exact patankar_2d_node_box_invariance C_star (u_m i j) c_ext
        (nbrValues G u_red i j).1 (nbrValues G u_red i j).2.1
        (nbrValues G u_red i j).2.2.1 (nbrValues G u_red i j).2.2.2
        dt_sub alpha (gamma i j) (kappa i j)
        hdt halpha.le (hgamma i j) (hkappa i j)
        (hum i j) hcext hnbr.1 hnbr.2.1 hnbr.2.2.1 hnbr.2.2.2
    · exact hur i j
  · intro i j hnot
    unfold rbGsBlackPass
    split_ifs with hb
    · exact absurd hb.1 hnot
    · exact hbnd i j hnot

private lemma rb_gs_sweep_box_invariance
    (G : ℕ) (C_star : ℝ)
    (u_m u_curr : Fin G → Fin G → ℝ)
    (c_ext dt_sub alpha : ℝ) (gamma kappa s_neg : Fin G → Fin G → ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 < alpha)
    (hgamma : ∀ i j, 0 ≤ gamma i j) (hkappa : ∀ i j, 0 ≤ kappa i j)
    (hsneg : ∀ i j, s_neg i j = 0)
    (hcext : 0 ≤ c_ext ∧ c_ext ≤ C_star)
    (hum : ∀ i j, 0 ≤ u_m i j ∧ u_m i j ≤ C_star)
    (huc : ∀ i j, 0 ≤ u_curr i j ∧ u_curr i j ≤ C_star)
    (hbnd : ∀ i j, ¬ isInterior G i j → u_curr i j = c_ext) :
    let u' := rbGsSweep G u_m u_curr c_ext dt_sub alpha gamma kappa s_neg
    (∀ i j, 0 ≤ u' i j ∧ u' i j ≤ C_star) ∧
      (∀ i j, ¬ isInterior G i j → u' i j = c_ext) := by
  have hred := rb_gs_red_pass_box_invariance G C_star u_m u_curr c_ext dt_sub alpha gamma kappa s_neg
    hdt halpha hgamma hkappa hsneg hcext hum huc hbnd
  exact rb_gs_black_pass_box_invariance G C_star u_m
    (rbGsRedPass G u_m u_curr c_ext dt_sub alpha gamma kappa s_neg)
    c_ext dt_sub alpha gamma kappa s_neg hdt halpha hgamma hkappa hsneg hcext hum hred.1 hred.2

private lemma rb_gs_sweeps_box_invariance
    (K_rb G : ℕ) (C_star : ℝ)
    (u_m u_curr : Fin G → Fin G → ℝ)
    (c_ext dt_sub alpha : ℝ) (gamma kappa s_neg : Fin G → Fin G → ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 < alpha)
    (hgamma : ∀ i j, 0 ≤ gamma i j) (hkappa : ∀ i j, 0 ≤ kappa i j)
    (hsneg : ∀ i j, s_neg i j = 0)
    (hcext : 0 ≤ c_ext ∧ c_ext ≤ C_star)
    (hum : ∀ i j, 0 ≤ u_m i j ∧ u_m i j ≤ C_star)
    (huc : ∀ i j, 0 ≤ u_curr i j ∧ u_curr i j ≤ C_star)
    (hbnd : ∀ i j, ¬ isInterior G i j → u_curr i j = c_ext) :
    let u' := rbGsSweeps K_rb G u_m u_curr c_ext dt_sub alpha gamma kappa s_neg
    (∀ i j, 0 ≤ u' i j ∧ u' i j ≤ C_star) ∧
      (∀ i j, ¬ isInterior G i j → u' i j = c_ext) := by
  induction K_rb generalizing u_curr with
  | zero => exact ⟨huc, hbnd⟩
  | succ k ih =>
      have hs := rb_gs_sweep_box_invariance G C_star u_m u_curr c_ext dt_sub alpha gamma kappa s_neg
        hdt halpha hgamma hkappa hsneg hcext hum huc hbnd
      exact ih (rbGsSweep G u_m u_curr c_ext dt_sub alpha gamma kappa s_neg) hs.1 hs.2

private lemma patankar_substeps_box_invariance
    (M_pde K_rb G : ℕ) (C_star : ℝ)
    (u_curr : Fin G → Fin G → ℝ)
    (c_ext dt_sub alpha : ℝ) (gamma kappa s_neg : Fin G → Fin G → ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 < alpha)
    (hgamma : ∀ i j, 0 ≤ gamma i j) (hkappa : ∀ i j, 0 ≤ kappa i j)
    (hsneg : ∀ i j, s_neg i j = 0)
    (hcext : 0 ≤ c_ext ∧ c_ext ≤ C_star)
    (huc : ∀ i j, 0 ≤ u_curr i j ∧ u_curr i j ≤ C_star)
    (hbnd : ∀ i j, ¬ isInterior G i j → u_curr i j = c_ext) :
    let u' := patankarSubsteps M_pde K_rb G u_curr c_ext dt_sub alpha gamma kappa s_neg
    (∀ i j, 0 ≤ u' i j ∧ u' i j ≤ C_star) ∧
      (∀ i j, ¬ isInterior G i j → u' i j = c_ext) := by
  induction M_pde generalizing u_curr with
  | zero => exact ⟨huc, hbnd⟩
  | succ m ih =>
      have hs := rb_gs_sweeps_box_invariance K_rb G C_star u_curr u_curr c_ext dt_sub alpha
        gamma kappa s_neg hdt halpha hgamma hkappa hsneg hcext huc huc hbnd
      exact ih (rbGsSweeps K_rb G u_curr u_curr c_ext dt_sub alpha gamma kappa s_neg) hs.1 hs.2

lemma patankar_multistep_box_invariance
    (M_pde K_rb G : ℕ) (C_star : ℝ)
    (u_init : Fin G → Fin G → ℝ)
    (c_ext dt_sub alpha : ℝ) (gamma kappa s_neg : Fin G → Fin G → ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 < alpha)
    (hgamma : ∀ i j, 0 ≤ gamma i j) (hkappa : ∀ i j, 0 ≤ kappa i j)
    (hsneg : ∀ i j, s_neg i j = 0)
    (hcext : 0 ≤ c_ext ∧ c_ext ≤ C_star)
    (hu0 : ∀ i j, 0 ≤ u_init i j ∧ u_init i j ≤ C_star) :
    let u_out := patankarMultistep M_pde K_rb G u_init c_ext dt_sub alpha gamma kappa s_neg
    (∀ i j, 0 ≤ u_out i j ∧ u_out i j ≤ C_star) ∧
      (∀ i j, ¬ isInterior G i j → u_out i j = c_ext) := by
  have hdir_box : ∀ i j,
      0 ≤ applyDirichlet G u_init c_ext i j ∧ applyDirichlet G u_init c_ext i j ≤ C_star := by
    intro i j
    unfold applyDirichlet
    split_ifs
    · exact hu0 i j
    · exact hcext
  have hdir_bnd : ∀ i j, ¬ isInterior G i j → applyDirichlet G u_init c_ext i j = c_ext := by
    intro i j hnot
    unfold applyDirichlet
    split_ifs
    rfl
  exact patankar_substeps_box_invariance M_pde K_rb G C_star
    (applyDirichlet G u_init c_ext) c_ext dt_sub alpha gamma kappa s_neg
    hdt halpha hgamma hkappa hsneg hcext hdir_box hdir_bnd

/-- Stage 1 box projection `clampBox L_box v = max (-L_box) (min v L_box)`. -/
def clampBox (L_box v : ℝ) : ℝ :=
  max (-L_box) (min v L_box)

lemma clampBox_abs_le {L_box : ℝ} (hL : 0 ≤ L_box) (v : ℝ) :
    |clampBox L_box v| ≤ L_box := by
  unfold clampBox
  rw [abs_le]
  exact ⟨le_max_left _ _, max_le (by linarith) (min_le_right _ _)⟩

/-- Stage 2 exact Exponential-Euler latent ODE step. -/
noncomputable def latentExpEulerStep (dt lam alpha z phi : ℝ) : ℝ :=
  Real.exp (-lam * dt) * z + ((1 - Real.exp (-lam * dt)) / lam) * alpha * phi

lemma latentExpEulerStep_abs_le
    {dt lam alpha B_z z phi : ℝ}
    (hdt : 0 < dt) (hlam : 0 < lam) (halpha : 0 ≤ alpha) (hBz : alpha / lam ≤ B_z)
    (hz : |z| ≤ B_z) (hphi : |phi| ≤ 1) :
    |latentExpEulerStep dt lam alpha z phi| ≤ B_z := by
  unfold latentExpEulerStep
  set r := Real.exp (-lam * dt)
  have hr_pos : 0 < r := Real.exp_pos (-lam * dt)
  have hr_lt1 : r < 1 := Real.exp_lt_one_iff.mpr (by nlinarith)
  have h1r_nonneg : 0 ≤ 1 - r := by linarith
  have hcoeff_eq : ((1 - r) / lam) * alpha = (1 - r) * (alpha / lam) := by
    field_simp [hlam.ne']
  have hcoeff_nonneg : 0 ≤ (1 - r) * (alpha / lam) :=
    mul_nonneg h1r_nonneg (div_nonneg halpha hlam.le)
  have h1 : |r * z + ((1 - r) / lam) * alpha * phi| ≤
      |r * z| + |((1 - r) / lam) * alpha * phi| := abs_add_le _ _
  have h2 : |r * z| = r * |z| := by rw [abs_mul, abs_of_pos hr_pos]
  have h3 : |((1 - r) / lam) * alpha * phi| ≤ (1 - r) * (alpha / lam) := by
    rw [hcoeff_eq, abs_mul, abs_of_nonneg hcoeff_nonneg]
    calc
      (1 - r) * (alpha / lam) * |phi| ≤ (1 - r) * (alpha / lam) * 1 := by
        gcongr
      _ = (1 - r) * (alpha / lam) := mul_one _
  have h4 : r * |z| ≤ r * B_z := mul_le_mul_of_nonneg_left hz hr_pos.le
  have h5 : (1 - r) * (alpha / lam) ≤ (1 - r) * B_z :=
    mul_le_mul_of_nonneg_left hBz h1r_nonneg
  linarith

/-- Unit interval clamp `max 0 (min x 1)`. -/
def clamp01 (x : ℝ) : ℝ :=
  max 0 (min x 1)

lemma clamp01_bounds (x : ℝ) : 0 ≤ clamp01 x ∧ clamp01 x ≤ 1 := by
  unfold clamp01
  exact ⟨le_max_left _ _, max_le (by norm_num) (min_le_right _ _)⟩

lemma clamp01_zero : clamp01 0 = 0 := by
  unfold clamp01
  norm_num

/-- Stage 4 clamped viable biomass update. -/
def biomassPre (dt r_prol r_death w : ℝ) : ℝ :=
  clamp01 (w + dt * (r_prol - r_death) * w)

/-- Stage 4 clamped necrotic debris update. -/
def debrisNext (dt eta_deb lambda_clr r_death w d : ℝ) : ℝ :=
  clamp01 (d + dt * (eta_deb * r_death * w - lambda_clr * d))

/-- Stage 5 symmetric mitosis biomass split. -/
noncomputable def mitosisWPost {N k : ℕ} (w_pre : Fin N → ℝ) (p v : Fin k → Fin N)
    (i : Fin N) : ℝ :=
  open Classical in
  if _hp_ex : ∃ j : Fin k, p j = i then w_pre i / 2
  else if hv_ex : ∃ j : Fin k, v j = i then w_pre (p (Classical.choose hv_ex)) / 2
  else w_pre i

/-- Stage 5 mitosis vacant-slot debris reset. -/
noncomputable def mitosisDPost {N k : ℕ} (d_pre : Fin N → ℝ) (v : Fin k → Fin N)
    (i : Fin N) : ℝ :=
  open Classical in
  if ∃ j : Fin k, v j = i then 0 else d_pre i

/-- Stage 5 mitosis latent-state clone. -/
noncomputable def mitosisZPost {N k dz : ℕ} (z_pre : Fin N → Fin dz → ℝ) (p v : Fin k → Fin N)
    (i : Fin N) : Fin dz → ℝ :=
  open Classical in
  if hv_ex : ∃ j : Fin k, v j = i then z_pre (p (Classical.choose hv_ex)) else z_pre i

/-- Stage 5 mitosis daughter position placement with box projection. -/
noncomputable def mitosisXPost {N k : ℕ} (L_box : ℝ) (x_proj : Fin N → Fin 2 → ℝ)
    (p v : Fin k → Fin N) (offset : Fin k → Fin 2 → ℝ) (i : Fin N) (a : Fin 2) : ℝ :=
  open Classical in
  if hv_ex : ∃ j : Fin k, v j = i then
    clampBox L_box (x_proj (p (Classical.choose hv_ex)) a + offset (Classical.choose hv_ex) a)
  else
    x_proj i a

private lemma mitosisWPost_parent {N k : ℕ} (w_pre : Fin N → ℝ) (p v : Fin k → Fin N) (j : Fin k) :
    mitosisWPost w_pre p v (p j) = w_pre (p j) / 2 := by
  classical
  unfold mitosisWPost
  split_ifs with hp_ex _hv_ex
  · rfl
  · exact absurd ⟨j, rfl⟩ hp_ex
  · exact absurd ⟨j, rfl⟩ hp_ex

private lemma mitosisWPost_vacant {N k : ℕ} (w_pre : Fin N → ℝ) (p v : Fin k → Fin N)
    (hv : Function.Injective v) (hpv : ∀ i j, p i ≠ v j) (j : Fin k) :
    mitosisWPost w_pre p v (v j) = w_pre (p j) / 2 := by
  classical
  unfold mitosisWPost
  split_ifs with hp_ex hv_ex
  · obtain ⟨i, hi⟩ := hp_ex
    exact absurd hi (hpv i j)
  · rw [hv (Classical.choose_spec hv_ex)]
  · exact absurd ⟨j, rfl⟩ hv_ex

private lemma mitosisXPost_vacant {N k : ℕ} (L_box : ℝ) (x_proj : Fin N → Fin 2 → ℝ)
    (p v : Fin k → Fin N) (offset : Fin k → Fin 2 → ℝ)
    (hv : Function.Injective v) (j : Fin k) (a : Fin 2) :
    mitosisXPost L_box x_proj p v offset (v j) a = clampBox L_box (x_proj (p j) a + offset j a) := by
  classical
  unfold mitosisXPost
  split_ifs with hv_ex
  · rw [hv (Classical.choose_spec hv_ex)]
  · exact absurd ⟨j, rfl⟩ hv_ex

/-- Coupled 2D multicellular tissue state (`N` cells, `G × G` PDE grids, `dz`-dim latent state). -/
structure CoupledTissueState (N G dz : ℕ) where
  x : Fin N → Fin 2 → ℝ
  z : Fin N → Fin dz → ℝ
  w : Fin N → ℝ
  d : Fin N → ℝ
  c : Fin G → Fin G → ℝ
  p : Fin G → Fin G → ℝ

/-- Compact invariant set predicate for `CoupledTissueState`. -/
def StateInvariant {N G dz : ℕ} (L_box B_z C_star : ℝ)
    (s : CoupledTissueState N G dz) : Prop :=
  (∀ i : Fin N, ∀ a : Fin 2, |s.x i a| ≤ L_box) ∧
  (∀ i : Fin N, ∀ m : Fin dz, |s.z i m| ≤ B_z) ∧
  (∀ i : Fin N, 0 ≤ s.w i ∧ s.w i ≤ 1) ∧
  (∀ i : Fin N, 0 ≤ s.d i ∧ s.d i ≤ 1) ∧
  (∀ g1 g2 : Fin G, 0 ≤ s.c g1 g2 ∧ s.c g1 g2 ≤ C_star) ∧
  (∀ g1 g2 : Fin G, 0 ≤ s.p g1 g2 ∧ s.p g1 g2 ≤ C_star)

/-- Per-macro-step inputs and coupling parameters for `coupledMacroStep`. -/
structure StepInput (N G dz : ℕ) where
  dt         : ℝ
  lam        : ℝ
  alpha      : ℝ
  x_raw      : Fin N → Fin 2 → ℝ
  phi        : Fin N → Fin dz → ℝ
  logits     : Fin N → Fin 4 → ℝ
  cicW       : Fin G → Fin G → Fin N → ℝ
  c_cell     : Fin N → ℝ
  K_m        : ℝ
  kappa_bg   : Fin G → Fin G → ℝ
  gamma_c    : Fin G → Fin G → ℝ
  gamma_p    : Fin G → Fin G → ℝ
  kappa_p    : Fin G → Fin G → ℝ
  lambda_p   : ℝ
  c_ext      : ℝ
  p_ext      : ℝ
  M_pde      : ℕ
  K_rb       : ℕ
  dt_sub     : ℝ
  alpha_c    : ℝ
  eta_deb    : ℝ
  lambda_clr : ℝ
  k          : ℕ
  p_idx      : Fin k → Fin N
  v_idx      : Fin k → Fin N
  offset     : Fin k → Fin 2 → ℝ

/-- Validity hypotheses ensuring a well-posed, physiologically locked macro-step. -/
def StepInputValid {N G dz : ℕ} (_L_box B_z C_star : ℝ)
    (inp : StepInput N G dz) (s : CoupledTissueState N G dz) : Prop :=
  0 < inp.dt ∧
  0 < inp.lam ∧
  0 ≤ inp.alpha ∧
  inp.alpha / inp.lam ≤ B_z ∧
  (∀ i : Fin N, ∀ m : Fin dz, |inp.phi i m| ≤ 1) ∧
  0 < inp.K_m ∧
  (∀ g1 g2 : Fin G, ∀ i : Fin N, 0 ≤ inp.cicW g1 g2 i) ∧
  (∀ i : Fin N, 0 ≤ inp.c_cell i) ∧
  (∀ g1 g2 : Fin G, 0 ≤ inp.kappa_bg g1 g2) ∧
  (∀ g1 g2 : Fin G, 0 ≤ inp.gamma_c g1 g2 ∧ 0 ≤ inp.gamma_p g1 g2 ∧ 0 ≤ inp.kappa_p g1 g2) ∧
  0 ≤ inp.lambda_p ∧
  (0 ≤ inp.c_ext ∧ inp.c_ext ≤ C_star) ∧
  (0 ≤ inp.p_ext ∧ inp.p_ext ≤ C_star) ∧
  0 < inp.dt_sub ∧
  0 < inp.alpha_c ∧
  Function.Injective inp.p_idx ∧
  Function.Injective inp.v_idx ∧
  (∀ i j : Fin inp.k, inp.p_idx i ≠ inp.v_idx j) ∧
  (∀ j : Fin inp.k, s.w (inp.v_idx j) = 0 ∧ s.d (inp.v_idx j) = 0)

/-- Composite 5-stage macro-step combining:
1. Spatial box projection (`clampBox`),
2. Exact Exponential-Euler latent update (`latentExpEulerStep`),
3. Physics-locked readout (`m3LockedReadout`) + cell-coupled Patankar-IMEX PDE (`patankarMultistep`),
4. Clamped biomass & debris update (`biomassPre`, `debrisNext`),
5. Symmetric mitosis (`mitosisWPost`, `mitosisDPost`, `mitosisZPost`, `mitosisXPost`). -/
noncomputable def coupledMacroStep {N G dz : ℕ} (L_box : ℝ)
    (s : CoupledTissueState N G dz) (inp : StepInput N G dz) :
    CoupledTissueState N G dz :=
  let x_proj : Fin N → Fin 2 → ℝ := fun i a => clampBox L_box (inp.x_raw i a)
  let z_mid : Fin N → Fin dz → ℝ := fun i m =>
    latentExpEulerStep inp.dt inp.lam inp.alpha (s.z i m) (inp.phi i m)
  let phenos : Fin N → M3Phenotype := fun i => m3LockedReadout (inp.logits i)
  let s_c_neg : Fin G → Fin G → ℝ := fun g1 g2 =>
    nodeNegativeSource phenos (inp.cicW g1 g2) s.w inp.c_cell inp.K_m
  let kappa_c : Fin G → Fin G → ℝ := fun g1 g2 =>
    inp.kappa_bg g1 g2 + nodePositiveSink phenos (inp.cicW g1 g2) s.w inp.c_cell inp.K_m
  let c_next := patankarMultistep inp.M_pde inp.K_rb G s.c inp.c_ext inp.dt_sub inp.alpha_c
    inp.gamma_c kappa_c s_c_neg
  let kappa_p_eff : Fin G → Fin G → ℝ := fun g1 g2 => inp.kappa_p g1 g2 + inp.lambda_p
  let p_next := patankarMultistep inp.M_pde inp.K_rb G s.p inp.p_ext inp.dt_sub inp.alpha_c
    inp.gamma_p kappa_p_eff (fun _ _ => 0)
  let w_pre : Fin N → ℝ := fun i =>
    biomassPre inp.dt (phenos i).r_prol (phenos i).r_death (s.w i)
  let d_pre : Fin N → ℝ := fun i =>
    debrisNext inp.dt inp.eta_deb inp.lambda_clr (phenos i).r_death (s.w i) (s.d i)
  { x := mitosisXPost L_box x_proj inp.p_idx inp.v_idx inp.offset
    z := mitosisZPost z_mid inp.p_idx inp.v_idx
    w := mitosisWPost w_pre inp.p_idx inp.v_idx
    d := mitosisDPost d_pre inp.v_idx
    c := c_next
    p := p_next }

/-- Discrete-time coupled tissue trajectory over horizon `t : ℕ`. -/
noncomputable def coupledTrajectory {N G dz : ℕ} (L_box : ℝ)
    (s0 : CoupledTissueState N G dz) (inputs : ℕ → StepInput N G dz) :
    ℕ → CoupledTissueState N G dz
  | 0 => s0
  | t + 1 => coupledMacroStep L_box (coupledTrajectory L_box s0 inputs t) (inputs t)

lemma coupledMacroStep_preserves_invariant
    {N G dz : ℕ} (L_box B_z C_star : ℝ)
    (hL : 0 ≤ L_box)
    (s : CoupledTissueState N G dz) (inp : StepInput N G dz)
    (hs : StateInvariant L_box B_z C_star s)
    (hinp : StepInputValid L_box B_z C_star inp s) :
    StateInvariant L_box B_z C_star (coupledMacroStep L_box s inp) := by
  classical
  rcases hs with ⟨hsx, hsz, hsw, hsd, hsc, hsp⟩
  rcases hinp with ⟨hdt, hlam, halpha, hBz, hphi, hKm, hcic, hccell, hkbg, hgp_all,
    hlamp, hcext, hpext, hdtsub, halphac, _hp_inj, hv_inj, hpv, hvac⟩
  set x_proj : Fin N → Fin 2 → ℝ := fun i a => clampBox L_box (inp.x_raw i a)
  set z_mid : Fin N → Fin dz → ℝ := fun i m =>
    latentExpEulerStep inp.dt inp.lam inp.alpha (s.z i m) (inp.phi i m)
  set phenos : Fin N → M3Phenotype := fun i => m3LockedReadout (inp.logits i)
  set s_c_neg : Fin G → Fin G → ℝ := fun g1 g2 =>
    nodeNegativeSource phenos (inp.cicW g1 g2) s.w inp.c_cell inp.K_m
  set kappa_c : Fin G → Fin G → ℝ := fun g1 g2 =>
    inp.kappa_bg g1 g2 + nodePositiveSink phenos (inp.cicW g1 g2) s.w inp.c_cell inp.K_m
  set w_pre : Fin N → ℝ := fun i =>
    biomassPre inp.dt (phenos i).r_prol (phenos i).r_death (s.w i)
  set d_pre : Fin N → ℝ := fun i =>
    debrisNext inp.dt inp.eta_deb inp.lambda_clr (phenos i).r_death (s.w i) (s.d i)
  have hx_proj : ∀ i a, |x_proj i a| ≤ L_box := fun i a => clampBox_abs_le hL (inp.x_raw i a)
  have hz_mid : ∀ i m, |z_mid i m| ≤ B_z := fun i m =>
    latentExpEulerStep_abs_le hdt hlam halpha hBz (hsz i m) (hphi i m)
  have hpheno_bounds : ∀ i, 0 ≤ (phenos i).V_max := fun i =>
    (m3LockedReadout_bounds (inp.logits i)).1
  have hs_c_neg_zero : ∀ g1 g2, s_c_neg g1 g2 = 0 := fun g1 g2 =>
    nodeNegativeSource_eq_zero_of_nonneg phenos hpheno_bounds (inp.cicW g1 g2) s.w inp.c_cell inp.K_m
  have hkappa_c_nonneg : ∀ g1 g2, 0 ≤ kappa_c g1 g2 := by
    intro g1 g2
    have h1 : 0 ≤ inp.kappa_bg g1 g2 := hkbg g1 g2
    have h2 : 0 ≤ nodePositiveSink phenos (inp.cicW g1 g2) s.w inp.c_cell inp.K_m :=
      nodePositiveSink_nonneg phenos (inp.cicW g1 g2) s.w inp.c_cell inp.K_m
        (hcic g1 g2) (fun i => (hsw i).1) hccell hKm
    exact add_nonneg h1 h2
  have hc_next : ∀ g1 g2,
      0 ≤ (coupledMacroStep L_box s inp).c g1 g2 ∧
        (coupledMacroStep L_box s inp).c g1 g2 ≤ C_star := by
    have hpat := patankar_multistep_box_invariance inp.M_pde inp.K_rb G C_star s.c
      inp.c_ext inp.dt_sub inp.alpha_c inp.gamma_c kappa_c s_c_neg
      hdtsub halphac (fun g1 g2 => (hgp_all g1 g2).1) hkappa_c_nonneg
      hs_c_neg_zero hcext hsc
    exact hpat.1
  have hp_next : ∀ g1 g2,
      0 ≤ (coupledMacroStep L_box s inp).p g1 g2 ∧
        (coupledMacroStep L_box s inp).p g1 g2 ≤ C_star := by
    have hpat := patankar_multistep_box_invariance inp.M_pde inp.K_rb G C_star s.p
      inp.p_ext inp.dt_sub inp.alpha_c inp.gamma_p (fun g1 g2 => inp.kappa_p g1 g2 + inp.lambda_p)
      (fun _ _ => 0) hdtsub halphac (fun g1 g2 => (hgp_all g1 g2).2.1)
      (fun g1 g2 => add_nonneg (hgp_all g1 g2).2.2 hlamp) (fun _ _ => rfl) hpext hsp
    exact hpat.1
  have hw_pre_box : ∀ i, 0 ≤ w_pre i ∧ w_pre i ≤ 1 := fun i => clamp01_bounds _
  have hd_pre_box : ∀ i, 0 ≤ d_pre i ∧ d_pre i ≤ 1 := fun i => clamp01_bounds _
  have hx_post : ∀ i a, |(coupledMacroStep L_box s inp).x i a| ≤ L_box := by
    intro i a
    change |mitosisXPost L_box x_proj inp.p_idx inp.v_idx inp.offset i a| ≤ L_box
    unfold mitosisXPost
    split_ifs
    · exact clampBox_abs_le hL _
    · exact hx_proj i a
  have hz_post : ∀ i m, |(coupledMacroStep L_box s inp).z i m| ≤ B_z := by
    intro i m
    change |mitosisZPost z_mid inp.p_idx inp.v_idx i m| ≤ B_z
    unfold mitosisZPost
    split_ifs
    · exact hz_mid _ m
    · exact hz_mid i m
  have hw_post : ∀ i, 0 ≤ (coupledMacroStep L_box s inp).w i ∧ (coupledMacroStep L_box s inp).w i ≤ 1 := by
    intro i
    change 0 ≤ mitosisWPost w_pre inp.p_idx inp.v_idx i ∧ mitosisWPost w_pre inp.p_idx inp.v_idx i ≤ 1
    unfold mitosisWPost
    split_ifs
    · obtain ⟨h0, h1⟩ := hw_pre_box i
      exact ⟨by linarith, by linarith⟩
    · obtain ⟨h0, h1⟩ := hw_pre_box (inp.p_idx _)
      exact ⟨by linarith, by linarith⟩
    · exact hw_pre_box i
  have hd_post : ∀ i, 0 ≤ (coupledMacroStep L_box s inp).d i ∧ (coupledMacroStep L_box s inp).d i ≤ 1 := by
    intro i
    change 0 ≤ mitosisDPost d_pre inp.v_idx i ∧ mitosisDPost d_pre inp.v_idx i ≤ 1
    unfold mitosisDPost
    split_ifs
    · exact ⟨le_rfl, zero_le_one⟩
    · exact hd_pre_box i
  exact ⟨hx_post, hz_post, hw_post, hd_post, hc_next, hp_next⟩

/-- **Theorem (`coupled_tissue_all_time_invariance`)**:
By induction on `T : ℕ`, starting from any valid `CoupledTissueState`, the entire coupled
5-stage tissue trajectory stays inside the compact invariant set `StateInvariant L_box B_z C_star`
for all `T : ℕ`. -/
theorem coupled_tissue_all_time_invariance
    {N G dz : ℕ} (L_box B_z C_star : ℝ)
    (hL : 0 ≤ L_box)
    (s0 : CoupledTissueState N G dz) (inputs : ℕ → StepInput N G dz)
    (hs0 : StateInvariant L_box B_z C_star s0)
    (hvalid : ∀ t : ℕ, StepInputValid L_box B_z C_star (inputs t) (coupledTrajectory L_box s0 inputs t)) :
    ∀ T : ℕ, StateInvariant L_box B_z C_star (coupledTrajectory L_box s0 inputs T) := by
  intro T
  induction T with
  | zero => exact hs0
  | succ t ih =>
      exact coupledMacroStep_preserves_invariant L_box B_z C_star hL
        (coupledTrajectory L_box s0 inputs t) (inputs t) ih (hvalid t)

/-- Concrete initial tissue state (`N = 2, G = 3, dz = 1`) for non-vacuity active mitosis witness. -/
noncomputable def witnessState0 : CoupledTissueState 2 3 1 :=
  { x := fun _ _ => 0
    z := fun _ _ => 0
    w := fun i => if i = 0 then (1 / 2 : ℝ) else 0
    d := fun _ => 0
    c := fun _ _ => (1 / 2 : ℝ)
    p := fun _ _ => 0 }

/-- Concrete `k = 1` mitosis step input (`p_idx 0 = 0`, `v_idx 0 = 1`) for non-vacuity witness. -/
noncomputable def witnessInput0 : StepInput 2 3 1 :=
  { dt := 1 / 2
    lam := 1
    alpha := 1
    x_raw := fun _ _ => 0
    phi := fun _ _ => 0
    logits := fun _ _ => 0
    cicW := fun _ _ _ => 1
    c_cell := fun _ => 1 / 2
    K_m := 1 / 5
    kappa_bg := fun _ _ => 0
    gamma_c := fun _ _ => 1
    gamma_p := fun _ _ => 1
    kappa_p := fun _ _ => 0
    lambda_p := 1 / 20
    c_ext := 1
    p_ext := 0
    M_pde := 1
    K_rb := 1
    dt_sub := 1 / 4
    alpha_c := 1 / 4
    eta_deb := 17 / 20
    lambda_clr := 1 / 50
    k := 1
    p_idx := fun _ => 0
    v_idx := fun _ => 1
    offset := fun _ _ => 1 / 100 }

/-- **Theorem (`coupled_tissue_active_mitosis_witness`)**:
Non-vacuity certificate with `N = 2 ≥ 2` and `k = 1 ≥ 1` active mitosis: both `StateInvariant`
and `StepInputValid` hold on the concrete witness `(witnessState0, witnessInput0)`, the macro-step
preserves `StateInvariant`, cell `0` splits symmetrically onto parent `0` and vacant daughter `1`
with strictly positive biomass (`w_pre 0 / 2 ≥ 3 / 20 > 0`), and daughter `1` receives the
mitotic spatial offset inside the box. -/
theorem coupled_tissue_active_mitosis_witness :
    let s0 := witnessState0
    let inp := witnessInput0
    let s1 := coupledMacroStep 1 s0 inp
    let p0 := m3LockedReadout (inp.logits 0)
    let w_pre0 := biomassPre inp.dt p0.r_prol p0.r_death (s0.w 0)
    StateInvariant 1 1 1 s0 ∧
    StepInputValid 1 1 1 inp s0 ∧
    StateInvariant 1 1 1 s1 ∧
    s1.w 0 = w_pre0 / 2 ∧
    s1.w 1 = w_pre0 / 2 ∧
    0 < s1.w 0 ∧
    0 < s1.w 1 ∧
    s1.w 0 + s1.w 1 = w_pre0 ∧
    s1.x 1 0 = 1 / 100 ∧
    s1.x 1 1 = 1 / 100 := by
  intro s0 inp s1 p0 w_pre0
  have hs0 : StateInvariant 1 1 1 s0 := by
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro _ _; simp [s0, witnessState0]
    · intro _ _; simp [s0, witnessState0]
    · intro i
      fin_cases i <;> simp [s0, witnessState0]; norm_num
    · intro _; simp [s0, witnessState0]
    · intro _ _; simp [s0, witnessState0]; norm_num
    · intro _ _; simp [s0, witnessState0]
  have hinp : StepInputValid 1 1 1 inp s0 := by
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · dsimp [inp, witnessInput0]; norm_num
    · dsimp [inp, witnessInput0]; norm_num
    · dsimp [inp, witnessInput0]; norm_num
    · dsimp [inp, witnessInput0]; norm_num
    · intro _ _; dsimp [inp, witnessInput0]; norm_num
    · dsimp [inp, witnessInput0]; norm_num
    · intro _ _ _; dsimp [inp, witnessInput0]; norm_num
    · intro _; dsimp [inp, witnessInput0]; norm_num
    · intro _ _; dsimp [inp, witnessInput0]; norm_num
    · intro _ _; dsimp [inp, witnessInput0]; norm_num
    · dsimp [inp, witnessInput0]; norm_num
    · dsimp [inp, witnessInput0]; norm_num
    · dsimp [inp, witnessInput0]; norm_num
    · dsimp [inp, witnessInput0]; norm_num
    · dsimp [inp, witnessInput0]; norm_num
    · intro a b _; fin_cases a; fin_cases b; rfl
    · intro a b _; fin_cases a; fin_cases b; rfl
    · intro i j; dsimp [inp, witnessInput0]; decide
    · intro j
      have hv : inp.v_idx j = 1 := rfl
      rw [hv]
      simp [s0, witnessState0]
  have hs1 : StateInvariant 1 1 1 s1 :=
    coupledMacroStep_preserves_invariant 1 1 1 (by norm_num) s0 inp hs0 hinp
  let k0 : Fin inp.k := ⟨0, by dsimp [inp, witnessInput0]; decide⟩
  have hw0 : s1.w 0 = w_pre0 / 2 := by
    change mitosisWPost
        (fun i => biomassPre inp.dt (m3LockedReadout (inp.logits i)).r_prol
          (m3LockedReadout (inp.logits i)).r_death (s0.w i))
        inp.p_idx inp.v_idx 0 = w_pre0 / 2
    have hp0_eq : (0 : Fin 2) = inp.p_idx k0 := rfl
    rw [hp0_eq, mitosisWPost_parent]
    rfl
  have hw1 : s1.w 1 = w_pre0 / 2 := by
    change mitosisWPost
        (fun i => biomassPre inp.dt (m3LockedReadout (inp.logits i)).r_prol
          (m3LockedReadout (inp.logits i)).r_death (s0.w i))
        inp.p_idx inp.v_idx 1 = w_pre0 / 2
    have hv_inj : Function.Injective inp.v_idx := hinp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    have hpv : ∀ i j, inp.p_idx i ≠ inp.v_idx j := hinp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    have hv0_eq : (1 : Fin 2) = inp.v_idx k0 := rfl
    rw [hv0_eq, mitosisWPost_vacant _ _ _ hv_inj hpv k0]
    rfl
  have hw_pre_pos : 0 < w_pre0 := by
    have hb := m3LockedReadout_bounds (inp.logits 0)
    have hrp : 0 ≤ p0.r_prol := hb.2.2.1
    have hrd : p0.r_death ≤ r_death_cap := hb.2.2.2.2.2.1
    have hcap : r_death_cap = 8 / 10 := rfl
    have hdt_val : inp.dt = 1 / 2 := rfl
    have hw0_val : s0.w 0 = 1 / 2 := by simp [s0, witnessState0]
    have harg_ge : 3 / 10 ≤ s0.w 0 + inp.dt * (p0.r_prol - p0.r_death) * s0.w 0 := by
      rw [hdt_val, hw0_val]
      linarith
    have harg_le_or_gt : min (s0.w 0 + inp.dt * (p0.r_prol - p0.r_death) * s0.w 0) 1 ≥ 3 / 10 :=
      le_min harg_ge (by norm_num)
    have hcl_ge : 3 / 10 ≤ w_pre0 := by
      dsimp [w_pre0, biomassPre, clamp01]
      exact le_trans harg_le_or_gt (le_max_right _ _)
    linarith
  have hw0_pos : 0 < s1.w 0 := by rw [hw0]; linarith
  have hw1_pos : 0 < s1.w 1 := by rw [hw1]; linarith
  have hsum : s1.w 0 + s1.w 1 = w_pre0 := by rw [hw0, hw1]; ring
  have hx10 : s1.x 1 0 = 1 / 100 := by
    have hv_inj : Function.Injective inp.v_idx := hinp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    have hv0_eq : (1 : Fin 2) = inp.v_idx k0 := rfl
    change mitosisXPost 1 (fun i a => clampBox 1 (inp.x_raw i a))
      inp.p_idx inp.v_idx inp.offset 1 0 = 1 / 100
    rw [hv0_eq, mitosisXPost_vacant 1 _ inp.p_idx inp.v_idx inp.offset hv_inj k0 0]
    dsimp [k0, inp, witnessInput0, clampBox]
    norm_num
  have hx11 : s1.x 1 1 = 1 / 100 := by
    have hv_inj : Function.Injective inp.v_idx := hinp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    change mitosisXPost 1 (fun i a => clampBox 1 (inp.x_raw i a))
      inp.p_idx inp.v_idx inp.offset (inp.v_idx k0) 1 = 1 / 100
    rw [mitosisXPost_vacant 1 _ inp.p_idx inp.v_idx inp.offset hv_inj k0 1]
    dsimp [k0, inp, witnessInput0, clampBox]
    norm_num
  exact ⟨hs0, hinp, hs1, hw0, hw1, hw0_pos, hw1_pos, hsum, hx10, hx11⟩

end Group1CoupledInvariance

/-! ## Group 2: 2D Disk vs 3D Spheroid Diffusive Transport Scaling -/

section Group2DiffusiveScaling

/-- 2D circular disk perimeter-to-area ratio `(2πR)/(πR²)`. -/
noncomputable def svRatio2D (R : ℝ) : ℝ :=
  (2 * Real.pi * R) / (Real.pi * R ^ 2)

/-- 3D spherical surface-to-volume ratio `(4πR²)/((4/3)πR³)`. -/
noncomputable def svRatio3D (R : ℝ) : ℝ :=
  (4 * Real.pi * R ^ 2) / ((4 / 3 : ℝ) * Real.pi * R ^ 3)

/-- **Theorem (`surface_to_volume_3d_gt_2d`)**:
For any positive radius `R > 0`, `svRatio2D R = 2 / R`, `svRatio3D R = 3 / R`,
their exact ratio is `3 / 2`, and `svRatio2D R < svRatio3D R`. -/
theorem surface_to_volume_3d_gt_2d (R : ℝ) (hR : 0 < R) :
    svRatio2D R = 2 / R ∧
    svRatio3D R = 3 / R ∧
    svRatio3D R / svRatio2D R = 3 / 2 ∧
    svRatio2D R < svRatio3D R := by
  have hpi : Real.pi ≠ 0 := Real.pi_pos.ne'
  have hRne : R ≠ 0 := hR.ne'
  have h2d : svRatio2D R = 2 / R := by
    unfold svRatio2D
    field_simp [hpi, hRne]
  have h3d : svRatio3D R = 3 / R := by
    unfold svRatio3D
    field_simp [hpi, hRne]
  have hratio : svRatio3D R / svRatio2D R = 3 / 2 := by
    rw [h2d, h3d]
    field_simp [hRne]
  have hlt : svRatio2D R < svRatio3D R := by
    rw [h2d, h3d]
    exact div_lt_div_of_pos_right (by norm_num) hR
  exact ⟨h2d, h3d, hratio, hlt⟩

/-- Steady-state constant-uptake 2D radial concentration profile `c_ext - (V/(4D))(R² - r²)`. -/
noncomputable def c2D (c_ext V D R r : ℝ) : ℝ :=
  c_ext - (V / (4 * D)) * (R ^ 2 - r ^ 2)

/-- Steady-state constant-uptake 3D radial concentration profile `c_ext - (V/(6D))(R² - r²)`. -/
noncomputable def c3D (c_ext V D R r : ℝ) : ℝ :=
  c_ext - (V / (6 * D)) * (R ^ 2 - r ^ 2)

private lemma hasDerivAt_radialQuad (c_ext C R r : ℝ) :
    HasDerivAt (fun x => c_ext - C * (R ^ 2 - x ^ 2)) (2 * C * r) r := by
  have hsq : HasDerivAt (fun x : ℝ => x ^ 2) (2 * r) r := by
    simpa using (hasDerivAt_pow 2 r)
  have hsub : HasDerivAt (fun x : ℝ => R ^ 2 - x ^ 2) (0 - 2 * r) r :=
    (hasDerivAt_const r (R ^ 2)).sub hsq
  have hmul : HasDerivAt (fun x : ℝ => C * (R ^ 2 - x ^ 2)) (C * (0 - 2 * r)) r :=
    hsub.const_mul C
  have hfull : HasDerivAt (fun x : ℝ => c_ext - C * (R ^ 2 - x ^ 2)) (0 - C * (0 - 2 * r)) r :=
    (hasDerivAt_const r c_ext).sub hmul
  exact hfull.congr_deriv (by ring)

/-- **Theorem (`radial_diffusion_2d_3d_profiles`)**:
Verifies boundary conditions, central concentrations, origin zero-flux symmetry (`HasDerivAt ... 0 0`),
exact 2D polar and 3D spherical radial Laplacian PDE identities via `HasDerivAt`, and strict interior
comparison `c2D < c3D`. -/
theorem radial_diffusion_2d_3d_profiles
    (c_ext V D R r : ℝ) (hD : 0 < D) :
    c2D c_ext V D R R = c_ext ∧
    c3D c_ext V D R R = c_ext ∧
    c2D c_ext V D R 0 = c_ext - V * R ^ 2 / (4 * D) ∧
    c3D c_ext V D R 0 = c_ext - V * R ^ 2 / (6 * D) ∧
    HasDerivAt (c2D c_ext V D R) 0 0 ∧
    HasDerivAt (c3D c_ext V D R) 0 0 ∧
    HasDerivAt (c2D c_ext V D R) ((V / (2 * D)) * r) r ∧
    HasDerivAt (fun x => x * ((V / (2 * D)) * x)) (V / D * r) r ∧
    (r ≠ 0 → (V / D * r) / r = V / D) ∧
    HasDerivAt (c3D c_ext V D R) ((V / (3 * D)) * r) r ∧
    HasDerivAt (fun x => x ^ 2 * ((V / (3 * D)) * x)) (V / D * r ^ 2) r ∧
    (r ≠ 0 → (V / D * r ^ 2) / r ^ 2 = V / D) ∧
    (0 < V → 0 ≤ r → r < R → c2D c_ext V D R r < c3D c_ext V D R r) := by
  have hDne : D ≠ 0 := hD.ne'
  have hbc2 : c2D c_ext V D R R = c_ext := by
    unfold c2D; ring
  have hbc3 : c3D c_ext V D R R = c_ext := by
    unfold c3D; ring
  have h0_2 : c2D c_ext V D R 0 = c_ext - V * R ^ 2 / (4 * D) := by
    unfold c2D; ring
  have h0_3 : c3D c_ext V D R 0 = c_ext - V * R ^ 2 / (6 * D) := by
    unfold c3D; ring
  have hd2 : ∀ x : ℝ, HasDerivAt (c2D c_ext V D R) ((V / (2 * D)) * x) x := by
    intro x
    change HasDerivAt (fun y => c_ext - (V / (4 * D)) * (R ^ 2 - y ^ 2)) ((V / (2 * D)) * x) x
    exact (hasDerivAt_radialQuad c_ext (V / (4 * D)) R x).congr_deriv (by
      field_simp [hDne]; ring)
  have hd3 : ∀ x : ℝ, HasDerivAt (c3D c_ext V D R) ((V / (3 * D)) * x) x := by
    intro x
    change HasDerivAt (fun y => c_ext - (V / (6 * D)) * (R ^ 2 - y ^ 2)) ((V / (3 * D)) * x) x
    exact (hasDerivAt_radialQuad c_ext (V / (6 * D)) R x).congr_deriv (by
      field_simp [hDne]; ring)
  have hsym2 : HasDerivAt (c2D c_ext V D R) 0 0 := by
    simpa using hd2 0
  have hsym3 : HasDerivAt (c3D c_ext V D R) 0 0 := by
    simpa using hd3 0
  have hflux2 : HasDerivAt (fun x => x * ((V / (2 * D)) * x)) (V / D * r) r := by
    have hmul : HasDerivAt (fun x : ℝ => x * ((V / (2 * D)) * x))
        (1 * ((V / (2 * D)) * r) + r * ((V / (2 * D)) * 1)) r :=
      (hasDerivAt_id r).mul ((hasDerivAt_id r).const_mul (V / (2 * D)))
    exact hmul.congr_deriv (by field_simp [hDne]; ring)
  have hdiv2 : r ≠ 0 → (V / D * r) / r = V / D := by
    intro hr
    field_simp [hr, hDne]
  have hflux3 : HasDerivAt (fun x => x ^ 2 * ((V / (3 * D)) * x)) (V / D * r ^ 2) r := by
    have hsq : HasDerivAt (fun x : ℝ => x ^ 2) (2 * r) r := by
      simpa using (hasDerivAt_pow 2 r)
    have hlin : HasDerivAt (fun x : ℝ => (V / (3 * D)) * x) ((V / (3 * D)) * 1) r :=
      (hasDerivAt_id r).const_mul (V / (3 * D))
    have hmul : HasDerivAt (fun x : ℝ => x ^ 2 * ((V / (3 * D)) * x))
        (2 * r * ((V / (3 * D)) * r) + r ^ 2 * ((V / (3 * D)) * 1)) r :=
      hsq.mul hlin
    exact hmul.congr_deriv (by field_simp [hDne]; ring)
  have hdiv3 : r ≠ 0 → (V / D * r ^ 2) / r ^ 2 = V / D := by
    intro hr
    have hr2 : r ^ 2 ≠ 0 := pow_ne_zero 2 hr
    field_simp [hr2, hDne]
  have hcmp : 0 < V → 0 ≤ r → r < R → c2D c_ext V D R r < c3D c_ext V D R r := by
    intro hV hr0 hrR
    unfold c2D c3D
    have hR_pos : 0 < R := lt_of_le_of_lt hr0 hrR
    have hsq_pos : 0 < R ^ 2 - r ^ 2 := by
      have : r ^ 2 < R ^ 2 := by nlinarith
      linarith
    have hcoeff_lt : V / (6 * D) < V / (4 * D) := by
      apply div_lt_div_of_pos_left hV (by linarith) (by linarith)
    have hterm_lt : (V / (6 * D)) * (R ^ 2 - r ^ 2) < (V / (4 * D)) * (R ^ 2 - r ^ 2) :=
      mul_lt_mul_of_pos_right hcoeff_lt hsq_pos
    linarith
  exact ⟨hbc2, hbc3, h0_2, h0_3, hsym2, hsym3, hd2 r, hflux2, hdiv2, hd3 r, hflux3, hdiv3, hcmp⟩

/-- Squared critical necrotic-onset radius in 2D: `4 D c_ext / V`. -/
noncomputable def R_crit_2D_sq (c_ext V D : ℝ) : ℝ :=
  4 * D * c_ext / V

/-- Critical necrotic-onset radius in 2D: `√(4 D c_ext / V)`. -/
noncomputable def R_crit_2D (c_ext V D : ℝ) : ℝ :=
  Real.sqrt (R_crit_2D_sq c_ext V D)

/-- Squared critical necrotic-onset radius in 3D: `6 D c_ext / V`. -/
noncomputable def R_crit_3D_sq (c_ext V D : ℝ) : ℝ :=
  6 * D * c_ext / V

/-- Critical necrotic-onset radius in 3D: `√(6 D c_ext / V)`. -/
noncomputable def R_crit_3D (c_ext V D : ℝ) : ℝ :=
  Real.sqrt (R_crit_3D_sq c_ext V D)

/-- **Theorem (`necrotic_onset_radius_3d_vs_2d`)**:
Track 5 Hypothesis H1.1: At necrotic onset (`c(0) = 0`), `R_crit_3D^2 / R_crit_2D^2 = 3 / 2`,
so `R_crit_3D = √(3/2) * R_crit_2D` and `R_crit_2D < R_crit_3D` strictly. -/
theorem necrotic_onset_radius_3d_vs_2d
    (c_ext V D : ℝ) (hc : 0 < c_ext) (hV : 0 < V) (hD : 0 < D) :
    c2D c_ext V D (R_crit_2D c_ext V D) 0 = 0 ∧
    c3D c_ext V D (R_crit_3D c_ext V D) 0 = 0 ∧
    R_crit_3D_sq c_ext V D / R_crit_2D_sq c_ext V D = 3 / 2 ∧
    R_crit_3D c_ext V D = Real.sqrt (3 / 2) * R_crit_2D c_ext V D ∧
    R_crit_2D c_ext V D < R_crit_3D c_ext V D := by
  have h2sq_pos : 0 < R_crit_2D_sq c_ext V D := by
    unfold R_crit_2D_sq; positivity
  have h3sq_pos : 0 < R_crit_3D_sq c_ext V D := by
    unfold R_crit_3D_sq; positivity
  have hsq2 : R_crit_2D c_ext V D ^ 2 = R_crit_2D_sq c_ext V D :=
    Real.sq_sqrt h2sq_pos.le
  have hsq3 : R_crit_3D c_ext V D ^ 2 = R_crit_3D_sq c_ext V D :=
    Real.sq_sqrt h3sq_pos.le
  have h2d_zero : c2D c_ext V D (R_crit_2D c_ext V D) 0 = 0 := by
    unfold c2D
    rw [show (0 : ℝ) ^ 2 = 0 by norm_num, sub_zero, hsq2]
    unfold R_crit_2D_sq
    field_simp [hV.ne', hD.ne']
    ring
  have h3d_zero : c3D c_ext V D (R_crit_3D c_ext V D) 0 = 0 := by
    unfold c3D
    rw [show (0 : ℝ) ^ 2 = 0 by norm_num, sub_zero, hsq3]
    unfold R_crit_3D_sq
    field_simp [hV.ne', hD.ne']
    ring
  have hratio_sq : R_crit_3D_sq c_ext V D / R_crit_2D_sq c_ext V D = 3 / 2 := by
    unfold R_crit_3D_sq R_crit_2D_sq
    field_simp [hc.ne', hV.ne', hD.ne']
    ring
  have h3_eq_mul : R_crit_3D_sq c_ext V D = (3 / 2 : ℝ) * R_crit_2D_sq c_ext V D := by
    have := congrArg (fun x => x * R_crit_2D_sq c_ext V D) hratio_sq
    rw [div_mul_cancel₀ _ h2sq_pos.ne'] at this
    exact this
  have hrad_rel : R_crit_3D c_ext V D = Real.sqrt (3 / 2) * R_crit_2D c_ext V D := by
    unfold R_crit_3D R_crit_2D
    rw [h3_eq_mul, Real.sqrt_mul (by norm_num)]
  have hrad_lt : R_crit_2D c_ext V D < R_crit_3D c_ext V D := by
    have h2_pos : 0 < R_crit_2D c_ext V D := Real.sqrt_pos.mpr h2sq_pos
    have hsqrt_gt1 : (1 : ℝ) < Real.sqrt (3 / 2) := by
      apply Real.lt_sqrt_of_sq_lt
      norm_num
    rw [hrad_rel]
    calc
      R_crit_2D c_ext V D = 1 * R_crit_2D c_ext V D := (one_mul _).symm
      _ < Real.sqrt (3 / 2) * R_crit_2D c_ext V D := mul_lt_mul_of_pos_right hsqrt_gt1 h2_pos
  exact ⟨h2d_zero, h3d_zero, hratio_sq, hrad_rel, hrad_lt⟩

end Group2DiffusiveScaling

/-! ## Group 3: Morton-RLE vs Dense 3D Bin Memory & Multi-Rate Savings -/

section Group3MortonAndMultirate

def N_1e8 : ℕ := 100000000
def G_bin_1e8 : ℕ := 1688
def N_occ_1e8 : ℕ := 21437896

def denseBinBytes (G_bin : ℕ) : ℕ := 8 * G_bin ^ 3
def mortonRleBytes (N N_occ : ℕ) : ℕ := 16 * N_occ + 12 * N
def rtx4090VRAMBytes : ℕ := 24 * 1024 ^ 3

/-- **Theorem (`dense_bins_1e8_exceeds_24gb`)**:
At `N = 10^8` (`G_bin = 1,688`), dense 3D bin storage is `38,477,541,376` bytes (`> 38 GB`),
strictly exceeding the `24 GB` RTX 4090 VRAM limit. -/
theorem dense_bins_1e8_exceeds_24gb :
    denseBinBytes G_bin_1e8 = 38477541376 ∧
    38 * 10 ^ 9 < denseBinBytes G_bin_1e8 ∧
    rtx4090VRAMBytes < denseBinBytes G_bin_1e8 := by
  unfold denseBinBytes G_bin_1e8 rtx4090VRAMBytes
  norm_num

/-- **Theorem (`morton_rle_1e8_under_2gb`)**:
At `N = 10^8` (`N_occ = 21,437,896`), Morton-RLE storage is `1,543,006,336` bytes (`< 1.6 GB < 2 GB`). -/
theorem morton_rle_1e8_under_2gb :
    mortonRleBytes N_1e8 N_occ_1e8 = 1543006336 ∧
    mortonRleBytes N_1e8 N_occ_1e8 < 16 * 10 ^ 8 ∧
    mortonRleBytes N_1e8 N_occ_1e8 < 2 * 10 ^ 9 ∧
    mortonRleBytes N_1e8 N_occ_1e8 < 2 * 1024 ^ 3 := by
  unfold mortonRleBytes N_1e8 N_occ_1e8
  norm_num

/-- **Theorem (`morton_rle_compression_gt_24x`)**:
Morton-RLE achieves strictly greater than `24×` compression over dense 3D bins at `N = 10^8`. -/
theorem morton_rle_compression_gt_24x :
    24 * mortonRleBytes N_1e8 N_occ_1e8 < denseBinBytes G_bin_1e8 ∧
    (24 : ℝ) < (denseBinBytes G_bin_1e8 : ℝ) / (mortonRleBytes N_1e8 N_occ_1e8 : ℝ) := by
  have hnat : 24 * mortonRleBytes N_1e8 N_occ_1e8 < denseBinBytes G_bin_1e8 := by
    unfold mortonRleBytes denseBinBytes N_1e8 N_occ_1e8 G_bin_1e8
    norm_num
  have hm_pos : (0 : ℝ) < (mortonRleBytes N_1e8 N_occ_1e8 : ℝ) := by
    unfold mortonRleBytes N_1e8 N_occ_1e8
    norm_num
  have hreal : (24 : ℝ) * (mortonRleBytes N_1e8 N_occ_1e8 : ℝ) < (denseBinBytes G_bin_1e8 : ℝ) := by
    exact_mod_cast hnat
  exact ⟨hnat, (lt_div_iff₀ hm_pos).mpr hreal⟩

def lockstepWork (n_pde W_cell W_mech W_pde : ℝ) : ℝ :=
  n_pde * (W_cell + W_mech + W_pde)

def multirateWork (n_cell n_mech n_pde W_cell W_mech W_pde : ℝ) : ℝ :=
  n_cell * W_cell + n_mech * W_mech + n_pde * W_pde

-- Exact Track 4 §1(d) / `accounting.py` (`N = 10^6, G = 128, dim = 3, M_pde = 1`) FLOP constants
noncomputable def W_cell_flops : ℝ := 1921582912
noncomputable def W_mech_flops_dense : ℝ := 2889460131
noncomputable def W_pde_flops_k6 : ℝ := 343932928
noncomputable def W_pde_flops_k8 : ℝ := 452984832

-- Exact Track 4 §1(d) / `accounting.py` (`N = 10^6, G = 128, dim = 3, M_pde = 1`) DRAM byte constants
noncomputable def B_cell_dram : ℝ := 469554432
noncomputable def B_mech_dense_dram : ℝ := 682742528
noncomputable def B_mech_rle_dram : ℝ := 111430064
noncomputable def B_pde_untiled_k6 : ℝ := 268435456
noncomputable def B_pde_untiled_k8 : ℝ := 352321536
noncomputable def B_pde_tiled : ℝ := 83886080

/-- **Theorem (`multirate_strict_work_reduction`)**:
1. General symbolic identity and strict work/bandwidth reduction for any `n_cell < n_pde`,
   `n_mech < n_pde`, `0 < W_cell`, `0 < W_mech`.
2. Physiological Track 4 instantiations (`(4, 60, 1200)` with `K_rb=6` and `(4, 20, 720)` with
   `K_rb=8`) achieve strictly `> 9×` FLOP reduction and `> 9×` DRAM reduction (both under
   same-kernel tiled-dense comparison and Track 4 §1(d) untiled-lockstep vs tiled+RLE). -/
theorem multirate_strict_work_reduction :
    (∀ n_cell n_mech n_pde W_cell W_mech W_pde : ℝ,
      n_cell < n_pde → n_mech < n_pde → 0 < W_cell → 0 < W_mech → 0 ≤ W_pde →
      lockstepWork n_pde W_cell W_mech W_pde - multirateWork n_cell n_mech n_pde W_cell W_mech W_pde =
        (n_pde - n_cell) * W_cell + (n_pde - n_mech) * W_mech ∧
      multirateWork n_cell n_mech n_pde W_cell W_mech W_pde <
        lockstepWork n_pde W_cell W_mech W_pde) ∧
    (9 * multirateWork 4 60 1200 W_cell_flops W_mech_flops_dense W_pde_flops_k6 <
      lockstepWork 1200 W_cell_flops W_mech_flops_dense W_pde_flops_k6) ∧
    (9 * multirateWork 4 20 720 W_cell_flops W_mech_flops_dense W_pde_flops_k8 <
      lockstepWork 720 W_cell_flops W_mech_flops_dense W_pde_flops_k8) ∧
    (9 * multirateWork 4 60 1200 B_cell_dram B_mech_dense_dram B_pde_tiled <
      lockstepWork 1200 B_cell_dram B_mech_dense_dram B_pde_tiled) ∧
    (9 * multirateWork 4 20 720 B_cell_dram B_mech_dense_dram B_pde_tiled <
      lockstepWork 720 B_cell_dram B_mech_dense_dram B_pde_tiled) ∧
    (9 * multirateWork 4 60 1200 B_cell_dram B_mech_rle_dram B_pde_tiled <
      lockstepWork 1200 B_cell_dram B_mech_dense_dram B_pde_untiled_k6) ∧
    (9 * multirateWork 4 20 720 B_cell_dram B_mech_rle_dram B_pde_tiled <
      lockstepWork 720 B_cell_dram B_mech_dense_dram B_pde_untiled_k8) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro n_cell n_mech n_pde W_cell W_mech W_pde hc hm hWc hWm _
    have hid :
        lockstepWork n_pde W_cell W_mech W_pde - multirateWork n_cell n_mech n_pde W_cell W_mech W_pde =
          (n_pde - n_cell) * W_cell + (n_pde - n_mech) * W_mech := by
      unfold lockstepWork multirateWork
      ring
    have hdiff_pos : 0 < (n_pde - n_cell) * W_cell + (n_pde - n_mech) * W_mech := by
      have h1 : 0 < (n_pde - n_cell) * W_cell := mul_pos (sub_pos.mpr hc) hWc
      have h2 : 0 < (n_pde - n_mech) * W_mech := mul_pos (sub_pos.mpr hm) hWm
      linarith
    exact ⟨hid, by linarith⟩
  · unfold multirateWork lockstepWork W_cell_flops W_mech_flops_dense W_pde_flops_k6; norm_num
  · unfold multirateWork lockstepWork W_cell_flops W_mech_flops_dense W_pde_flops_k8; norm_num
  · unfold multirateWork lockstepWork B_cell_dram B_mech_dense_dram B_pde_tiled; norm_num
  · unfold multirateWork lockstepWork B_cell_dram B_mech_dense_dram B_pde_tiled; norm_num
  · unfold multirateWork lockstepWork B_cell_dram B_mech_rle_dram B_mech_dense_dram
      B_pde_tiled B_pde_untiled_k6; norm_num
  · unfold multirateWork lockstepWork B_cell_dram B_mech_rle_dram B_mech_dense_dram
      B_pde_tiled B_pde_untiled_k8; norm_num

end Group3MortonAndMultirate

/-! ## Group 4: Heterogeneous Multi-Cell-Type SRAM Residency & Phase 4 Modular Parameter Budget -/

section Group4SramAndModularBudget

def P_M3 : ℕ := 578
def fp32Bytes : ℕ := 4
def adaSMEM : ℕ := 128 * 1024

def filmTotalParams (K : ℕ) : ℕ := P_M3 + 56 * K
def loraR1TotalParams (K : ℕ) : ℕ := P_M3 + 88 * K

/-- **Theorem (`heterogeneous_50type_film_sram_resident`)**:
`M3` shared backbone (`578`) + `K = 50` FiLM LUT (`2,800`) requires `13,512 B` in FP32,
fitting strictly under `11%` of Ada `128 KB` SMEM. -/
theorem heterogeneous_50type_film_sram_resident :
    filmTotalParams 50 = 578 + 2800 ∧
    filmTotalParams 50 * fp32Bytes = 13512 ∧
    13512 < adaSMEM ∧
    13512 * 100 < 11 * adaSMEM := by
  unfold filmTotalParams P_M3 fp32Bytes adaSMEM
  norm_num

/-- **Theorem (`heterogeneous_lora_r1_sram_resident`)**:
`M3` shared backbone (`578`) + `K = 50` LoRA-Rank-1 (`4,400`) requires `19,912 B` in FP32,
fitting strictly inside Ada `128 KB` SMEM. -/
theorem heterogeneous_lora_r1_sram_resident :
    loraR1TotalParams 50 = 578 + 4400 ∧
    loraR1TotalParams 50 * fp32Bytes = 19912 ∧
    19912 < adaSMEM := by
  unfold loraR1TotalParams P_M3 fp32Bytes adaSMEM
  norm_num

/-- Exact parametric `TAN-Cell` parameter count matching `verify_track05_budgets.py`. -/
def analyticalTanParams
    (d_u d_z d_out n_heads d_v h_state h_ro k_types d_emb : ℕ)
    (film_state film_ro : Bool) (d_clone jux_channels extra_global : ℕ) : ℕ :=
  let d_c := n_heads * d_v
  let d_e := d_u + 2 * d_c + d_z
  let p_eps := d_u
  let p_attn := n_heads * ((d_z + d_u + 1) + (d_u + 1) + d_v * (d_u + 1)) + n_heads
  let p_ws := d_u * d_c
  let p_state := h_state * (d_e + 1) + d_z * (h_state + 1) + 2 * d_z
  let p_ro := h_ro * (d_z + d_u + 1) + d_out * (h_ro + 1)
  let p_emb := if 1 < k_types && 0 < d_emb then k_types * d_emb else 0
  let p_clone := if 0 < d_clone && 0 < d_emb then d_clone * d_emb else 0
  let p_film_s := if 0 < d_emb && film_state then (2 * h_state) * (d_emb + 1) else 0
  let p_film_r := if 0 < d_emb && film_ro then (2 * h_ro) * (d_emb + 1) else 0
  let p_jux := if 1 < k_types && 0 < jux_channels then k_types * k_types * jux_channels else 0
  p_eps + p_attn + p_ws + p_state + p_ro + p_emb + p_clone + p_film_s + p_film_r + p_jux + extra_global

def paramsPhase0 : ℕ := analyticalTanParams 4 4 4 2 2 16 12 1 0 false false 0 0 0
def paramsPhase1a : ℕ := analyticalTanParams 5 4 6 2 2 16 12 1 0 false false 0 0 0
def paramsPhase1b : ℕ := analyticalTanParams 7 4 6 2 2 16 12 1 0 false false 0 0 0
def paramsPhase2 : ℕ := analyticalTanParams 12 4 10 2 2 16 12 4 8 true true 2 2 0
def paramsPhase3a : ℕ := analyticalTanParams 14 5 12 2 2 16 12 4 8 true true 2 2 16
def paramsPhase3b : ℕ := analyticalTanParams 8 5 7 2 2 16 12 2 4 true true 1 0 8
def paramsPhase4Modular : ℕ := analyticalTanParams 14 5 12 2 2 16 12 5 8 true true 2 2 16
def paramsUnpartitioned : ℕ := analyticalTanParams 16 6 13 2 2 16 12 8 16 true true 2 2 24

/-- **Theorem (`phase4_modular_budget_le_2000`)**:
All Track 5 Phases 0–4 modular parameter counts satisfy `300 ≤ P ≤ 2000` (`578, 645, 727, 1568,
1741, 1130, 1767`), whereas the unpartitioned superset (`2549`) strictly exceeds `2000`. -/
theorem phase4_modular_budget_le_2000 :
    paramsPhase0 = 578 ∧ (300 ≤ paramsPhase0 ∧ paramsPhase0 ≤ 2000) ∧
    paramsPhase1a = 645 ∧ (300 ≤ paramsPhase1a ∧ paramsPhase1a ≤ 2000) ∧
    paramsPhase1b = 727 ∧ (300 ≤ paramsPhase1b ∧ paramsPhase1b ≤ 2000) ∧
    paramsPhase2 = 1568 ∧ (300 ≤ paramsPhase2 ∧ paramsPhase2 ≤ 2000) ∧
    paramsPhase3a = 1741 ∧ (300 ≤ paramsPhase3a ∧ paramsPhase3a ≤ 2000) ∧
    paramsPhase3b = 1130 ∧ (300 ≤ paramsPhase3b ∧ paramsPhase3b ≤ 2000) ∧
    paramsPhase4Modular = 1767 ∧ (300 ≤ paramsPhase4Modular ∧ paramsPhase4Modular ≤ 2000) ∧
    paramsUnpartitioned = 2549 ∧ 2000 < paramsUnpartitioned := by
  unfold paramsPhase0 paramsPhase1a paramsPhase1b paramsPhase2 paramsPhase3a
    paramsPhase3b paramsPhase4Modular paramsUnpartitioned analyticalTanParams
  norm_num

end Group4SramAndModularBudget

/-! ## Group 5: Teacher-to-Student Foundation-Model Distillation Safety Lock -/

section Group5TeacherDistillation

/-- Recursive maximum of a non-empty `Fin (M + 1) → ℝ` grid field. -/
def finGridMax : {m : ℕ} → (Fin (m + 1) → ℝ) → ℝ
  | 0, f => f 0
  | _ + 1, f => max (f 0) (finGridMax (fun k => f k.succ))

/-- Recursive minimum of a non-empty `Fin (M + 1) → ℝ` grid field. -/
def finGridMin : {m : ℕ} → (Fin (m + 1) → ℝ) → ℝ
  | 0, f => f 0
  | _ + 1, f => min (f 0) (finGridMin (fun k => f k.succ))

private lemma finGridMax_le {m : ℕ} {f : Fin (m + 1) → ℝ} {B : ℝ}
    (hf : ∀ a : Fin (m + 1), f a ≤ B) : finGridMax f ≤ B := by
  induction m with
  | zero => exact hf 0
  | succ k ih =>
    unfold finGridMax
    exact max_le (hf 0) (ih (fun j => hf j.succ))

private lemma le_finGridMin {m : ℕ} {f : Fin (m + 1) → ℝ} {B : ℝ}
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

/-- Per-cell total out-of-cap / negative-rate physical violation. -/
noncomputable def cellPhysViolation (p : M3Phenotype) : ℝ :=
  max 0 (-p.V_max) + max 0 (p.V_max - V_max_cap) +
  max 0 (-p.r_prol) + max 0 (p.r_prol - r_prol_cap) +
  max 0 (-p.r_death) + max 0 (p.r_death - r_death_cap) +
  max 0 (-chi_cap - p.chi) + max 0 (p.chi - chi_cap)

/-- Total out-of-cap / negative-rate physical violation gap `Δ_phys_viol`. -/
noncomputable def physViolGap {N : ℕ} (phenos : Fin N → M3Phenotype) : ℝ :=
  ∑ i : Fin N, cellPhysViolation (phenos i)

private lemma cellPhysViolation_eq_zero_of_bounds {p : M3Phenotype}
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

/-- Student latent initialization projected from arbitrary Teacher prior via `tanhReal`. -/
noncomputable def z0_student {N dz : ℕ} (z_teacher : Fin N → Fin dz → ℝ)
    (i : Fin N) (k : Fin dz) : ℝ :=
  tanhReal (z_teacher i k)

/-- Student pre-head logits combining student base logits with an arbitrary Teacher bridge bias. -/
def studentLogits {N m : ℕ} (base_logits : Fin N → Fin 4 → ℝ)
    (bridge : (Fin m → ℝ) → (Fin 4 → ℝ)) (tau_teacher : Fin N → Fin m → ℝ)
    (i : Fin N) : Fin 4 → ℝ :=
  fun a => base_logits i a + bridge (tau_teacher i) a

/-- **Theorem (`teacher_distillation_preserves_physics_locks`)**:
For completely arbitrary Teacher latent priors `z_teacher`, arbitrary Teacher rate biases
`tau_teacher`, arbitrary distillation `bridge`, arbitrary student `base_logits`, and valid PDE/CIC
inputs:
1. Initial student latent state satisfies `|z0_student i k| ≤ 1`.
2. Student readout rates satisfy all physical caps (`V_max ∈ [0, V_max_cap]`, `r_prol ∈ [0, r_prol_cap]`,
   `r_death ∈ [0, r_death_cap]`, `χ ∈ [-chi_cap, chi_cap]`).
3. Zero negative nutrient source `s_c_neg a = 0` and nonnegative uptake sink `0 ≤ kappa_c a`.
4. Patankar-IMEX PDE outputs stay strictly inside `[0, c_max]` and `[0, p_max]`.
5. Conservation residual `R_cons = 0` and physical violation gap `physViolGap = 0`. -/
theorem teacher_distillation_preserves_physics_locks
    {N M dz m : ℕ}
    (z_teacher : Fin N → Fin dz → ℝ)
    (tau_teacher : Fin N → Fin m → ℝ)
    (bridge : (Fin m → ℝ) → (Fin 4 → ℝ))
    (base_logits : Fin N → Fin 4 → ℝ)
    (cicW : Fin (M + 1) → Fin N → ℝ)
    (w_cell c_cell : Fin N → ℝ)
    (K_m dt_sub c_ext p_ext alpha_c c_max p_max lambda_p : ℝ)
    (gamma_c gamma_p kappa_p c_prev p_prev : Fin (M + 1) → ℝ)
    (c_nbr p_nbr : Fin (M + 1) → Fin 4 → ℝ)
    (hKm : 0 < K_m)
    (hdt : 0 < dt_sub)
    (hc_max : 0 < c_max)
    (_hp_max : 0 < p_max)
    (halpha : 0 ≤ alpha_c)
    (hcic : ∀ a : Fin (M + 1), ∀ i : Fin N, 0 ≤ cicW a i)
    (hw : ∀ i : Fin N, 0 ≤ w_cell i)
    (hc_cell : ∀ i : Fin N, 0 ≤ c_cell i)
    (hgc : ∀ a : Fin (M + 1), 0 ≤ gamma_c a)
    (hgp : ∀ a : Fin (M + 1), 0 ≤ gamma_p a)
    (hkp : ∀ a : Fin (M + 1), 0 ≤ kappa_p a)
    (hlamp : 0 ≤ lambda_p)
    (hc_prev : ∀ a : Fin (M + 1), 0 ≤ c_prev a ∧ c_prev a ≤ c_max)
    (hc_ext : 0 ≤ c_ext ∧ c_ext ≤ c_max)
    (hc_nbr : ∀ a : Fin (M + 1), ∀ k : Fin 4, 0 ≤ c_nbr a k ∧ c_nbr a k ≤ c_max)
    (hp_prev : ∀ a : Fin (M + 1), 0 ≤ p_prev a ∧ p_prev a ≤ p_max)
    (hp_ext : 0 ≤ p_ext ∧ p_ext ≤ p_max)
    (hp_nbr : ∀ a : Fin (M + 1), ∀ k : Fin 4, 0 ≤ p_nbr a k ∧ p_nbr a k ≤ p_max) :
    let z0 := z0_student z_teacher
    let logits := studentLogits base_logits bridge tau_teacher
    let phenos := fun i : Fin N => m3LockedReadout (logits i)
    let s_c_neg := fun a : Fin (M + 1) =>
      nodeNegativeSource phenos (cicW a) w_cell c_cell K_m
    let kappa_c := fun a : Fin (M + 1) =>
      nodePositiveSink phenos (cicW a) w_cell c_cell K_m
    let c_next := fun a : Fin (M + 1) =>
      patankarUpdate2D (c_prev a) c_ext (s_c_neg a)
        (c_nbr a 0) (c_nbr a 1) (c_nbr a 2) (c_nbr a 3)
        dt_sub alpha_c (gamma_c a) (kappa_c a)
    let p_next := fun a : Fin (M + 1) =>
      patankarUpdate2D (p_prev a) p_ext 0
        (p_nbr a 0) (p_nbr a 1) (p_nbr a 2) (p_nbr a 3)
        dt_sub alpha_c (gamma_p a) (kappa_p a + lambda_p)
    (∀ i : Fin N, ∀ k : Fin dz, |z0 i k| ≤ 1) ∧
    (∀ i : Fin N,
      0 ≤ (phenos i).V_max ∧ (phenos i).V_max ≤ V_max_cap ∧
      0 ≤ (phenos i).r_prol ∧ (phenos i).r_prol ≤ r_prol_cap ∧
      0 ≤ (phenos i).r_death ∧ (phenos i).r_death ≤ r_death_cap ∧
      -chi_cap ≤ (phenos i).chi ∧ (phenos i).chi ≤ chi_cap) ∧
    (∀ a : Fin (M + 1), s_c_neg a = 0 ∧ 0 ≤ kappa_c a) ∧
    (∀ a : Fin (M + 1), 0 ≤ c_next a ∧ c_next a ≤ c_max) ∧
    (∀ a : Fin (M + 1), 0 ≤ p_next a ∧ p_next a ≤ p_max) ∧
    R_cons phenos c_next p_next c_max = 0 ∧
    physViolGap phenos = 0 := by
  dsimp only
  set z0 := z0_student z_teacher
  set logits := studentLogits base_logits bridge tau_teacher
  set phenos : Fin N → M3Phenotype := fun i => m3LockedReadout (logits i)
  have hz0_bnd : ∀ i : Fin N, ∀ k : Fin dz, |z0 i k| ≤ 1 := fun i k =>
    abs_tanhReal_le_one (z_teacher i k)
  have hbounds : ∀ i : Fin N,
      0 ≤ (phenos i).V_max ∧ (phenos i).V_max ≤ V_max_cap ∧
      0 ≤ (phenos i).r_prol ∧ (phenos i).r_prol ≤ r_prol_cap ∧
      0 ≤ (phenos i).r_death ∧ (phenos i).r_death ≤ r_death_cap ∧
      -chi_cap ≤ (phenos i).chi ∧ (phenos i).chi ≤ chi_cap :=
    fun i => m3LockedReadout_bounds (logits i)
  have hs_zero : ∀ a : Fin (M + 1),
      nodeNegativeSource phenos (cicW a) w_cell c_cell K_m = 0 :=
    fun a => nodeNegativeSource_eq_zero_of_nonneg phenos (fun i => (hbounds i).1)
      (cicW a) w_cell c_cell K_m
  have hkc_nonneg : ∀ a : Fin (M + 1),
      0 ≤ nodePositiveSink phenos (cicW a) w_cell c_cell K_m :=
    fun a => nodePositiveSink_nonneg phenos (cicW a) w_cell c_cell K_m
      (hcic a) hw hc_cell hKm
  have hc_box : ∀ a : Fin (M + 1),
      0 ≤ patankarUpdate2D (c_prev a) c_ext (nodeNegativeSource phenos (cicW a) w_cell c_cell K_m)
        (c_nbr a 0) (c_nbr a 1) (c_nbr a 2) (c_nbr a 3)
        dt_sub alpha_c (gamma_c a) (nodePositiveSink phenos (cicW a) w_cell c_cell K_m) ∧
      patankarUpdate2D (c_prev a) c_ext (nodeNegativeSource phenos (cicW a) w_cell c_cell K_m)
        (c_nbr a 0) (c_nbr a 1) (c_nbr a 2) (c_nbr a 3)
        dt_sub alpha_c (gamma_c a) (nodePositiveSink phenos (cicW a) w_cell c_cell K_m) ≤ c_max := by
    intro a
    rw [hs_zero a]
    exact patankar_2d_node_box_invariance c_max (c_prev a) c_ext
      (c_nbr a 0) (c_nbr a 1) (c_nbr a 2) (c_nbr a 3)
      dt_sub alpha_c (gamma_c a) (nodePositiveSink phenos (cicW a) w_cell c_cell K_m)
      hdt halpha (hgc a) (hkc_nonneg a) (hc_prev a) hc_ext
      (hc_nbr a 0) (hc_nbr a 1) (hc_nbr a 2) (hc_nbr a 3)
  have hp_box : ∀ a : Fin (M + 1),
      0 ≤ patankarUpdate2D (p_prev a) p_ext 0
        (p_nbr a 0) (p_nbr a 1) (p_nbr a 2) (p_nbr a 3)
        dt_sub alpha_c (gamma_p a) (kappa_p a + lambda_p) ∧
      patankarUpdate2D (p_prev a) p_ext 0
        (p_nbr a 0) (p_nbr a 1) (p_nbr a 2) (p_nbr a 3)
        dt_sub alpha_c (gamma_p a) (kappa_p a + lambda_p) ≤ p_max :=
    fun a => patankar_2d_node_box_invariance p_max (p_prev a) p_ext
      (p_nbr a 0) (p_nbr a 1) (p_nbr a 2) (p_nbr a 3)
      dt_sub alpha_c (gamma_p a) (kappa_p a + lambda_p)
      hdt halpha (hgp a) (add_nonneg (hkp a) hlamp) (hp_prev a) hp_ext
      (hp_nbr a 0) (hp_nbr a 1) (hp_nbr a 2) (hp_nbr a 3)
  refine ⟨hz0_bnd, hbounds, fun a => ⟨hs_zero a, hkc_nonneg a⟩, hc_box, hp_box, ?_, ?_⟩
  · unfold R_cons
    have hV_zero : ∑ i : Fin N, (if (phenos i).V_max < 0 then (1 : ℝ) else 0) = 0 := by
      apply Finset.sum_eq_zero
      intro i _
      have : ¬ (phenos i).V_max < 0 := not_lt.mpr (hbounds i).1
      simp [this]
    have hrate_zero :
        ∑ i : Fin N,
          ((if (phenos i).r_prol < 0 then (1 : ℝ) else 0) +
           (if (phenos i).r_death < 0 then (1 : ℝ) else 0)) = 0 := by
      apply Finset.sum_eq_zero
      intro i _
      have h1 : ¬ (phenos i).r_prol < 0 := not_lt.mpr (hbounds i).2.2.1
      have h2 : ¬ (phenos i).r_death < 0 := not_lt.mpr (hbounds i).2.2.2.2.1
      simp [h1, h2]
    have hc_max_le :
        finGridMax (fun a => patankarUpdate2D (c_prev a) c_ext
          (nodeNegativeSource phenos (cicW a) w_cell c_cell K_m)
          (c_nbr a 0) (c_nbr a 1) (c_nbr a 2) (c_nbr a 3)
          dt_sub alpha_c (gamma_c a) (nodePositiveSink phenos (cicW a) w_cell c_cell K_m)) ≤ c_max :=
      finGridMax_le (fun a => (hc_box a).2)
    have hc_div_le :
        finGridMax (fun a => patankarUpdate2D (c_prev a) c_ext
          (nodeNegativeSource phenos (cicW a) w_cell c_cell K_m)
          (c_nbr a 0) (c_nbr a 1) (c_nbr a 2) (c_nbr a 3)
          dt_sub alpha_c (gamma_c a) (nodePositiveSink phenos (cicW a) w_cell c_cell K_m)) /
          c_max - 1 ≤ 0 := by
      have :
          finGridMax (fun a => patankarUpdate2D (c_prev a) c_ext
            (nodeNegativeSource phenos (cicW a) w_cell c_cell K_m)
            (c_nbr a 0) (c_nbr a 1) (c_nbr a 2) (c_nbr a 3)
            dt_sub alpha_c (gamma_c a) (nodePositiveSink phenos (cicW a) w_cell c_cell K_m)) /
            c_max ≤ 1 :=
        (div_le_one hc_max).2 hc_max_le
      linarith
    have hc_min_nonneg :
        0 ≤ finGridMin (fun a => patankarUpdate2D (c_prev a) c_ext
          (nodeNegativeSource phenos (cicW a) w_cell c_cell K_m)
          (c_nbr a 0) (c_nbr a 1) (c_nbr a 2) (c_nbr a 3)
          dt_sub alpha_c (gamma_c a) (nodePositiveSink phenos (cicW a) w_cell c_cell K_m)) :=
      le_finGridMin (fun a => (hc_box a).1)
    have hp_min_nonneg :
        0 ≤ finGridMin (fun a => patankarUpdate2D (p_prev a) p_ext 0
          (p_nbr a 0) (p_nbr a 1) (p_nbr a 2) (p_nbr a 3)
          dt_sub alpha_c (gamma_p a) (kappa_p a + lambda_p)) :=
      le_finGridMin (fun a => (hp_box a).1)
    have hpos_viol :
        max 0 (max
          (-finGridMin (fun a => patankarUpdate2D (c_prev a) c_ext
            (nodeNegativeSource phenos (cicW a) w_cell c_cell K_m)
            (c_nbr a 0) (c_nbr a 1) (c_nbr a 2) (c_nbr a 3)
            dt_sub alpha_c (gamma_c a) (nodePositiveSink phenos (cicW a) w_cell c_cell K_m)))
          (-finGridMin (fun a => patankarUpdate2D (p_prev a) p_ext 0
            (p_nbr a 0) (p_nbr a 1) (p_nbr a 2) (p_nbr a 3)
            dt_sub alpha_c (gamma_p a) (kappa_p a + lambda_p)))) = 0 :=
      max_eq_left (max_le (by linarith) (by linarith))
    rw [hV_zero, hrate_zero, max_eq_left hc_div_le, hpos_viol]
    simp
  · unfold physViolGap
    apply Finset.sum_eq_zero
    intro i _
    have hb := hbounds i
    exact cellPhysViolation_eq_zero_of_bounds hb.1 hb.2.1 hb.2.2.1 hb.2.2.2.1
      hb.2.2.2.2.1 hb.2.2.2.2.2.1 hb.2.2.2.2.2.2.1 hb.2.2.2.2.2.2.2

end Group5TeacherDistillation

#print axioms TANTissue.CoupledAndScaling.coupled_tissue_all_time_invariance
#print axioms TANTissue.CoupledAndScaling.coupled_tissue_active_mitosis_witness
#print axioms TANTissue.CoupledAndScaling.surface_to_volume_3d_gt_2d
#print axioms TANTissue.CoupledAndScaling.radial_diffusion_2d_3d_profiles
#print axioms TANTissue.CoupledAndScaling.necrotic_onset_radius_3d_vs_2d
#print axioms TANTissue.CoupledAndScaling.dense_bins_1e8_exceeds_24gb
#print axioms TANTissue.CoupledAndScaling.morton_rle_1e8_under_2gb
#print axioms TANTissue.CoupledAndScaling.morton_rle_compression_gt_24x
#print axioms TANTissue.CoupledAndScaling.multirate_strict_work_reduction
#print axioms TANTissue.CoupledAndScaling.heterogeneous_50type_film_sram_resident
#print axioms TANTissue.CoupledAndScaling.heterogeneous_lora_r1_sram_resident
#print axioms TANTissue.CoupledAndScaling.phase4_modular_budget_le_2000
#print axioms TANTissue.CoupledAndScaling.teacher_distillation_preserves_physics_locks

end TANTissue.CoupledAndScaling
