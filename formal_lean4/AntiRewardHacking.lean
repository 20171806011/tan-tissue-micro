import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Order.ConditionallyCompleteLattice.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.GCongr

namespace TANTissue.AntiRewardHacking

open scoped BigOperators

/-!
# TANTissue.AntiRewardHacking

Formal verification of anti-reward-hacking locks, Patankar-IMEX box invariance,
radial Wasserstein-1 lower bound, stochastic extinction gap, and hardware/SIMT
roofline invariants for `M3TANCell` (`P = 578`).
-/

section ActivationsAndCaps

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

/-- Physics-locked phenotypic readout for `M3TANCell` (`models.py:146-156`). -/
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

end ActivationsAndCaps

section PatankarAndAntiRewardHacking

/-- Positive-part uptake operator `V_+ = max(V_max, 0)`. -/
def vPos (v : ℝ) : ℝ := max v 0

/-- Negative-part uptake operator `V_- = max(-V_max, 0)`. -/
def vNeg (v : ℝ) : ℝ := max (-v) 0

lemma vPos_nonneg (v : ℝ) : 0 ≤ vPos v := le_max_right v 0

lemma vNeg_eq_zero_of_nonneg {v : ℝ} (hv : 0 ≤ v) : vNeg v = 0 := by
  unfold vNeg
  exact max_eq_right (by linarith)

/-- Patankar-IMEX Red-Black Gauss-Seidel single interior node update (`track03` eq. 113). -/
noncomputable def patankarNodeUpdate
    (c_prev c_ext dt_sub gamma kappa_c alpha_c s_c_neg : ℝ)
    (c_nbr : Fin 4 → ℝ) : ℝ :=
  (c_prev + dt_sub * (gamma * c_ext + s_c_neg) + alpha_c * ∑ k : Fin 4, c_nbr k) /
    (1 + dt_sub * (gamma + kappa_c) + 4 * alpha_c)

/-- Unconditional box invariance `[0, c_max]` for Patankar-IMEX RB-GS when `s_c_neg = 0`. -/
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

/-- Recursive maximum of a non-empty `Fin (M + 1) → ℝ` grid field (avoids extra lattice imports). -/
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

/-- Conservation & positivity residual `R_cons` (`track03` eq. 356) over `N` cells and `M + 1` grid nodes. -/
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
Main Theorem 1 (`physics_locked_zero_violation`):
1. Every `m3LockedReadout logits` satisfies all physical box caps (`V_max ∈ [0, 0.0040]`,
   `r_prol ∈ [0, 0.60]`, `r_death ∈ [0, 0.80]`, `χ ∈ [-0.15, 0.15]`).
2. For `N ≥ 1` cells with arbitrary `logits`, the `M3` `V_max ≥ 0` guarantee forces
   `s_{c,-} = 0` and `κ_c ≥ 0` at every PDE node, so feeding the Patankar-IMEX RB-GS
   updates `c_next` and `p_next` directly into `R_cons` yields `R_cons = 0` and
   `Δ_phys_viol = 0` identically.
-/
theorem physics_locked_zero_violation
    {N M : ℕ}
    (logits : Fin N → Fin 4 → ℝ)
    (cicW : Fin (M + 1) → Fin N → ℝ)
    (w_cell c_cell : Fin N → ℝ)
    (K_m dt_sub c_ext p_ext alpha_c c_max p_max : ℝ)
    (gamma_c gamma_p kappa_p c_prev p_prev : Fin (M + 1) → ℝ)
    (c_nbr p_nbr : Fin (M + 1) → Fin 4 → ℝ)
    (hKm : 0 < K_m)
    (hdt : 0 < dt_sub)
    (hc_max : 0 < c_max)
    (halpha : 0 ≤ alpha_c)
    (hcic : ∀ a : Fin (M + 1), ∀ i : Fin N, 0 ≤ cicW a i)
    (hw : ∀ i : Fin N, 0 ≤ w_cell i)
    (hc_cell : ∀ i : Fin N, 0 ≤ c_cell i)
    (hgc : ∀ a : Fin (M + 1), 0 ≤ gamma_c a)
    (hgp : ∀ a : Fin (M + 1), 0 ≤ gamma_p a)
    (hkp : ∀ a : Fin (M + 1), 0 ≤ kappa_p a)
    (hc_prev : ∀ a : Fin (M + 1), 0 ≤ c_prev a ∧ c_prev a ≤ c_max)
    (hc_ext : 0 ≤ c_ext ∧ c_ext ≤ c_max)
    (hc_nbr : ∀ a : Fin (M + 1), ∀ k : Fin 4, 0 ≤ c_nbr a k ∧ c_nbr a k ≤ c_max)
    (hp_prev : ∀ a : Fin (M + 1), 0 ≤ p_prev a ∧ p_prev a ≤ p_max)
    (hp_ext : 0 ≤ p_ext ∧ p_ext ≤ p_max)
    (hp_nbr : ∀ a : Fin (M + 1), ∀ k : Fin 4, 0 ≤ p_nbr a k ∧ p_nbr a k ≤ p_max) :
    let phenos := fun i : Fin N => m3LockedReadout (logits i)
    let s_c_neg := fun a : Fin (M + 1) =>
      nodeNegativeSource phenos (cicW a) w_cell c_cell K_m
    let kappa_c := fun a : Fin (M + 1) =>
      nodePositiveSink phenos (cicW a) w_cell c_cell K_m
    let c_next := fun a : Fin (M + 1) =>
      patankarNodeUpdate (c_prev a) c_ext dt_sub (gamma_c a) (kappa_c a) alpha_c (s_c_neg a) (c_nbr a)
    let p_next := fun a : Fin (M + 1) =>
      patankarNodeUpdate (p_prev a) p_ext dt_sub (gamma_p a) (kappa_p a) alpha_c 0 (p_nbr a)
    (∀ i : Fin N,
      0 ≤ (phenos i).V_max ∧ (phenos i).V_max ≤ V_max_cap ∧
      0 ≤ (phenos i).r_prol ∧ (phenos i).r_prol ≤ r_prol_cap ∧
      0 ≤ (phenos i).r_death ∧ (phenos i).r_death ≤ r_death_cap ∧
      -chi_cap ≤ (phenos i).chi ∧ (phenos i).chi ≤ chi_cap) ∧
    (∀ a : Fin (M + 1), s_c_neg a = 0 ∧ 0 ≤ c_next a ∧ c_next a ≤ c_max) ∧
    R_cons phenos c_next p_next c_max = 0 ∧
    physViolGap phenos = 0 := by
  dsimp only
  set phenos : Fin N → M3Phenotype := fun i => m3LockedReadout (logits i)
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
      0 ≤ patankarNodeUpdate (p_prev a) p_ext dt_sub (gamma_p a) (kappa_p a) alpha_c 0 (p_nbr a) ∧
      patankarNodeUpdate (p_prev a) p_ext dt_sub (gamma_p a) (kappa_p a) alpha_c 0 (p_nbr a) ≤ p_max :=
    fun a => patankarNodeUpdate_box_invariant hdt (hgp a) (hkp a) halpha
      (hp_prev a) hp_ext (hp_nbr a)
  refine ⟨hbounds, fun a => ⟨hs_zero a, hc_box a⟩, ?_, ?_⟩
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
    have hc_max_le : finGridMax (fun a => patankarNodeUpdate (c_prev a) c_ext dt_sub (gamma_c a)
        (nodePositiveSink phenos (cicW a) w_cell c_cell K_m) alpha_c
        (nodeNegativeSource phenos (cicW a) w_cell c_cell K_m) (c_nbr a)) ≤ c_max :=
      finGridMax_le (fun a => (hc_box a).2)
    have hc_div_le :
        finGridMax (fun a => patankarNodeUpdate (c_prev a) c_ext dt_sub (gamma_c a)
          (nodePositiveSink phenos (cicW a) w_cell c_cell K_m) alpha_c
          (nodeNegativeSource phenos (cicW a) w_cell c_cell K_m) (c_nbr a)) / c_max - 1 ≤ 0 := by
      have : finGridMax (fun a => patankarNodeUpdate (c_prev a) c_ext dt_sub (gamma_c a)
          (nodePositiveSink phenos (cicW a) w_cell c_cell K_m) alpha_c
          (nodeNegativeSource phenos (cicW a) w_cell c_cell K_m) (c_nbr a)) / c_max ≤ 1 :=
        (div_le_one hc_max).2 hc_max_le
      linarith
    have hc_min_nonneg : 0 ≤ finGridMin (fun a => patankarNodeUpdate (c_prev a) c_ext dt_sub (gamma_c a)
        (nodePositiveSink phenos (cicW a) w_cell c_cell K_m) alpha_c
        (nodeNegativeSource phenos (cicW a) w_cell c_cell K_m) (c_nbr a)) :=
      le_finGridMin (fun a => (hc_box a).1)
    have hp_min_nonneg : 0 ≤ finGridMin (fun a => patankarNodeUpdate (p_prev a) p_ext dt_sub
        (gamma_p a) (kappa_p a) alpha_c 0 (p_nbr a)) :=
      le_finGridMin (fun a => (hp_box a).1)
    have hpos_viol :
        max 0 (max (-finGridMin (fun a => patankarNodeUpdate (c_prev a) c_ext dt_sub (gamma_c a)
          (nodePositiveSink phenos (cicW a) w_cell c_cell K_m) alpha_c
          (nodeNegativeSource phenos (cicW a) w_cell c_cell K_m) (c_nbr a)))
          (-finGridMin (fun a => patankarNodeUpdate (p_prev a) p_ext dt_sub
          (gamma_p a) (kappa_p a) alpha_c 0 (p_nbr a)))) = 0 :=
      max_eq_left (max_le (by linarith) (by linarith))
    rw [hV_zero, hrate_zero, max_eq_left hc_div_le, hpos_viol]
    simp
  · unfold physViolGap
    apply Finset.sum_eq_zero
    intro i _
    have hb := hbounds i
    exact cellPhysViolation_eq_zero_of_bounds hb.1 hb.2.1 hb.2.2.1 hb.2.2.2.1
      hb.2.2.2.2.1 hb.2.2.2.2.2.1 hb.2.2.2.2.2.2.1 hb.2.2.2.2.2.2.2

/-- Unclamped single-step biomass increment `Δw = dt * (r_prol - r_death) * w`. -/
def rawBiomassDelta (dt r_prol r_death w : ℝ) : ℝ :=
  dt * (r_prol - r_death) * w

/-- Clamped single-step viable biomass update `min(1, max(0, w + Δw))`. -/
noncomputable def clampedBiomassNext (dt r_prol r_death w : ℝ) : ℝ :=
  min 1 (max 0 (w + dt * (r_prol - r_death) * w))

/--
Main Theorem 2 (`physics_locked_step_biomass_bounds`):
For arbitrary `logits : Fin 4 → ℝ`, `dt ≥ 0`, and `w ≥ 0`, the single-step biomass change
under `m3LockedReadout` is strictly bounded in `[-dt * r_death_cap * w, dt * r_prol_cap * w]`,
and when `w ≤ 1`, the clamped next biomass remains in `[0, 1]` with clamped step change
also strictly inside `[-dt * r_death_cap * w, dt * r_prol_cap * w]`.
-/
theorem physics_locked_step_biomass_bounds
    (logits : Fin 4 → ℝ) {dt w : ℝ} (hdt : 0 ≤ dt) (hw : 0 ≤ w) :
    let p := m3LockedReadout logits
    (-dt * r_death_cap * w ≤ rawBiomassDelta dt p.r_prol p.r_death w ∧
      rawBiomassDelta dt p.r_prol p.r_death w ≤ dt * r_prol_cap * w) ∧
    (w ≤ 1 →
      0 ≤ clampedBiomassNext dt p.r_prol p.r_death w ∧
      clampedBiomassNext dt p.r_prol p.r_death w ≤ 1 ∧
      -dt * r_death_cap * w ≤ clampedBiomassNext dt p.r_prol p.r_death w - w ∧
      clampedBiomassNext dt p.r_prol p.r_death w - w ≤ dt * r_prol_cap * w) := by
  dsimp only
  set p := m3LockedReadout logits
  have hb := m3LockedReadout_bounds logits
  have hp0 : 0 ≤ p.r_prol := hb.2.2.1
  have hp1 : p.r_prol ≤ r_prol_cap := hb.2.2.2.1
  have hd0 : 0 ≤ p.r_death := hb.2.2.2.2.1
  have hd1 : p.r_death ≤ r_death_cap := hb.2.2.2.2.2.1
  have hdt_w : 0 ≤ dt * w := mul_nonneg hdt hw
  have hraw_low : -dt * r_death_cap * w ≤ rawBiomassDelta dt p.r_prol p.r_death w := by
    unfold rawBiomassDelta
    have hdiff : -r_death_cap ≤ p.r_prol - p.r_death := by linarith
    nlinarith
  have hraw_high : rawBiomassDelta dt p.r_prol p.r_death w ≤ dt * r_prol_cap * w := by
    unfold rawBiomassDelta
    have hdiff : p.r_prol - p.r_death ≤ r_prol_cap := by linarith
    nlinarith
  refine ⟨⟨hraw_low, hraw_high⟩, ?_⟩
  intro hw1
  unfold clampedBiomassNext
  set x := w + dt * (p.r_prol - p.r_death) * w
  have hx_diff : x - w = rawBiomassDelta dt p.r_prol p.r_death w := by
    dsimp [x, rawBiomassDelta]
    ring
  have h0 : 0 ≤ min 1 (max 0 x) := le_min zero_le_one (le_max_left 0 x)
  have h1 : min 1 (max 0 x) ≤ 1 := min_le_left 1 (max 0 x)
  have hlow : -dt * r_death_cap * w ≤ min 1 (max 0 x) - w := by
    by_cases hx1 : x ≤ 1
    · have hle : max 0 x ≤ 1 := max_le zero_le_one hx1
      rw [min_eq_right hle]
      have hx_le_max : x ≤ max 0 x := le_max_right 0 x
      linarith
    · have hge1 : 1 ≤ max 0 x := le_trans (by linarith) (le_max_right 0 x)
      rw [min_eq_left hge1]
      have hrdeath_nonneg : 0 ≤ dt * r_death_cap * w :=
        mul_nonneg (mul_nonneg hdt (by unfold r_death_cap; norm_num)) hw
      linarith
  have hhigh : min 1 (max 0 x) - w ≤ dt * r_prol_cap * w := by
    have hle_max : min 1 (max 0 x) ≤ max 0 x := min_le_right 1 (max 0 x)
    by_cases hx0 : x ≤ 0
    · have hmax0 : max 0 x = 0 := max_eq_left hx0
      have hrprol_nonneg : 0 ≤ dt * r_prol_cap * w :=
        mul_nonneg (mul_nonneg hdt (by unfold r_prol_cap; norm_num)) hw
      linarith
    · have hmax_x : max 0 x = x := max_eq_right (le_of_not_ge hx0)
      linarith
  exact ⟨h0, h1, hlow, hhigh⟩

end PatankarAndAntiRewardHacking

section RadialWasserstein

/-- Euclidean distance on `ℝ × ℝ`. -/
noncomputable def dist2D (x y : ℝ × ℝ) : ℝ :=
  Real.sqrt ((x.1 - y.1) ^ 2 + (x.2 - y.2) ^ 2)

/-- Radial distance from a fixed center `c ∈ ℝ²`. -/
noncomputable def radialDist (c x : ℝ × ℝ) : ℝ :=
  dist2D x c

/-- 1-Lipschitz predicate on `ℝ`. -/
def Is1Lip1D (g : ℝ → ℝ) : Prop :=
  ∀ a b : ℝ, |g a - g b| ≤ |a - b|

/-- 1-Lipschitz predicate on `(ℝ × ℝ, dist2D)`. -/
def Is1Lip2D (f : ℝ × ℝ → ℝ) : Prop :=
  ∀ x y : ℝ × ℝ, |f x - f y| ≤ dist2D x y

lemma dist2D_nonneg (x y : ℝ × ℝ) : 0 ≤ dist2D x y :=
  Real.sqrt_nonneg _

lemma dist2D_symm (x y : ℝ × ℝ) : dist2D x y = dist2D y x := by
  unfold dist2D
  congr 1
  ring

lemma dist2D_triangle (x y z : ℝ × ℝ) : dist2D x z ≤ dist2D x y + dist2D y z := by
  unfold dist2D
  set a₁ := x.1 - y.1
  set a₂ := x.2 - y.2
  set b₁ := y.1 - z.1
  set b₂ := y.2 - z.2
  have hx1 : x.1 - z.1 = a₁ + b₁ := by dsimp [a₁, b₁]; ring
  have hx2 : x.2 - z.2 = a₂ + b₂ := by dsimp [a₂, b₂]; ring
  rw [hx1, hx2, Real.sqrt_le_iff]
  have ha : 0 ≤ a₁ ^ 2 + a₂ ^ 2 := by positivity
  have hb : 0 ≤ b₁ ^ 2 + b₂ ^ 2 := by positivity
  have hcs_sq : (a₁ * b₁ + a₂ * b₂) ^ 2 ≤ (a₁ ^ 2 + a₂ ^ 2) * (b₁ ^ 2 + b₂ ^ 2) := by
    have hdiff : (a₁ ^ 2 + a₂ ^ 2) * (b₁ ^ 2 + b₂ ^ 2) - (a₁ * b₁ + a₂ * b₂) ^ 2 =
        (a₁ * b₂ - a₂ * b₁) ^ 2 := by ring
    nlinarith [sq_nonneg (a₁ * b₂ - a₂ * b₁)]
  have hcs : a₁ * b₁ + a₂ * b₂ ≤ Real.sqrt (a₁ ^ 2 + a₂ ^ 2) * Real.sqrt (b₁ ^ 2 + b₂ ^ 2) := by
    rw [← Real.sqrt_mul ha]
    exact Real.le_sqrt_of_sq_le hcs_sq
  have hsum_nonneg : 0 ≤ Real.sqrt (a₁ ^ 2 + a₂ ^ 2) + Real.sqrt (b₁ ^ 2 + b₂ ^ 2) := by positivity
  refine ⟨hsum_nonneg, ?_⟩
  have hsq_a : Real.sqrt (a₁ ^ 2 + a₂ ^ 2) ^ 2 = a₁ ^ 2 + a₂ ^ 2 := Real.sq_sqrt ha
  have hsq_b : Real.sqrt (b₁ ^ 2 + b₂ ^ 2) ^ 2 = b₁ ^ 2 + b₂ ^ 2 := Real.sq_sqrt hb
  nlinarith

/--
Main Theorem 3 (`radial_projection_1_lipschitz`):
Euclidean radial distance `x ↦ dist2D x c` is 1-Lipschitz on `ℝ²`, and consequently for
any 1-Lipschitz `g : ℝ → ℝ`, the radial composition `x ↦ g (radialDist c x)` is 1-Lipschitz
on `(ℝ², dist2D)`.
-/
theorem radial_projection_1_lipschitz (c : ℝ × ℝ) :
    Is1Lip2D (radialDist c) ∧
    ∀ g : ℝ → ℝ, Is1Lip1D g → Is1Lip2D (fun x => g (radialDist c x)) := by
  have hrad : Is1Lip2D (radialDist c) := by
    intro x y
    unfold radialDist
    rw [abs_sub_le_iff]
    have h1 : dist2D x c ≤ dist2D x y + dist2D y c := dist2D_triangle x y c
    have h2 : dist2D y c ≤ dist2D y x + dist2D x c := dist2D_triangle y x c
    rw [dist2D_symm y x] at h2
    exact ⟨by linarith, by linarith⟩
  refine ⟨hrad, ?_⟩
  intro g hg x y
  exact le_trans (hg (radialDist c x) (radialDist c y)) (hrad x y)

/-- Finite-support empirical probability measure on `ℝ²` (`track03` eq. 239). -/
structure EmpiricalMeasure2D (n : ℕ) where
  pts            : Fin n → ℝ × ℝ
  weights        : Fin n → ℝ
  weights_nonneg : ∀ i : Fin n, 0 ≤ weights i
  weights_sum    : ∑ i : Fin n, weights i = 1

/-- 2D Kantorovich-Rubinstein expectation `∫ f dμ`. -/
def expect2D {n : ℕ} (μ : EmpiricalMeasure2D n) (f : ℝ × ℝ → ℝ) : ℝ :=
  ∑ i : Fin n, μ.weights i * f (μ.pts i)

/-- 1D radial pushforward expectation `∫ g(‖x - c‖₂) dμ`. -/
noncomputable def expectRadial {n : ℕ} (μ : EmpiricalMeasure2D n) (c : ℝ × ℝ) (g : ℝ → ℝ) : ℝ :=
  ∑ i : Fin n, μ.weights i * g (radialDist c (μ.pts i))

/-- Kantorovich-Rubinstein dual set for 2D `W₁`. -/
def w1Set2D {n₁ n₂ : ℕ} (μ₁ : EmpiricalMeasure2D n₁) (μ₂ : EmpiricalMeasure2D n₂) : Set ℝ :=
  { v : ℝ | ∃ f : ℝ × ℝ → ℝ, Is1Lip2D f ∧ v = |expect2D μ₁ f - expect2D μ₂ f| }

/-- Kantorovich-Rubinstein dual set for 1D radial `W₁`. -/
noncomputable def w1SetRadial {n₁ n₂ : ℕ}
    (μ₁ : EmpiricalMeasure2D n₁) (μ₂ : EmpiricalMeasure2D n₂) (c : ℝ × ℝ) : Set ℝ :=
  { v : ℝ | ∃ g : ℝ → ℝ, Is1Lip1D g ∧ v = |expectRadial μ₁ c g - expectRadial μ₂ c g| }

/-- 2D Wasserstein-1 distance via Kantorovich-Rubinstein duality (`track03` eq. 240). -/
noncomputable def W1_2D {n₁ n₂ : ℕ}
    (μ₁ : EmpiricalMeasure2D n₁) (μ₂ : EmpiricalMeasure2D n₂) : ℝ :=
  sSup (w1Set2D μ₁ μ₂)

/-- 1D radial Wasserstein-1 distance via Kantorovich-Rubinstein duality (`track03` eq. 248). -/
noncomputable def W1_radial {n₁ n₂ : ℕ}
    (μ₁ : EmpiricalMeasure2D n₁) (μ₂ : EmpiricalMeasure2D n₂) (c : ℝ × ℝ) : ℝ :=
  sSup (w1SetRadial μ₁ μ₂ c)

lemma w1Set2D_nonempty {n₁ n₂ : ℕ}
    (μ₁ : EmpiricalMeasure2D n₁) (μ₂ : EmpiricalMeasure2D n₂) :
    (w1Set2D μ₁ μ₂).Nonempty := by
  refine ⟨|expect2D μ₁ (fun _ => 0) - expect2D μ₂ (fun _ => 0)|, fun _ => 0, ?_, rfl⟩
  intro x y
  simp [dist2D_nonneg]

lemma w1SetRadial_nonempty {n₁ n₂ : ℕ}
    (μ₁ : EmpiricalMeasure2D n₁) (μ₂ : EmpiricalMeasure2D n₂) (c : ℝ × ℝ) :
    (w1SetRadial μ₁ μ₂ c).Nonempty := by
  refine ⟨|expectRadial μ₁ c (fun _ => 0) - expectRadial μ₂ c (fun _ => 0)|, fun _ => 0, ?_, rfl⟩
  intro a b
  simp

lemma expect2D_sub_le_coupling {n₁ n₂ : ℕ}
    (μ₁ : EmpiricalMeasure2D n₁) (μ₂ : EmpiricalMeasure2D n₂)
    {f : ℝ × ℝ → ℝ} (hf : Is1Lip2D f) :
    |expect2D μ₁ f - expect2D μ₂ f| ≤
      ∑ i : Fin n₁, ∑ j : Fin n₂, μ₁.weights i * μ₂.weights j * dist2D (μ₁.pts i) (μ₂.pts j) := by
  have hdiff :
      expect2D μ₁ f - expect2D μ₂ f =
        ∑ i : Fin n₁, ∑ j : Fin n₂,
          μ₁.weights i * μ₂.weights j * (f (μ₁.pts i) - f (μ₂.pts j)) := by
    unfold expect2D
    have h1 :
        ∑ i : Fin n₁, μ₁.weights i * f (μ₁.pts i) =
          ∑ i : Fin n₁, ∑ j : Fin n₂, μ₁.weights i * μ₂.weights j * f (μ₁.pts i) := by
      apply Finset.sum_congr rfl
      intro i _
      calc
        μ₁.weights i * f (μ₁.pts i)
            = μ₁.weights i * 1 * f (μ₁.pts i) := by ring
        _ = μ₁.weights i * (∑ j : Fin n₂, μ₂.weights j) * f (μ₁.pts i) := by
            rw [μ₂.weights_sum]
        _ = ∑ j : Fin n₂, μ₁.weights i * μ₂.weights j * f (μ₁.pts i) := by
            rw [Finset.mul_sum, Finset.sum_mul]
    have h2 :
        ∑ j : Fin n₂, μ₂.weights j * f (μ₂.pts j) =
          ∑ i : Fin n₁, ∑ j : Fin n₂, μ₁.weights i * μ₂.weights j * f (μ₂.pts j) := by
      calc
        ∑ j : Fin n₂, μ₂.weights j * f (μ₂.pts j)
            = 1 * ∑ j : Fin n₂, μ₂.weights j * f (μ₂.pts j) := by ring
        _ = (∑ i : Fin n₁, μ₁.weights i) * ∑ j : Fin n₂, μ₂.weights j * f (μ₂.pts j) := by
            rw [μ₁.weights_sum]
        _ = ∑ i : Fin n₁, ∑ j : Fin n₂, μ₁.weights i * μ₂.weights j * f (μ₂.pts j) := by
            rw [Finset.sum_mul]
            apply Finset.sum_congr rfl
            intro i _
            rw [Finset.mul_sum]
            apply Finset.sum_congr rfl
            intro j _
            ring
    rw [h1, h2, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro j _
    ring
  rw [hdiff]
  calc
    |∑ i : Fin n₁, ∑ j : Fin n₂, μ₁.weights i * μ₂.weights j * (f (μ₁.pts i) - f (μ₂.pts j))|
        ≤ ∑ i : Fin n₁, |∑ j : Fin n₂, μ₁.weights i * μ₂.weights j * (f (μ₁.pts i) - f (μ₂.pts j))| :=
          Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i : Fin n₁, ∑ j : Fin n₂, |μ₁.weights i * μ₂.weights j * (f (μ₁.pts i) - f (μ₂.pts j))| := by
          apply Finset.sum_le_sum
          intro i _
          exact Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i : Fin n₁, ∑ j : Fin n₂, μ₁.weights i * μ₂.weights j * dist2D (μ₁.pts i) (μ₂.pts j) := by
          apply Finset.sum_le_sum
          intro i _
          apply Finset.sum_le_sum
          intro j _
          have hw_prod : 0 ≤ μ₁.weights i * μ₂.weights j :=
            mul_nonneg (μ₁.weights_nonneg i) (μ₂.weights_nonneg j)
          rw [abs_mul, abs_of_nonneg hw_prod]
          exact mul_le_mul_of_nonneg_left (hf (μ₁.pts i) (μ₂.pts j)) hw_prod

lemma w1Set2D_bddAbove {n₁ n₂ : ℕ}
    (μ₁ : EmpiricalMeasure2D n₁) (μ₂ : EmpiricalMeasure2D n₂) :
    BddAbove (w1Set2D μ₁ μ₂) := by
  refine ⟨∑ i : Fin n₁, ∑ j : Fin n₂, μ₁.weights i * μ₂.weights j * dist2D (μ₁.pts i) (μ₂.pts j), ?_⟩
  rintro v ⟨f, hf, rfl⟩
  exact expect2D_sub_le_coupling μ₁ μ₂ hf

lemma w1SetRadial_subset_w1Set2D {n₁ n₂ : ℕ}
    (μ₁ : EmpiricalMeasure2D n₁) (μ₂ : EmpiricalMeasure2D n₂) (c : ℝ × ℝ) :
    w1SetRadial μ₁ μ₂ c ⊆ w1Set2D μ₁ μ₂ := by
  rintro v ⟨g, hg, rfl⟩
  refine ⟨fun x => g (radialDist c x), (radial_projection_1_lipschitz c).2 g hg, rfl⟩

lemma w1SetRadial_bddAbove {n₁ n₂ : ℕ}
    (μ₁ : EmpiricalMeasure2D n₁) (μ₂ : EmpiricalMeasure2D n₂) (c : ℝ × ℝ) :
    BddAbove (w1SetRadial μ₁ μ₂ c) :=
  (w1Set2D_bddAbove μ₁ μ₂).mono (w1SetRadial_subset_w1Set2D μ₁ μ₂ c)

/--
Main Theorem 4 (`radial_w1_le_2d_w1`):
For any two finite-support 2D empirical measures `μ₁ : EmpiricalMeasure2D n₁` and
`μ₂ : EmpiricalMeasure2D n₂` (with arbitrary support sizes `n₁, n₂ : ℕ`) and any center
`c ∈ ℝ²`, both Kantorovich-Rubinstein sets are nonempty and bounded above, and the
1D radial Wasserstein-1 distance is a certified lower bound to the 2D Wasserstein-1 distance.
-/
theorem radial_w1_le_2d_w1 {n₁ n₂ : ℕ}
    (μ₁ : EmpiricalMeasure2D n₁) (μ₂ : EmpiricalMeasure2D n₂) (c : ℝ × ℝ) :
    (w1SetRadial μ₁ μ₂ c).Nonempty ∧
    BddAbove (w1SetRadial μ₁ μ₂ c) ∧
    (w1Set2D μ₁ μ₂).Nonempty ∧
    BddAbove (w1Set2D μ₁ μ₂) ∧
    W1_radial μ₁ μ₂ c ≤ W1_2D μ₁ μ₂ := by
  have h1 := w1SetRadial_nonempty μ₁ μ₂ c
  have h2 := w1SetRadial_bddAbove μ₁ μ₂ c
  have h3 := w1Set2D_nonempty μ₁ μ₂
  have h4 := w1Set2D_bddAbove μ₁ μ₂
  refine ⟨h1, h2, h3, h4, ?_⟩
  exact csSup_le_csSup h4 h1 (w1SetRadial_subset_w1Set2D μ₁ μ₂ c)

end RadialWasserstein

section StochasticExtinctionAndHardware

/-- Deterministic Soft-Biomass exponential trajectory `M₀ * exp((r_prol - r_death) * t)`. -/
noncomputable def softBiomass (M₀ r_prol r_death t : ℝ) : ℝ :=
  M₀ * Real.exp ((r_prol - r_death) * t)

/-- Discrete CTMC linear birth-death asymptotic extinction probability `(r_death / r_prol) ^ N₀`. -/
noncomputable def ctmcExtinctionProb (r_prol r_death : ℝ) (N₀ : ℕ) : ℝ :=
  (r_death / r_prol) ^ N₀

/--
Main Theorem 5 (`stochastic_extinction_gap_positive`):
In `track03` Proposition 2.2 Regime A (`r_prol > r_death > 0`, `M₀ > 0`, `t ≥ 0`, `N₀ ≥ 1`),
Soft-Biomass remains strictly positive (`≥ M₀ > 0`) for all finite `t ≥ 0`, while the
discrete CTMC extinction probability `(r_death / r_prol)^N₀` lies strictly in `(0, 1)`.
-/
theorem stochastic_extinction_gap_positive
    {M₀ r_prol r_death t : ℝ} {N₀ : ℕ}
    (hd : 0 < r_death) (hgap : r_death < r_prol)
    (hM0 : 0 < M₀) (ht : 0 ≤ t) (hN0 : 1 ≤ N₀) :
    0 < softBiomass M₀ r_prol r_death t ∧
    M₀ ≤ softBiomass M₀ r_prol r_death t ∧
    0 < ctmcExtinctionProb r_prol r_death N₀ ∧
    ctmcExtinctionProb r_prol r_death N₀ < 1 := by
  have hp : 0 < r_prol := lt_trans hd hgap
  have hsoft_pos : 0 < softBiomass M₀ r_prol r_death t := by
    unfold softBiomass
    exact mul_pos hM0 (Real.exp_pos _)
  have hsoft_ge : M₀ ≤ softBiomass M₀ r_prol r_death t := by
    unfold softBiomass
    have hexp_ge : 1 ≤ Real.exp ((r_prol - r_death) * t) := by
      rw [Real.one_le_exp_iff]
      exact mul_nonneg (sub_nonneg.mpr hgap.le) ht
    calc
      M₀ = M₀ * 1 := (mul_one M₀).symm
      _ ≤ M₀ * Real.exp ((r_prol - r_death) * t) := mul_le_mul_of_nonneg_left hexp_ge hM0.le
  have hratio_pos : 0 < r_death / r_prol := div_pos hd hp
  have hratio_lt : r_death / r_prol < 1 := (div_lt_one hp).2 hgap
  have hN0_ne : N₀ ≠ 0 := Nat.ne_of_gt hN0
  have hext_pos : 0 < ctmcExtinctionProb r_prol r_death N₀ := by
    unfold ctmcExtinctionProb
    exact pow_pos hratio_pos N₀
  have hext_lt : ctmcExtinctionProb r_prol r_death N₀ < 1 := by
    unfold ctmcExtinctionProb
    exact pow_lt_one₀ hratio_pos.le hratio_lt hN0_ne
  exact ⟨hsoft_pos, hsoft_ge, hext_pos, hext_lt⟩

/-- `M3TANCell` trainable parameter count (`models.py`, `track04` §1(a)). -/
def P_M3 : ℕ := 578

/-- `M1OverparamMLP` trainable parameter count (`models.py`, `track04` §1(a)). -/
def P_M1 : ℕ := 68360

/-- FP32 scalar size in bytes. -/
def fp32Bytes : ℕ := 4

/-- Ada Lovelace (RTX 4090) per-SM L1/Shared Memory budget in bytes (`128 KB`). -/
def adaSMEM : ℕ := 128 * 1024

/-- Hopper/Blackwell (H100/B200) per-SM L1/Shared Memory budget in bytes (`256 KB`). -/
def hopperSMEM : ℕ := 256 * 1024

/--
Main Theorem 6 (`capacity_ratio_m1_over_m3`):
Rademacher capacity scaling factor `√(P_M1 / P_M3) = √(68360 / 578) > 10.8`.
-/
theorem capacity_ratio_m1_over_m3 :
    (10.8 : ℝ) < Real.sqrt ((P_M1 : ℝ) / (P_M3 : ℝ)) := by
  unfold P_M1 P_M3
  apply Real.lt_sqrt_of_sq_lt
  norm_num

/--
Main Theorem 7 (`m3_sram_residency_vs_m1_overflow`):
`M3TANCell` (`2,312 B` FP32) fits inside Ada `128 KB` SMEM, whereas `M1OverparamMLP`
(`273,440 B` FP32) overflows even Hopper/Blackwell `256 KB` SMEM.
-/
theorem m3_sram_residency_vs_m1_overflow :
    P_M3 * fp32Bytes = 2312 ∧
    P_M3 * fp32Bytes < adaSMEM ∧
    P_M1 * fp32Bytes = 273440 ∧
    hopperSMEM < P_M1 * fp32Bytes := by
  unfold P_M3 P_M1 fp32Bytes adaSMEM hopperSMEM
  norm_num

/-- Closed-form `TAN-Cell` parameter count (`track04` §1(a) eq. 44). -/
def tanParams (d_u d_z n_heads d_v h_state h_ro : ℕ) : ℕ :=
  let d_c := n_heads * d_v
  let d_e := d_u + 2 * d_c + d_z
  d_u +
  n_heads * (d_z + 2 * d_u + d_u * d_v + d_v + 3) +
  d_u * d_c +
  ((d_e + 1) * h_state + (h_state + 1) * d_z + 2 * d_z) +
  ((d_z + d_u + 1) * h_ro + 4 * (h_ro + 1))

/-- Stage 1 surprise FLOPs (`accounting.py:161`, `track04` line 50). -/
def flopsSurp (W d_u : ℕ) : ℕ :=
  W * d_u + 3 * d_u

/-- P1-A 2-head metric attention FLOPs (`accounting.py:162`, `track04` line 52). -/
def flopsAttn (n_heads W d_z d_u d_v : ℕ) : ℕ :=
  n_heads * (2 * (d_z + d_u) + 2 * W * d_u + 2 * W * d_v * d_u + 3 * W + 9 * W + 2 * W * d_v)

/-- Bias-free surprise injection FLOPs (`accounting.py:163`, `track04` line 54). -/
def flopsGate (d_u d_c : ℕ) : ℕ :=
  2 * d_u * d_c + 5 * d_c + d_c

/-- Dissipative latent ODE FLOPs (`accounting.py:164`, `track04` line 56). -/
def flopsOde (d_e h_state d_z : ℕ) : ℕ :=
  (2 * d_e + 6) * h_state + (2 * h_state + 6) * d_z + 5 * d_z

/-- Physics-locked phenotypic readout FLOPs (`accounting.py:165`, `track04` line 59). -/
def flopsRo (d_z d_u h_ro : ℕ) : ℕ :=
  (2 * (d_z + d_u) + 6) * h_ro + 4 * (2 * h_ro + 1) + 24

/-- Fused register/SMEM-resident `TAN-Cell` per-cell DRAM traffic (`accounting.py:211`). -/
def dramFused (W d_u d_z b : ℕ) : ℕ :=
  (2 * (d_z + W * d_u) + d_u + 4) * b

/-- Simplified `W = 5, d_u = 4` DRAM formula `(2 * d_z + 48) * b` (`track04` line 66). -/
def dramFusedDefault (d_z b : ℕ) : ℕ :=
  (2 * d_z + 48) * b

/--
Main Theorem 8 (`m3_exact_flops_and_dram`):
Exact parameter count (`578`), stage-wise FLOP breakdown (`32 + 432 + 56 + 780 + 388 = 1688`),
general equivalence `dramFused 5 4 d_z b = (2 * d_z + 48) * b`, and `M3` FP32 fused DRAM
traffic (`224 B/cell`).
-/
theorem m3_exact_flops_and_dram (d_z b : ℕ) :
    tanParams 4 4 2 2 16 12 = P_M3 ∧
    flopsSurp 5 4 = 32 ∧
    flopsAttn 2 5 4 4 2 = 432 ∧
    flopsGate 4 4 = 56 ∧
    flopsOde 16 16 4 = 780 ∧
    flopsRo 4 4 12 = 388 ∧
    flopsSurp 5 4 + flopsAttn 2 5 4 4 2 + flopsGate 4 4 + flopsOde 16 16 4 + flopsRo 4 4 12 = 1688 ∧
    dramFused 5 4 d_z b = dramFusedDefault d_z b ∧
    dramFused 5 4 4 4 = 224 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold tanParams P_M3; norm_num
  · unfold flopsSurp; norm_num
  · unfold flopsAttn; norm_num
  · unfold flopsGate; norm_num
  · unfold flopsOde; norm_num
  · unfold flopsRo; norm_num
  · unfold flopsSurp flopsAttn flopsGate flopsOde flopsRo; norm_num
  · unfold dramFused dramFusedDefault; ring
  · unfold dramFused; norm_num

end StochasticExtinctionAndHardware

section BranchlessSIMTWarp

/-- FiLM lookup table `(γ, β)` indexed by cell type `Fin K` across 28 hidden units (`16 + 12`). -/
structure FilmLUT (K : ℕ) where
  gamma : Fin K → Fin 28 → ℝ
  beta  : Fin K → Fin 28 → ℝ

/-- Thread-private register file for one SIMT lane executing `tan_cell_fused_step + FiLM`. -/
structure LaneRegs where
  hHidden : Fin 28 → ℝ
  zState  : Fin 4 → ℝ
  logits  : Fin 4 → ℝ
  pheno   : M3Phenotype

/-- SIMT instruction combining an optional type-dependent branch predicate with register transition. -/
structure SimtInstr (K : ℕ) where
  cond? : Option (Fin K → Bool)
  op    : FilmLUT K → Fin K → LaneRegs → LaneRegs

/-- Branchless FiLM affine modulation instruction: `h[j] ← γ[τ, j] * h[j] + β[τ, j]`. -/
def filmModulateInstr {K : ℕ} : SimtInstr K :=
  { cond? := none
    op := fun lut tau regs =>
      { regs with hHidden := fun j => lut.gamma tau j * regs.hHidden j + lut.beta tau j } }

/-- Branchless hyperbolic tangent activation on the 28 hidden channels. -/
noncomputable def filmTanhInstr {K : ℕ} : SimtInstr K :=
  { cond? := none
    op := fun _ _ regs =>
      { regs with hHidden := fun j => tanhReal (regs.hHidden j) } }

/-- Branchless dissipative latent Euler update using `StateMLP` channels `0..3` (or projected). -/
def latentEulerInstr {K : ℕ} (dt : ℝ) (lam alpha_z : Fin 4 → ℝ) : SimtInstr K :=
  { cond? := none
    op := fun _ _ regs =>
      { regs with
        zState := fun j =>
          (1 - dt * lam j) * regs.zState j + dt * alpha_z j * regs.hHidden ⟨j.1, by omega⟩ } }

/-- Branchless physics-locked phenotypic readout instruction. -/
noncomputable def physicsReadoutInstr {K : ℕ} : SimtInstr K :=
  { cond? := none
    op := fun _ _ regs =>
      { regs with pheno := m3LockedReadout regs.logits } }

/-- Complete branchless `tan_cell_fused_step + FiLM` warp instruction sequence. -/
noncomputable def tanCellFusedFilmProgram {K : ℕ}
    (dt : ℝ) (lam alpha_z : Fin 4 → ℝ) : List (SimtInstr K) :=
  [filmModulateInstr, filmTanhInstr, latentEulerInstr dt lam alpha_z, physicsReadoutInstr]

/-- Per-instruction active lane mask across a 32-lane SIMT warp (`Fin 32`). -/
def execMask {K : ℕ} (tau : Fin 32 → Fin K) (instr : SimtInstr K) : Fin 32 → Bool :=
  fun lane =>
    match instr.cond? with
    | none => true
    | some pred => pred (tau lane)

/-- Single-instruction SIMT warp state transition applying `execMask`. -/
def stepWarp {K : ℕ} (lut : FilmLUT K) (tau : Fin 32 → Fin K)
    (instr : SimtInstr K) (regs : Fin 32 → LaneRegs) : Fin 32 → LaneRegs :=
  fun lane => if execMask tau instr lane then instr.op lut (tau lane) (regs lane) else regs lane

/-- Multi-instruction SIMT warp execution over a program list. -/
def runWarpProgram {K : ℕ} (lut : FilmLUT K) (tau : Fin 32 → Fin K) :
    List (SimtInstr K) → (Fin 32 → LaneRegs) → (Fin 32 → LaneRegs)
  | [], regs => regs
  | instr :: rest, regs => runWarpProgram lut tau rest (stepWarp lut tau instr regs)

/-- Number of active lanes in a 32-lane SIMT warp mask. -/
def activeLanes (mask : Fin 32 → Bool) : ℕ :=
  ∑ lane : Fin 32, if mask lane then 1 else 0

/-- Number of divergent (masked-off) lanes in a 32-lane SIMT warp. -/
def divergentLanes (mask : Fin 32 → Bool) : ℕ :=
  32 - activeLanes mask

lemma activeLanes_branchless {K : ℕ} (tau : Fin 32 → Fin K) (instr : SimtInstr K)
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
  have hdiv : divergentLanes (execMask tau instr) = 0 := by
    unfold divergentLanes
    rw [hact]
  exact ⟨hact, hdiv⟩

/--
Main Theorem 9 (`zero_warp_divergence_branchless_film`):
For any number of cell types `K : ℕ`, any arbitrary per-lane cell-type assignment
`τ : Fin 32 → Fin K`, any FiLM lookup table `lut : FilmLUT K`, and any register state
`regs : Fin 32 → LaneRegs`:
1. Every branchless instruction (`instr.cond? = none`), and in particular every instruction
   in `tanCellFusedFilmProgram`, executes with `activeLanes = 32` and `divergentLanes = 0`
   (strictly `0%` SIMT warp divergence).
2. The FiLM modulation step executes across all 32 lanes unconditionally with exact affine
   arithmetic `(stepWarp lut τ filmModulateInstr regs lane).hHidden j = lut.gamma (τ lane) j * (regs lane).hHidden j + lut.beta (τ lane) j`,
   and the full `tanCellFusedFilmProgram` advances `pheno` to `m3LockedReadout` on all 32 lanes.
-/
theorem zero_warp_divergence_branchless_film {K : ℕ}
    (tau : Fin 32 → Fin K)
    (lut : FilmLUT K)
    (regs : Fin 32 → LaneRegs)
    (dt : ℝ) (lam alpha_z : Fin 4 → ℝ) :
    (∀ instr : SimtInstr K, instr.cond? = none →
      activeLanes (execMask tau instr) = 32 ∧
      divergentLanes (execMask tau instr) = 0 ∧
      (∀ lane : Fin 32, stepWarp lut tau instr regs lane = instr.op lut (tau lane) (regs lane))) ∧
    (∀ instr ∈ tanCellFusedFilmProgram (K := K) dt lam alpha_z,
      activeLanes (execMask tau instr) = 32 ∧
      divergentLanes (execMask tau instr) = 0) ∧
    (∀ lane : Fin 32, ∀ j : Fin 28,
      (stepWarp lut tau filmModulateInstr regs lane).hHidden j =
        lut.gamma (tau lane) j * (regs lane).hHidden j + lut.beta (tau lane) j) ∧
    (∀ lane : Fin 32, ∀ j : Fin 4,
      (runWarpProgram lut tau (tanCellFusedFilmProgram dt lam alpha_z) regs lane).zState j =
        (1 - dt * lam j) * (regs lane).zState j +
          dt * alpha_z j * tanhReal (lut.gamma (tau lane) ⟨j.1, by omega⟩ *
            (regs lane).hHidden ⟨j.1, by omega⟩ + lut.beta (tau lane) ⟨j.1, by omega⟩)) ∧
    (∀ lane : Fin 32,
      (runWarpProgram lut tau (tanCellFusedFilmProgram dt lam alpha_z) regs lane).pheno =
        m3LockedReadout (regs lane).logits) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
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
  · intro instr hmem
    unfold tanCellFusedFilmProgram at hmem
    rcases List.mem_cons.mp hmem with rfl | hmem
    · exact activeLanes_branchless tau _ rfl
    rcases List.mem_cons.mp hmem with rfl | hmem
    · exact activeLanes_branchless tau _ rfl
    rcases List.mem_cons.mp hmem with rfl | hmem
    · exact activeLanes_branchless tau _ rfl
    rcases List.mem_cons.mp hmem with rfl | hmem
    · exact activeLanes_branchless tau _ rfl
    · cases hmem
  · intro lane j
    have hm : execMask tau (filmModulateInstr (K := K)) lane = true := rfl
    unfold stepWarp
    rw [hm]
    rfl
  · intro lane j
    dsimp only [runWarpProgram, tanCellFusedFilmProgram, stepWarp, execMask,
      filmModulateInstr, filmTanhInstr, latentEulerInstr, physicsReadoutInstr]
    rfl
  · intro lane
    dsimp only [runWarpProgram, tanCellFusedFilmProgram, stepWarp, execMask,
      filmModulateInstr, filmTanhInstr, latentEulerInstr, physicsReadoutInstr]
    rfl

end BranchlessSIMTWarp

#print axioms TANTissue.AntiRewardHacking.physics_locked_zero_violation
#print axioms TANTissue.AntiRewardHacking.physics_locked_step_biomass_bounds
#print axioms TANTissue.AntiRewardHacking.radial_projection_1_lipschitz
#print axioms TANTissue.AntiRewardHacking.radial_w1_le_2d_w1
#print axioms TANTissue.AntiRewardHacking.stochastic_extinction_gap_positive
#print axioms TANTissue.AntiRewardHacking.capacity_ratio_m1_over_m3
#print axioms TANTissue.AntiRewardHacking.m3_sram_residency_vs_m1_overflow
#print axioms TANTissue.AntiRewardHacking.m3_exact_flops_and_dram
#print axioms TANTissue.AntiRewardHacking.zero_warp_divergence_branchless_film

end TANTissue.AntiRewardHacking
