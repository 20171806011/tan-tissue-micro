import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Data.Fintype.Basic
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
# Module 1: Expressivity Barriers, 1D Metric Addressing & Temporal Surprise Separation (`TANTissue.Expressivity`)

Formalizes the expressivity boundaries and architectural sufficiency results of `tan-tissue-micro`
(`track01_rg_minimal_params.md`, `track02_identifiability_and_tan_theorems.md` Theorems 2.1–2.2,
and `src/tan_tissue/models.py` `M3TANCell`, `M2NoMetricTAN`, `M0MarkovMLP`):

1. **Scalar Kernel Order-Locking & Monotonic Barrier**:
   - `scalar_kernel_order_locking`
   - `monotonic_scalar_cannot_isolate_middle_key`
   - `monotonic_scalar_cannot_isolate_middle_key_finset`
2. **1D Metric Band-Pass Isolation & Softmax Spillover Bound**:
   - `metric_1d_isolates_any_target_key`
   - `metric_1d_jitter_isolation`
   - `metric_1d_softmax_spillover_bound`
3. **Temporal State Collisions, LIF Contraction & Surprise-Gate Separation**:
   - `markov_collision_indistinguishability`
   - `lif_1d_collision_contraction`
   - `surprise_gate_degenerates_at_W1`
   - `tan_window_collision_separation`
-/

namespace TANTissue.Expressivity

/-! ### 1. Core Definitions -/

/-- Separable / affine scalar attention kernel `k ↦ a * k + b`. -/
def scalarAffineKernel (a b k : ℝ) : ℝ := a * k + b

/-- 1D metric compatibility kernel `-(q - k)^2` scaled by precision `γ`. -/
def metric1DKernel (γ q k : ℝ) : ℝ := -γ * (q - k) ^ 2

/-- Softmax normalized attention weight over `Fin N`. -/
noncomputable def softmaxWeight {N : ℕ} (E : Fin N → ℝ) (i : Fin N) : ℝ :=
  Real.exp (E i) / ∑ j : Fin N, Real.exp (E j)

/-- Soft attention readout using the 1D metric compatibility kernel. -/
noncomputable def metricSoftReadout {N : ℕ} (γ q : ℝ) (k v : Fin N → ℝ) : ℝ :=
  ∑ i : Fin N, softmaxWeight (fun j => metric1DKernel γ q (k j)) i * v i

/-- Temporal sliding-window arithmetic mean over `Fin W`. -/
noncomputable def windowMean {W : ℕ} (H : Fin W → ℝ) : ℝ :=
  (∑ i : Fin W, H i) / (W : ℝ)

/-- Canonical last index of a nonempty window `Fin W`. -/
def lastIndex (W : ℕ) [NeZero W] : Fin W :=
  ⟨W - 1, Nat.sub_lt (NeZero.pos W) Nat.one_pos⟩

/-- Asymmetric rectified surprise gate `relu(u_T - μ(H) - ε)` (`models.py:171`). -/
noncomputable def rectifiedSurprise {W : ℕ} [NeZero W] (H : Fin W → ℝ) (eps : ℝ) : ℝ :=
  max 0 (H (lastIndex W) - windowMean H - eps)

/-- Symmetric rectified surprise gate `relu(|u_T - μ(H)| - ε)` (`track01` §3.2). -/
noncomputable def symSurprise {W : ℕ} [NeZero W] (H : Fin W → ℝ) (eps : ℝ) : ℝ :=
  max 0 (|H (lastIndex W) - windowMean H| - eps)

/-- Hyperbolic tangent `tanh(x) = (exp x - exp (-x)) / (exp x + exp (-x))`. -/
noncomputable def tanhR (x : ℝ) : ℝ :=
  (Real.exp x - Real.exp (-x)) / (Real.exp x + Real.exp (-x))

/-- 1D leaky integrate-and-fire step `z' = λ z + Δt I(u)`. -/
def lifStep {U : Type*} (lam dt : ℝ) (I : U → ℝ) (z : ℝ) (u : U) : ℝ :=
  lam * z + dt * I u

/-- Surprise-gated TAN temporal window channel step (`track02` Thm 2.2B & `models.py`). -/
noncomputable def tanWindowStep {W : ℕ} [NeZero W] (lam dt alpha wS eps : ℝ)
    (ctx : (Fin W → ℝ) → ℝ) (z : ℝ) (H : Fin W → ℝ) : ℝ :=
  lam * z + dt * alpha * tanhR (wS * rectifiedSurprise H eps) * ctx H

/-! ### 2. Helper Lemmas for `tanhR`, `softmaxWeight`, and `windowMean` -/

lemma tanhR_zero : tanhR 0 = 0 := by
  simp [tanhR]

lemma tanhR_pos_of_pos {x : ℝ} (hx : 0 < x) : 0 < tanhR x := by
  have hnum : 0 < Real.exp x - Real.exp (-x) := by
    have hlt : -x < x := by linarith
    linarith [Real.exp_strictMono hlt]
  have hden : 0 < Real.exp x + Real.exp (-x) := by
    positivity
  exact div_pos hnum hden

lemma tanhR_neg_of_neg {x : ℝ} (hx : x < 0) : tanhR x < 0 := by
  have hnum : Real.exp x - Real.exp (-x) < 0 := by
    have hlt : x < -x := by linarith
    linarith [Real.exp_strictMono hlt]
  have hden : 0 < Real.exp x + Real.exp (-x) := by
    positivity
  exact div_neg_of_neg_of_pos hnum hden

lemma tanhR_ne_zero_of_ne_zero {x : ℝ} (hx : x ≠ 0) : tanhR x ≠ 0 := by
  rcases lt_trichotomy x 0 with hlt | rfl | hgt
  · exact ne_of_lt (tanhR_neg_of_neg hlt)
  · exact False.elim (hx rfl)
  · exact ne_of_gt (tanhR_pos_of_pos hgt)

lemma metric1DKernel_self (γ q : ℝ) : metric1DKernel γ q q = 0 := by
  simp [metric1DKernel]

lemma exp_sum_pos {N : ℕ} [NeZero N] (E : Fin N → ℝ) :
    0 < ∑ j : Fin N, Real.exp (E j) := by
  have h0 : (0 : ℝ) < Real.exp (E 0) := Real.exp_pos (E 0)
  have hle : Real.exp (E 0) ≤ ∑ j : Fin N, Real.exp (E j) :=
    Finset.single_le_sum (fun j _ => le_of_lt (Real.exp_pos (E j))) (Finset.mem_univ 0)
  linarith

lemma softmaxWeight_nonneg {N : ℕ} (E : Fin N → ℝ) (i : Fin N) :
    0 ≤ softmaxWeight E i := by
  unfold softmaxWeight
  have hnum : 0 ≤ Real.exp (E i) := le_of_lt (Real.exp_pos (E i))
  have hden : 0 ≤ ∑ j : Fin N, Real.exp (E j) :=
    Finset.sum_nonneg (fun j _ => le_of_lt (Real.exp_pos (E j)))
  exact div_nonneg hnum hden

lemma sum_div_const {ι : Type*} (s : Finset ι) (f : ι → ℝ) (d : ℝ) :
    (∑ i ∈ s, f i / d) = (∑ i ∈ s, f i) / d := by
  simp only [div_eq_mul_inv, ← Finset.sum_mul]

lemma softmaxWeight_sum_eq_one {N : ℕ} [NeZero N] (E : Fin N → ℝ) :
    ∑ i : Fin N, softmaxWeight E i = 1 := by
  unfold softmaxWeight
  rw [sum_div_const]
  exact div_self (ne_of_gt (exp_sum_pos E))

lemma windowMean_fin_one (H : Fin 1 → ℝ) : windowMean H = H 0 := by
  simp [windowMean]

lemma lastIndex_fin_one : lastIndex 1 = (0 : Fin 1) := by
  ext
  simp [lastIndex]

/-! ### 3. Scalar Kernel Order-Locking & Monotonicity Barriers -/

/-- **Theorem 1 (`scalar_kernel_order_locking`)**:
Positive scalar multiplier `a > 0` preserves key ordering (`a * k₁ ≤ a * k₂ ↔ k₁ ≤ k₂` and
affine form `a * k₁ + b ≤ a * k₂ + b ↔ k₁ ≤ k₂`); negative `a < 0` reverses ordering. -/
theorem scalar_kernel_order_locking (a b k₁ k₂ : ℝ) :
    (0 < a →
      ((a * k₁ ≤ a * k₂ ↔ k₁ ≤ k₂) ∧
       (scalarAffineKernel a b k₁ ≤ scalarAffineKernel a b k₂ ↔ k₁ ≤ k₂) ∧
       (a * k₁ < a * k₂ ↔ k₁ < k₂) ∧
       (scalarAffineKernel a b k₁ < scalarAffineKernel a b k₂ ↔ k₁ < k₂))) ∧
    (a < 0 →
      ((a * k₁ ≤ a * k₂ ↔ k₂ ≤ k₁) ∧
       (scalarAffineKernel a b k₁ ≤ scalarAffineKernel a b k₂ ↔ k₂ ≤ k₁) ∧
       (a * k₁ < a * k₂ ↔ k₂ < k₁) ∧
       (scalarAffineKernel a b k₁ < scalarAffineKernel a b k₂ ↔ k₂ < k₁))) := by
  constructor
  · intro ha
    refine ⟨?_, ?_, ?_, ?_⟩
    · exact mul_le_mul_iff_of_pos_left ha
    · unfold scalarAffineKernel
      rw [add_le_add_iff_right b]
      exact mul_le_mul_iff_of_pos_left ha
    · exact mul_lt_mul_iff_of_pos_left ha
    · unfold scalarAffineKernel
      rw [add_lt_add_iff_right b]
      exact mul_lt_mul_iff_of_pos_left ha
  · intro ha
    refine ⟨?_, ?_, ?_, ?_⟩
    · constructor <;> intro h <;> nlinarith
    · unfold scalarAffineKernel
      constructor <;> intro h <;> nlinarith
    · constructor <;> intro h <;> nlinarith
    · unfold scalarAffineKernel
      constructor <;> intro h <;> nlinarith

/-- **Theorem 2a (`monotonic_scalar_cannot_isolate_middle_key`)**:
For strictly ordered keys `k₁ < k_m < k₃` and ANY affine scalar parameters `a, b : ℝ`,
it is impossible for the middle key `k_m` to strictly dominate both endpoints simultaneously. -/
theorem monotonic_scalar_cannot_isolate_middle_key (k₁ k_m k₃ a b : ℝ)
    (h1 : k₁ < k_m) (h2 : k_m < k₃) :
    ¬ (scalarAffineKernel a b k₁ < scalarAffineKernel a b k_m ∧
       scalarAffineKernel a b k₃ < scalarAffineKernel a b k_m) := by
  unfold scalarAffineKernel
  rintro ⟨hlt1, hlt2⟩
  rcases le_or_gt 0 a with ha | ha
  · have hmul : a * k_m ≤ a * k₃ := mul_le_mul_of_nonneg_left (le_of_lt h2) ha
    linarith
  · have hmul : a * k_m ≤ a * k₁ := mul_le_mul_of_nonpos_left (le_of_lt h1) (le_of_lt ha)
    linarith

/-- **Theorem 2b (`monotonic_scalar_cannot_isolate_middle_key_finset`)**:
Finite-set generalization: for any key `m ∈ s` strictly between some `i₁ ∈ s` (`k i₁ < k m`)
and `i₃ ∈ s` (`k m < k i₃`), and for ANY `a, b : ℝ`, there exists `j ∈ s` with `j ≠ m`
and `a * k m + b ≤ a * k j + b`. -/
theorem monotonic_scalar_cannot_isolate_middle_key_finset
    {ι : Type*} (s : Finset ι) (k : ι → ℝ) (m : ι) (_hm : m ∈ s)
    (hlo : ∃ i₁ ∈ s, k i₁ < k m) (hhi : ∃ i₃ ∈ s, k m < k i₃) (a b : ℝ) :
    ∃ j ∈ s, j ≠ m ∧ scalarAffineKernel a b (k m) ≤ scalarAffineKernel a b (k j) := by
  unfold scalarAffineKernel
  rcases le_or_gt 0 a with ha | ha
  · rcases hhi with ⟨i₃, hi₃, hkm⟩
    have hne : i₃ ≠ m := fun heq => by subst heq; exact lt_irrefl _ hkm
    refine ⟨i₃, hi₃, hne, ?_⟩
    have : a * k m ≤ a * k i₃ := mul_le_mul_of_nonneg_left (le_of_lt hkm) ha
    linarith
  · rcases hlo with ⟨i₁, hi₁, hkm⟩
    have hne : i₁ ≠ m := fun heq => by subst heq; exact lt_irrefl _ hkm
    refine ⟨i₁, hi₁, hne, ?_⟩
    have : a * k m ≤ a * k i₁ := mul_le_mul_of_nonpos_left (le_of_lt hkm) (le_of_lt ha)
    linarith

/-! ### 4. 1D Metric Band-Pass Isolation & Softmax Spillover Bound -/

/-- **Theorem 3a (`metric_1d_isolates_any_target_key`)**:
For `metric1DKernel γ q k = -γ * (q - k)^2` with `γ > 0`, querying at `q = k t` gives score `0`
at the target and strictly negative score `< 0` at every distinct key `k j ≠ k t`. -/
theorem metric_1d_isolates_any_target_key {ι : Type*} (k : ι → ℝ) (t : ι) (γ : ℝ)
    (hγ : 0 < γ) :
    metric1DKernel γ (k t) (k t) = 0 ∧
    (∀ j : ι, k j ≠ k t → metric1DKernel γ (k t) (k j) < metric1DKernel γ (k t) (k t)) := by
  refine ⟨metric1DKernel_self γ (k t), ?_⟩
  intro j hne
  rw [metric1DKernel_self]
  unfold metric1DKernel
  have hdiff : k t - k j ≠ 0 := sub_ne_zero.mpr (Ne.symm hne)
  have hsq : 0 < (k t - k j) ^ 2 := sq_pos_of_ne_zero hdiff
  nlinarith

/-- **Theorem 3b (`metric_1d_jitter_isolation`)**:
Under key separation `δ ≤ |k t - k j|` for all `j ≠ t` and query jitter `|q - k t| < δ / 2`,
the 1D metric kernel strictly isolates target `t` over every `j ≠ t`. -/
theorem metric_1d_jitter_isolation {ι : Type*} (k : ι → ℝ) (t : ι) (γ δ q : ℝ)
    (hγ : 0 < γ) (_hδ : 0 < δ) (hjit : |q - k t| < δ / 2)
    (hsep : ∀ j : ι, j ≠ t → δ ≤ |k t - k j|) :
    ∀ j : ι, j ≠ t → metric1DKernel γ q (k j) < metric1DKernel γ q (k t) := by
  intro j hj
  have htri : |k t - k j| ≤ |k t - q| + |q - k j| := by
    have heq : k t - k j = (k t - q) + (q - k j) := by ring
    rw [heq]
    exact abs_add_le (k t - q) (q - k j)
  have hsym : |k t - q| = |q - k t| := abs_sub_comm (k t) q
  have hkj : δ ≤ |k t - k j| := hsep j hj
  have hqkj : |q - k t| < |q - k j| := by linarith
  have hsq : (q - k t) ^ 2 < (q - k j) ^ 2 := by
    have h1 : |q - k t| ^ 2 < |q - k j| ^ 2 := by
      have hnn : 0 ≤ |q - k t| := abs_nonneg _
      nlinarith
    simpa [sq_abs] using h1
  unfold metric1DKernel
  nlinarith

/-- **Theorem 4 (`metric_1d_softmax_spillover_bound`)**:
Exact soft-softmax readout leakage bound for `N ≥ 1` keys separated by `|k j - k t| ≥ δ > 0`
(`j ≠ t`), `γ ≥ 0`, and value spread `|v j - v t| ≤ M_val`:
`|metricSoftReadout γ (k t) k v - v t| ≤ M_val * (((N : ℝ) - 1) * exp (-γ δ^2) / (1 + ((N : ℝ) - 1) * exp (-γ δ^2)))`. -/
theorem metric_1d_softmax_spillover_bound
    {N : ℕ} (hN : 1 ≤ N) (t : Fin N) (k v : Fin N → ℝ) (γ δ M_val : ℝ)
    (hγ : 0 ≤ γ) (hδ : 0 < δ) (hM : 0 ≤ M_val)
    (hsep : ∀ j : Fin N, j ≠ t → δ ≤ |k j - k t|)
    (hval : ∀ j : Fin N, j ≠ t → |v j - v t| ≤ M_val) :
    |metricSoftReadout γ (k t) k v - v t| ≤
      M_val * (((N : ℝ) - 1) * Real.exp (-γ * δ ^ 2) /
        (1 + ((N : ℝ) - 1) * Real.exp (-γ * δ ^ 2))) := by
  have : NeZero N := ⟨Nat.ne_of_gt hN⟩
  let E : Fin N → ℝ := fun j => metric1DKernel γ (k t) (k j)
  have hEt : E t = 0 := metric1DKernel_self γ (k t)
  have hsum1 : ∑ i : Fin N, softmaxWeight E i = 1 := softmaxWeight_sum_eq_one E
  have hdecomp : metricSoftReadout γ (k t) k v - v t =
      ∑ i : Fin N, softmaxWeight E i * (v i - v t) := by
    unfold metricSoftReadout
    calc
      (∑ i : Fin N, softmaxWeight E i * v i) - v t
          = (∑ i : Fin N, softmaxWeight E i * v i) -
              (∑ i : Fin N, softmaxWeight E i) * v t := by rw [hsum1, one_mul]
      _ = (∑ i : Fin N, softmaxWeight E i * v i) -
            ∑ i : Fin N, softmaxWeight E i * v t := by rw [Finset.sum_mul]
      _ = ∑ i : Fin N, (softmaxWeight E i * v i - softmaxWeight E i * v t) := by
            rw [← Finset.sum_sub_distrib]
      _ = ∑ i : Fin N, softmaxWeight E i * (v i - v t) := by
            refine Finset.sum_congr rfl (fun i _ => ?_)
            ring
  have herase : ∑ i : Fin N, softmaxWeight E i * (v i - v t) =
      ∑ i ∈ Finset.univ.erase t, softmaxWeight E i * (v i - v t) := by
    have hsplit := Finset.add_sum_erase Finset.univ
      (fun i => softmaxWeight E i * (v i - v t)) (Finset.mem_univ t)
    have hzero : softmaxWeight E t * (v t - v t) = 0 := by ring
    linarith
  rw [hdecomp, herase]
  let s : ℝ := ∑ j ∈ Finset.univ.erase t, Real.exp (E j)
  have hs_nonneg : 0 ≤ s := Finset.sum_nonneg (fun j _ => le_of_lt (Real.exp_pos (E j)))
  have hden_eq : ∑ j : Fin N, Real.exp (E j) = 1 + s := by
    have hsplit := Finset.add_sum_erase Finset.univ (fun j => Real.exp (E j)) (Finset.mem_univ t)
    have hexpt : Real.exp (E t) = 1 := by rw [hEt, Real.exp_zero]
    linarith
  have hstep1 :
      |∑ i ∈ Finset.univ.erase t, softmaxWeight E i * (v i - v t)| ≤
        M_val * ∑ i ∈ Finset.univ.erase t, softmaxWeight E i := by
    calc
      |∑ i ∈ Finset.univ.erase t, softmaxWeight E i * (v i - v t)|
          ≤ ∑ i ∈ Finset.univ.erase t, |softmaxWeight E i * (v i - v t)| :=
            Finset.abs_sum_le_sum_abs _ _
      _ = ∑ i ∈ Finset.univ.erase t, softmaxWeight E i * |v i - v t| := by
            refine Finset.sum_congr rfl (fun i _ => ?_)
            rw [abs_mul, abs_of_nonneg (softmaxWeight_nonneg E i)]
      _ ≤ ∑ i ∈ Finset.univ.erase t, softmaxWeight E i * M_val := by
            refine Finset.sum_le_sum (fun i hi => ?_)
            have hne : i ≠ t := (Finset.mem_erase.mp hi).1
            exact mul_le_mul_of_nonneg_left (hval i hne) (softmaxWeight_nonneg E i)
      _ = (∑ i ∈ Finset.univ.erase t, softmaxWeight E i) * M_val := by
            rw [← Finset.sum_mul]
      _ = M_val * ∑ i ∈ Finset.univ.erase t, softmaxWeight E i := by ring
  have hsw_sum : ∑ i ∈ Finset.univ.erase t, softmaxWeight E i = s / (1 + s) := by
    unfold softmaxWeight
    rw [sum_div_const, hden_eq]
  have hs_le : s ≤ ((N : ℝ) - 1) * Real.exp (-γ * δ ^ 2) := by
    have hterm : ∀ j ∈ Finset.univ.erase t, Real.exp (E j) ≤ Real.exp (-γ * δ ^ 2) := by
      intro j hj
      have hne : j ≠ t := (Finset.mem_erase.mp hj).1
      have hkj : δ ≤ |k j - k t| := hsep j hne
      have hsq : δ ^ 2 ≤ (k t - k j) ^ 2 := by
        have h1 : δ ^ 2 ≤ |k j - k t| ^ 2 := by
          have hδ0 : 0 ≤ δ := le_of_lt hδ
          nlinarith
        have h2 : |k j - k t| ^ 2 = (k t - k j) ^ 2 := by
          rw [abs_sub_comm, sq_abs]
        linarith
      have hEj : E j ≤ -γ * δ ^ 2 := by
        change -γ * (k t - k j) ^ 2 ≤ -γ * δ ^ 2
        nlinarith
      exact Real.exp_le_exp.mpr hEj
    have hsum_le : s ≤ ∑ _j ∈ Finset.univ.erase t, Real.exp (-γ * δ ^ 2) :=
      Finset.sum_le_sum hterm
    have hcard : (Finset.univ.erase t).card = N - 1 := by
      rw [Finset.card_erase_of_mem (Finset.mem_univ t), Finset.card_fin]
    have hconst : ∑ _j ∈ Finset.univ.erase t, Real.exp (-γ * δ ^ 2) =
        ((N : ℝ) - 1) * Real.exp (-γ * δ ^ 2) := by
      rw [Finset.sum_const, nsmul_eq_mul, hcard, Nat.cast_sub hN, Nat.cast_one]
    linarith
  let u : ℝ := ((N : ℝ) - 1) * Real.exp (-γ * δ ^ 2)
  have hu_nonneg : 0 ≤ u := by
    have hN1 : (0 : ℝ) ≤ (N : ℝ) - 1 := by
      have : (1 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
      linarith
    have hexp : 0 ≤ Real.exp (-γ * δ ^ 2) := le_of_lt (Real.exp_pos _)
    exact mul_nonneg hN1 hexp
  have hfrac : s / (1 + s) ≤ u / (1 + u) := by
    rw [div_le_div_iff₀ (by linarith) (by linarith)]
    linarith
  calc
    |∑ i ∈ Finset.univ.erase t, softmaxWeight E i * (v i - v t)|
        ≤ M_val * ∑ i ∈ Finset.univ.erase t, softmaxWeight E i := hstep1
    _ = M_val * (s / (1 + s)) := by rw [hsw_sum]
    _ ≤ M_val * (u / (1 + u)) := mul_le_mul_of_nonneg_left hfrac hM

/-! ### 5. Temporal State Collisions, LIF Contraction & Surprise-Gate Separation -/

/-- **Theorem 5 (`markov_collision_indistinguishability`)**:
Any memoryless readout `G : U → Y` and 1st-order Markov transition `F : Z → U → Z'`
identically collapse colliding pairs `(zA = zB, uA = uB)` even when prior histories `HA ≠ HB`
are strictly distinct. -/
theorem markov_collision_indistinguishability
    {Hist U Z Y Z' : Type*}
    (G : U → Y) (F : Z → U → Z')
    (state : Hist → Z) (obs : Hist → U)
    (HA HB : Hist) (hH : HA ≠ HB)
    (hz : state HA = state HB) (hu : obs HA = obs HB) :
    HA ≠ HB ∧ G (obs HA) = G (obs HB) ∧ F (state HA) (obs HA) = F (state HB) (obs HB) := by
  refine ⟨hH, ?_, ?_⟩
  · rw [hu]
  · rw [hz, hu]

/-- **Theorem 6 (`lif_1d_collision_contraction`)**:
For 1D contracting LIF dynamics `lifStep lam dt I z u = lam * z + dt * I u` with
`0 ≤ lam < 1` under identical probe `u`:
1. Exact contraction ratio: `|z'_A - z'_B| = lam * |zA - zB|`.
2. Strict contraction on distinct states: `zA ≠ zB → |z'_A - z'_B| < |zA - zB|`.
3. `δ`-collision contraction: `|zA - zB| < δ → |z'_A - z'_B| < δ ∧ |z'_A - z'_B| ≤ lam * δ`.
4. General 1D Lipschitz contraction bound for any `F : ℝ → U → ℝ` with Lipschitz constant `lam`. -/
theorem lif_1d_collision_contraction
    {U : Type*} (lam dt : ℝ) (I : U → ℝ)
    (h0 : 0 ≤ lam) (h1 : lam < 1) (zA zB : ℝ) (u : U) (δ : ℝ) :
    |lifStep lam dt I zA u - lifStep lam dt I zB u| = lam * |zA - zB| ∧
    (zA ≠ zB → |lifStep lam dt I zA u - lifStep lam dt I zB u| < |zA - zB|) ∧
    (|zA - zB| < δ →
      |lifStep lam dt I zA u - lifStep lam dt I zB u| < δ ∧
      |lifStep lam dt I zA u - lifStep lam dt I zB u| ≤ lam * δ) ∧
    (∀ (F : ℝ → U → ℝ),
      (∀ x y, |F x u - F y u| ≤ lam * |x - y|) →
      |F zA u - F zB u| ≤ lam * |zA - zB|) := by
  have hexact : |lifStep lam dt I zA u - lifStep lam dt I zB u| = lam * |zA - zB| := by
    unfold lifStep
    have hdiff : lam * zA + dt * I u - (lam * zB + dt * I u) = lam * (zA - zB) := by ring
    rw [hdiff, abs_mul, abs_of_nonneg h0]
  refine ⟨hexact, ?_, ?_, ?_⟩
  · intro hne
    rw [hexact]
    have hpos : 0 < |zA - zB| := abs_pos.mpr (sub_ne_zero.mpr hne)
    nlinarith
  · intro hlt
    rw [hexact]
    have hnn : 0 ≤ |zA - zB| := abs_nonneg _
    constructor
    · nlinarith
    · exact mul_le_mul_of_nonneg_left (le_of_lt hlt) h0
  · intro F hLip
    exact hLip zA zB

/-- Helper: construction of an acute-shock window `H_A` and constant-adapted window `H_B`
for any `W ≥ 2`, `0 ≤ eps`, `u_T : ℝ`, both sharing final probe `u_T`. -/
def shockWindowWitness (W : ℕ) [NeZero W] (u_T eps : ℝ) : Fin W → ℝ :=
  fun i => if i = lastIndex W then u_T else u_T - (W : ℝ) * (eps + 1)

def adaptedWindowWitness (W : ℕ) (u_T : ℝ) : Fin W → ℝ :=
  fun _ => u_T

lemma shockWindowWitness_last {W : ℕ} [NeZero W] (u_T eps : ℝ) :
    shockWindowWitness W u_T eps (lastIndex W) = u_T := by
  simp [shockWindowWitness]

lemma adaptedWindowWitness_last {W : ℕ} [NeZero W] (u_T : ℝ) :
    adaptedWindowWitness W u_T (lastIndex W) = u_T := rfl

lemma adaptedWindowWitness_mean {W : ℕ} (hW : 1 ≤ W) (u_T : ℝ) :
    windowMean (adaptedWindowWitness W u_T) = u_T := by
  unfold windowMean adaptedWindowWitness
  have hWpos : (W : ℝ) ≠ 0 := by exact_mod_cast Nat.ne_of_gt hW
  rw [Finset.sum_const, Finset.card_fin, nsmul_eq_mul]
  field_simp [hWpos]

lemma adaptedWindowWitness_surprise_zero {W : ℕ} [NeZero W] (u_T eps : ℝ) (heps : 0 ≤ eps) :
    rectifiedSurprise (adaptedWindowWitness W u_T) eps = 0 := by
  unfold rectifiedSurprise
  rw [adaptedWindowWitness_last, adaptedWindowWitness_mean (NeZero.pos W)]
  have hle : u_T - u_T - eps ≤ 0 := by linarith
  exact max_eq_left hle

lemma shockWindowWitness_mean {W : ℕ} [NeZero W] (u_T eps : ℝ) :
    windowMean (shockWindowWitness W u_T eps) = u_T - ((W : ℝ) - 1) * (eps + 1) := by
  unfold windowMean shockWindowWitness
  have hWpos : (W : ℝ) ≠ 0 := by exact_mod_cast Nat.ne_of_gt (NeZero.pos W)
  have hsplit := Finset.add_sum_erase Finset.univ
    (fun i : Fin W => if i = lastIndex W then u_T else u_T - (W : ℝ) * (eps + 1))
    (Finset.mem_univ (lastIndex W))
  have hfirst : (if lastIndex W = lastIndex W then u_T else u_T - (W : ℝ) * (eps + 1)) = u_T := by
    simp
  have hrest :
      (∑ i ∈ Finset.univ.erase (lastIndex W),
        if i = lastIndex W then u_T else u_T - (W : ℝ) * (eps + 1)) =
      ((W : ℝ) - 1) * (u_T - (W : ℝ) * (eps + 1)) := by
    have hcongr :
        ∑ i ∈ Finset.univ.erase (lastIndex W),
          (if i = lastIndex W then u_T else u_T - (W : ℝ) * (eps + 1)) =
        ∑ _i ∈ Finset.univ.erase (lastIndex W), (u_T - (W : ℝ) * (eps + 1)) := by
      refine Finset.sum_congr rfl (fun i hi => ?_)
      have hne : i ≠ lastIndex W := (Finset.mem_erase.mp hi).1
      simp [hne]
    rw [hcongr, Finset.sum_const, nsmul_eq_mul,
      Finset.card_erase_of_mem (Finset.mem_univ (lastIndex W)), Finset.card_fin,
      Nat.cast_sub (NeZero.pos W), Nat.cast_one]
  rw [← hsplit, hfirst, hrest]
  field_simp [hWpos]
  ring

lemma shockWindowWitness_surprise_pos {W : ℕ} [NeZero W] (hW2 : 2 ≤ W) (u_T eps : ℝ)
    (heps : 0 ≤ eps) :
    0 < rectifiedSurprise (shockWindowWitness W u_T eps) eps := by
  unfold rectifiedSurprise
  rw [shockWindowWitness_last, shockWindowWitness_mean]
  have hW2r : (2 : ℝ) ≤ (W : ℝ) := by exact_mod_cast hW2
  have hgap : 1 ≤ ((W : ℝ) - 1) * (eps + 1) - eps := by nlinarith
  have hpos : 0 < u_T - (u_T - ((W : ℝ) - 1) * (eps + 1)) - eps := by linarith
  exact lt_of_lt_of_le hpos (le_max_right _ _)

lemma tanWindowStep_eq_mul_of_surprise_zero {W : ℕ} [NeZero W]
    (lam dt alpha wS eps : ℝ) (ctx : (Fin W → ℝ) → ℝ) (z : ℝ) (H : Fin W → ℝ)
    (hS : rectifiedSurprise H eps = 0) :
    tanWindowStep lam dt alpha wS eps ctx z H = lam * z := by
  unfold tanWindowStep
  rw [hS, mul_zero, tanhR_zero]
  ring

lemma tanWindowStep_sep_of_surprises {W : ℕ} [NeZero W]
    (lam dt alpha wS eps : ℝ) (ctx : (Fin W → ℝ) → ℝ) (zA zB : ℝ)
    (H_A H_B : Fin W → ℝ)
    (hz : zA = zB)
    (hSA : 0 < rectifiedSurprise H_A eps)
    (hSB : rectifiedSurprise H_B eps = 0)
    (hdt : dt ≠ 0) (halpha : alpha ≠ 0) (hwS : wS ≠ 0) (hctx : ctx H_A ≠ 0) :
    tanWindowStep lam dt alpha wS eps ctx zA H_A ≠
      tanWindowStep lam dt alpha wS eps ctx zB H_B ∧
    0 < |tanWindowStep lam dt alpha wS eps ctx zA H_A -
           tanWindowStep lam dt alpha wS eps ctx zB H_B| := by
  have hstepB : tanWindowStep lam dt alpha wS eps ctx zB H_B = lam * zA := by
    rw [tanWindowStep_eq_mul_of_surprise_zero lam dt alpha wS eps ctx zB H_B hSB, hz]
  have hdiff :
      tanWindowStep lam dt alpha wS eps ctx zA H_A -
        tanWindowStep lam dt alpha wS eps ctx zB H_B =
      dt * alpha * tanhR (wS * rectifiedSurprise H_A eps) * ctx H_A := by
    rw [hstepB]
    unfold tanWindowStep
    ring
  have htanh : tanhR (wS * rectifiedSurprise H_A eps) ≠ 0 :=
    tanhR_ne_zero_of_ne_zero (mul_ne_zero hwS (ne_of_gt hSA))
  have hne_diff :
      dt * alpha * tanhR (wS * rectifiedSurprise H_A eps) * ctx H_A ≠ 0 :=
    mul_ne_zero (mul_ne_zero (mul_ne_zero hdt halpha) htanh) hctx
  have hne : tanWindowStep lam dt alpha wS eps ctx zA H_A ≠
      tanWindowStep lam dt alpha wS eps ctx zB H_B := by
    intro heq
    apply hne_diff
    rw [← hdiff, heq, sub_self]
  refine ⟨hne, ?_⟩
  rw [hdiff]
  exact abs_pos.mpr hne_diff

/-- **Theorem 7 (`surprise_gate_degenerates_at_W1`)**:
- **Part 1 (`W = 1` degeneracy):** For `W = 1`, ANY window `H : Fin 1 → ℝ`, and `0 ≤ eps`,
  `windowMean H = H 0`, `rectifiedSurprise H eps = 0`, `symSurprise H eps = 0`,
  `tanhR (wS * rectifiedSurprise H eps) = 0`, `tanWindowStep lam dt alpha wS eps ctx z H = lam * z`,
  and any colliding pair `(zA = zB, H_A 0 = H_B 0)` is indistinguishable.
- **Part 2 (`W ≥ 2` separation):** For any `W ≥ 2`, `0 ≤ eps`, `wS ≠ 0`, `dt ≠ 0`, `alpha ≠ 0`:
  (a) Any colliding pair `(zA = zB = z, H_A last = H_B last)` whose history means cross threshold
  (`H_A last - windowMean H_A > eps` and `H_B last - windowMean H_B ≤ eps`) with `ctx H_A ≠ 0`
  is strictly separated by `tanWindowStep`; and
  (b) For every `u_T, z : ℝ` and any `ctx` nonvanishing on `u_T`-final windows, explicit colliding
  windows `H_A, H_B : Fin W → ℝ` exist witnessing strict separation. -/
theorem surprise_gate_degenerates_at_W1 :
    (∀ (H : Fin 1 → ℝ) (eps lam dt alpha wS z : ℝ) (ctx : (Fin 1 → ℝ) → ℝ),
      0 ≤ eps →
      windowMean H = H 0 ∧
      rectifiedSurprise H eps = 0 ∧
      symSurprise H eps = 0 ∧
      tanhR (wS * rectifiedSurprise H eps) = 0 ∧
      tanWindowStep lam dt alpha wS eps ctx z H = lam * z) ∧
    (∀ (H_A H_B : Fin 1 → ℝ) (eps lam dt alpha wS zA zB : ℝ) (ctx : (Fin 1 → ℝ) → ℝ),
      0 ≤ eps → zA = zB → H_A 0 = H_B 0 →
      tanWindowStep lam dt alpha wS eps ctx zA H_A =
        tanWindowStep lam dt alpha wS eps ctx zB H_B) ∧
    (∀ (W : ℕ) [NeZero W], 2 ≤ W →
      ∀ (eps lam dt alpha wS z : ℝ) (ctx : (Fin W → ℝ) → ℝ),
        0 ≤ eps → dt ≠ 0 → alpha ≠ 0 → wS ≠ 0 →
        (∀ (H_A H_B : Fin W → ℝ),
          H_A (lastIndex W) = H_B (lastIndex W) →
          eps < H_A (lastIndex W) - windowMean H_A →
          H_B (lastIndex W) - windowMean H_B ≤ eps →
          ctx H_A ≠ 0 →
          tanWindowStep lam dt alpha wS eps ctx z H_A ≠
            tanWindowStep lam dt alpha wS eps ctx z H_B ∧
          0 < |tanWindowStep lam dt alpha wS eps ctx z H_A -
                 tanWindowStep lam dt alpha wS eps ctx z H_B|) ∧
        (∀ (u_T : ℝ), (∀ H : Fin W → ℝ, H (lastIndex W) = u_T → ctx H ≠ 0) →
          ∃ H_A H_B : Fin W → ℝ,
            H_A (lastIndex W) = u_T ∧ H_B (lastIndex W) = u_T ∧
            0 < rectifiedSurprise H_A eps ∧
            rectifiedSurprise H_B eps = 0 ∧
            tanWindowStep lam dt alpha wS eps ctx z H_A ≠
              tanWindowStep lam dt alpha wS eps ctx z H_B)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro H eps lam dt alpha wS z ctx heps
    have hmean : windowMean H = H 0 := windowMean_fin_one H
    have hrect : rectifiedSurprise H eps = 0 := by
      unfold rectifiedSurprise
      rw [lastIndex_fin_one, hmean]
      exact max_eq_left (by linarith)
    have hsym : symSurprise H eps = 0 := by
      unfold symSurprise
      rw [lastIndex_fin_one, hmean, sub_self, abs_zero]
      exact max_eq_left (by linarith)
    have htanh : tanhR (wS * rectifiedSurprise H eps) = 0 := by
      rw [hrect, mul_zero, tanhR_zero]
    have hstep : tanWindowStep lam dt alpha wS eps ctx z H = lam * z :=
      tanWindowStep_eq_mul_of_surprise_zero lam dt alpha wS eps ctx z H hrect
    exact ⟨hmean, hrect, hsym, htanh, hstep⟩
  · intro H_A H_B eps lam dt alpha wS zA zB ctx heps hz _h0
    have hrectA : rectifiedSurprise H_A eps = 0 := by
      unfold rectifiedSurprise
      rw [lastIndex_fin_one, windowMean_fin_one]
      exact max_eq_left (by linarith)
    have hrectB : rectifiedSurprise H_B eps = 0 := by
      unfold rectifiedSurprise
      rw [lastIndex_fin_one, windowMean_fin_one]
      exact max_eq_left (by linarith)
    rw [tanWindowStep_eq_mul_of_surprise_zero lam dt alpha wS eps ctx zA H_A hrectA,
      tanWindowStep_eq_mul_of_surprise_zero lam dt alpha wS eps ctx zB H_B hrectB, hz]
  · intro W _ hW2 eps lam dt alpha wS z ctx heps hdt halpha hwS
    constructor
    · intro H_A H_B _hlast hA hB hctx
      have hSA : 0 < rectifiedSurprise H_A eps := by
        unfold rectifiedSurprise
        exact lt_of_lt_of_le (by linarith) (le_max_right _ _)
      have hSB : rectifiedSurprise H_B eps = 0 := by
        unfold rectifiedSurprise
        exact max_eq_left (by linarith)
      exact tanWindowStep_sep_of_surprises lam dt alpha wS eps ctx z z H_A H_B
        rfl hSA hSB hdt halpha hwS hctx
    · intro u_T hctx
      refine ⟨shockWindowWitness W u_T eps, adaptedWindowWitness W u_T,
        shockWindowWitness_last u_T eps, adaptedWindowWitness_last u_T,
        shockWindowWitness_surprise_pos hW2 u_T eps heps,
        adaptedWindowWitness_surprise_zero u_T eps heps, ?_⟩
      have hsep := tanWindowStep_sep_of_surprises lam dt alpha wS eps ctx z z
        (shockWindowWitness W u_T eps) (adaptedWindowWitness W u_T) rfl
        (shockWindowWitness_surprise_pos hW2 u_T eps heps)
        (adaptedWindowWitness_surprise_zero u_T eps heps)
        hdt halpha hwS (hctx _ (shockWindowWitness_last u_T eps))
      exact hsep.1

/-- **Theorem 8 (`tan_window_collision_separation`)**:
Dual-regime characterization of `tanWindowStep`:
1. **Predictive Silence (`S_A = S_B = 0`)**: With dissipative contraction `0 ≤ lam < 1`,
   `tanWindowStep` contracts colliding latent states by exact factor `lam` (`|z'_A - z'_B| = lam * |zA - zB|`,
   strict contraction when `zA ≠ zB`, and exact collapse when `zA = zB`).
2. **Shock Separation (`W ≥ 2`)**: Colliding states `(zA = zB, H_A last = H_B last)` whose history
   means cross the threshold (`H_A last - μ_A > eps`, `H_B last - μ_B ≤ eps`, `ctx H_A ≠ 0`) are
   strictly separated (`tanWindowStep ... zA H_A ≠ tanWindowStep ... zB H_B`), with constructive
   non-vacuous witnesses for every `W ≥ 2`. -/
theorem tan_window_collision_separation :
    (∀ (W : ℕ) [NeZero W] (lam dt alpha wS eps : ℝ) (ctx : (Fin W → ℝ) → ℝ)
      (zA zB : ℝ) (H_A H_B : Fin W → ℝ),
      0 ≤ lam → lam < 1 →
      rectifiedSurprise H_A eps = 0 →
      rectifiedSurprise H_B eps = 0 →
      |tanWindowStep lam dt alpha wS eps ctx zA H_A -
       tanWindowStep lam dt alpha wS eps ctx zB H_B| = lam * |zA - zB| ∧
      (zA ≠ zB →
        |tanWindowStep lam dt alpha wS eps ctx zA H_A -
         tanWindowStep lam dt alpha wS eps ctx zB H_B| < |zA - zB|) ∧
      (zA = zB →
        tanWindowStep lam dt alpha wS eps ctx zA H_A =
          tanWindowStep lam dt alpha wS eps ctx zB H_B)) ∧
    (∀ (W : ℕ) [NeZero W], 2 ≤ W →
      ∀ (lam dt alpha wS eps : ℝ) (ctx : (Fin W → ℝ) → ℝ)
        (zA zB : ℝ) (H_A H_B : Fin W → ℝ),
        zA = zB →
        H_A (lastIndex W) = H_B (lastIndex W) →
        eps < H_A (lastIndex W) - windowMean H_A →
        H_B (lastIndex W) - windowMean H_B ≤ eps →
        dt ≠ 0 → alpha ≠ 0 → wS ≠ 0 → ctx H_A ≠ 0 →
        tanWindowStep lam dt alpha wS eps ctx zA H_A ≠
          tanWindowStep lam dt alpha wS eps ctx zB H_B ∧
        0 < |tanWindowStep lam dt alpha wS eps ctx zA H_A -
               tanWindowStep lam dt alpha wS eps ctx zB H_B|) ∧
    (∀ (W : ℕ) [NeZero W], 2 ≤ W →
      ∀ (lam dt alpha wS eps z u_T : ℝ) (ctx : (Fin W → ℝ) → ℝ),
        0 ≤ eps → dt ≠ 0 → alpha ≠ 0 → wS ≠ 0 →
        (∀ H : Fin W → ℝ, H (lastIndex W) = u_T → ctx H ≠ 0) →
        ∃ H_A H_B : Fin W → ℝ,
          H_A (lastIndex W) = u_T ∧ H_B (lastIndex W) = u_T ∧
          0 < rectifiedSurprise H_A eps ∧
          rectifiedSurprise H_B eps = 0 ∧
          tanWindowStep lam dt alpha wS eps ctx z H_A ≠
            tanWindowStep lam dt alpha wS eps ctx z H_B) := by
  refine ⟨?_, ?_, ?_⟩
  · intro W _ lam dt alpha wS eps ctx zA zB H_A H_B hlam0 hlam1 hSA hSB
    have hA := tanWindowStep_eq_mul_of_surprise_zero lam dt alpha wS eps ctx zA H_A hSA
    have hB := tanWindowStep_eq_mul_of_surprise_zero lam dt alpha wS eps ctx zB H_B hSB
    have hexact :
        |tanWindowStep lam dt alpha wS eps ctx zA H_A -
         tanWindowStep lam dt alpha wS eps ctx zB H_B| = lam * |zA - zB| := by
      rw [hA, hB, ← mul_sub, abs_mul, abs_of_nonneg hlam0]
    refine ⟨hexact, ?_, ?_⟩
    · intro hne
      rw [hexact]
      have hpos : 0 < |zA - zB| := abs_pos.mpr (sub_ne_zero.mpr hne)
      nlinarith
    · intro hz
      rw [hA, hB, hz]
  · intro W _ _hW2 lam dt alpha wS eps ctx zA zB H_A H_B hz _hlast hA hB hdt halpha hwS hctx
    have hSA : 0 < rectifiedSurprise H_A eps := by
      unfold rectifiedSurprise
      exact lt_of_lt_of_le (by linarith) (le_max_right _ _)
    have hSB : rectifiedSurprise H_B eps = 0 := by
      unfold rectifiedSurprise
      exact max_eq_left (by linarith)
    exact tanWindowStep_sep_of_surprises lam dt alpha wS eps ctx zA zB H_A H_B
      hz hSA hSB hdt halpha hwS hctx
  · intro W _ hW2 lam dt alpha wS eps z u_T ctx heps hdt halpha hwS hctx
    refine ⟨shockWindowWitness W u_T eps, adaptedWindowWitness W u_T,
      shockWindowWitness_last u_T eps, adaptedWindowWitness_last u_T,
      shockWindowWitness_surprise_pos hW2 u_T eps heps,
      adaptedWindowWitness_surprise_zero u_T eps heps, ?_⟩
    have hsep := tanWindowStep_sep_of_surprises lam dt alpha wS eps ctx z z
      (shockWindowWitness W u_T eps) (adaptedWindowWitness W u_T) rfl
      (shockWindowWitness_surprise_pos hW2 u_T eps heps)
      (adaptedWindowWitness_surprise_zero u_T eps heps)
      hdt halpha hwS (hctx _ (shockWindowWitness_last u_T eps))
    exact hsep.1

/-! ### 6. Kernel Axiom Audit (`propext`, `Classical.choice`, `Quot.sound` ONLY) -/

#print axioms scalar_kernel_order_locking
#print axioms monotonic_scalar_cannot_isolate_middle_key
#print axioms monotonic_scalar_cannot_isolate_middle_key_finset
#print axioms metric_1d_isolates_any_target_key
#print axioms metric_1d_jitter_isolation
#print axioms metric_1d_softmax_spillover_bound
#print axioms markov_collision_indistinguishability
#print axioms lif_1d_collision_contraction
#print axioms surprise_gate_degenerates_at_W1
#print axioms tan_window_collision_separation

end TANTissue.Expressivity
