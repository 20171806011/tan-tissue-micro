import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.GCongr

/-!
# Module 9: Finite-Precision Numerical Refinement & Cross-Backend Equivalence (`TANTissue.NumericalRefinement`)

Bridges exact real-number theorems to finite-precision floating-point implementations
(PyTorch FP32 / Numba FP32 / JavaScript Float64) in `tan-tissue-micro`:

1. `fp_exp_euler_perturbed_bound`:
   Perturbed Exponential-Euler invariant ball under per-step rounding `|eta n| ≤ delta_fp`.
2. `fp_patankar_perturbed_box_bound`:
   Patankar-IMEX perturbed box stability, contraction bounds, `clampNonneg` 1-Lipschitzness,
   abstract multi-step error accumulation, and coupled exact vs. clamped-FP trajectory bounds.
3. `lipschitz_multistep_equivalence_bound`:
   Discrete Gronwall / Lipschitz multi-step equivalence across backends (`0 ≤ L, L ≠ 1`,
   strict contraction `0 ≤ L < 1`, and concrete `numba_vs_M3` instantiation `L = 1/2`,
   `delta_step ≤ 1e-6 → ≤ 2e-6 < 1e-5`).
4. `max_subtracted_softmax_shift_invariant` & `max_subtracted_softmax_sum_one_and_pos`:
   Exact shift invariance, overflow safety `exp(s_j - m) ∈ (0, 1]`, denominator `≥ 1`,
   and simplex normalization for max-subtracted softmax (plus `maxLogit` corollary).
5. `reg_distance_pos_and_unit_direction`:
   Strict positivity (including cell overlap `dx = dy = 0`) and strict unit-direction bounds
   for `r_reg(dx, dy) = sqrt(dx^2 + dy^2 + eps1) + eps2` and default `(1e-16, 1e-8)`.
-/

namespace TANTissue.NumericalRefinement

open scoped BigOperators

/-! ### 1. Finite-Precision Perturbed Exponential-Euler Invariant Ball -/

/-- Single perturbed Exponential-Euler step (`models.py:197-212`, `tan_engine.js:287-310`). -/
noncomputable def perturbedExpEulerStep (dt lam alpha z phi eta : ℝ) : ℝ :=
  Real.exp (-lam * dt) * z + ((1 - Real.exp (-lam * dt)) / lam) * alpha * phi + eta

/-- Perturbed Exponential-Euler trajectory on `ℕ`. -/
noncomputable def perturbedExpEulerTraj (dt lam alpha z0 : ℝ) (phi eta : ℕ → ℝ) : ℕ → ℝ
  | 0 => z0
  | n + 1 =>
      perturbedExpEulerStep dt lam alpha (perturbedExpEulerTraj dt lam alpha z0 phi eta n)
        (phi n) (eta n)

/-- Inflated floating-point invariant radius `alpha / lam + delta_fp / (1 - exp (-lam * dt))`. -/
noncomputable def perturbedExpEulerBall (dt lam alpha delta_fp : ℝ) : ℝ :=
  alpha / lam + delta_fp / (1 - Real.exp (-lam * dt))

/-- **Theorem 1 (`fp_exp_euler_perturbed_bound`)**:
Under per-step floating-point rounding `|eta n| ≤ delta_fp` and bounded activation `|phi n| ≤ 1`,
the perturbed Exponential-Euler trajectory remains unconditionally bounded inside
`max |z0| (alpha / lam + delta_fp / (1 - exp (-lam * dt)))` for all `n : ℕ`. -/
theorem fp_exp_euler_perturbed_bound
    (dt lam alpha z0 delta_fp : ℝ) (phi eta : ℕ → ℝ)
    (hdt : 0 < dt) (hlam : 0 < lam) (halpha : 0 ≤ alpha) (hdelta : 0 ≤ delta_fp)
    (hphi : ∀ n, |phi n| ≤ 1) (heta : ∀ n, |eta n| ≤ delta_fp) :
    let r := Real.exp (-lam * dt)
    let R := perturbedExpEulerBall dt lam alpha delta_fp
    let z := perturbedExpEulerTraj dt lam alpha z0 phi eta
    ((0 < r ∧ r < 1) ∧ 0 < 1 - r) ∧
    (∀ n : ℕ, |z n| ≤ max |z0| R) ∧
    (|z0| ≤ R → ∀ n : ℕ, |z n| ≤ R) := by
  intro r R z
  have hr_pos : 0 < r := Real.exp_pos (-lam * dt)
  have hr_lt1 : r < 1 := Real.exp_lt_one_iff.mpr (by nlinarith)
  have h1r_pos : 0 < 1 - r := by linarith
  have h1r_nonneg : 0 ≤ 1 - r := h1r_pos.le
  have hR_nonneg : 0 ≤ R := by
    dsimp [R, perturbedExpEulerBall]
    exact add_nonneg (div_nonneg halpha hlam.le) (div_nonneg hdelta h1r_pos.le)
  have hM_ge_R : R ≤ max |z0| R := le_max_right _ _
  have hR_id : r * R + ((1 - r) / lam) * alpha + delta_fp = R := by
    have hR_eq : R = alpha / lam + delta_fp / (1 - r) := rfl
    rw [hR_eq]
    field_simp [hlam.ne', h1r_pos.ne']
    ring
  have h_bound : ∀ n : ℕ, |z n| ≤ max |z0| R := by
    intro n
    induction n with
    | zero =>
        exact le_max_left _ _
    | succ n ih =>
        have hz_def : z (n + 1) = r * z n + ((1 - r) / lam) * alpha * phi n + eta n := rfl
        have hcoeff_nonneg : 0 ≤ ((1 - r) / lam) * alpha :=
          mul_nonneg (div_nonneg h1r_nonneg hlam.le) halpha
        have h_tri1 : |z (n + 1)| ≤ |r * z n + ((1 - r) / lam) * alpha * phi n| + |eta n| := by
          rw [hz_def]
          exact abs_add_le _ _
        have h_tri2 : |r * z n + ((1 - r) / lam) * alpha * phi n| ≤
            |r * z n| + |((1 - r) / lam) * alpha * phi n| := abs_add_le _ _
        have h1 : |r * z n| = r * |z n| := by rw [abs_mul, abs_of_pos hr_pos]
        have h2 : |((1 - r) / lam) * alpha * phi n| ≤ ((1 - r) / lam) * alpha := by
          rw [abs_mul, abs_of_nonneg hcoeff_nonneg]
          calc
            ((1 - r) / lam) * alpha * |phi n| ≤ ((1 - r) / lam) * alpha * 1 := by
              gcongr
              exact hphi n
            _ = ((1 - r) / lam) * alpha := by ring
        have h3 : |eta n| ≤ delta_fp := heta n
        have h4 : r * |z n| ≤ r * max |z0| R := mul_le_mul_of_nonneg_left ih hr_pos.le
        have h5 : r * max |z0| R + ((1 - r) / lam) * alpha + delta_fp ≤ max |z0| R := by
          have h_sub : ((1 - r) / lam) * alpha + delta_fp = (1 - r) * R := by
            linarith [hR_id]
          calc
            r * max |z0| R + ((1 - r) / lam) * alpha + delta_fp
                = r * max |z0| R + (1 - r) * R := by linarith
            _ ≤ r * max |z0| R + (1 - r) * max |z0| R := by
                gcongr
            _ = max |z0| R := by ring
        linarith
  have h_inv : |z0| ≤ R → ∀ n : ℕ, |z n| ≤ R := by
    intro hz0 n
    have hmax : max |z0| R = R := max_eq_right hz0
    simpa [hmax] using h_bound n
  exact ⟨⟨⟨hr_pos, hr_lt1⟩, h1r_pos⟩, h_bound, h_inv⟩

/-! ### 2. Finite-Precision Patankar-IMEX Perturbed Box Stability -/

/-- Exact 2D 4-neighbor Patankar-IMEX node update (`pde.py:122-138`). -/
noncomputable def patankarNodeExact (c_m c_ext s1 s2 s3 s4 dt_sub alpha gamma kappa : ℝ) : ℝ :=
  (c_m + dt_sub * gamma * c_ext + alpha * (s1 + s2 + s3 + s4)) /
    (1 + 4 * alpha + dt_sub * (gamma + kappa))

/-- Node contraction factor `(1 + 4 * alpha + dt_sub * gamma) / (1 + 4 * alpha + dt_sub * (gamma + kappa))`. -/
noncomputable def patankarContraction (dt_sub alpha gamma kappa : ℝ) : ℝ :=
  (1 + 4 * alpha + dt_sub * gamma) / (1 + 4 * alpha + dt_sub * (gamma + kappa))

/-- Non-negativity clamp `max 0 x` (`pde.py:215, 229-230`). -/
def clampNonneg (x : ℝ) : ℝ := max 0 x

lemma clampNonneg_nonneg (x : ℝ) : 0 ≤ clampNonneg x :=
  le_max_left 0 x

lemma clampNonneg_eq_self {x : ℝ} (hx : 0 ≤ x) : clampNonneg x = x :=
  max_eq_right hx

lemma clampNonneg_lipschitz (a b : ℝ) : |clampNonneg a - clampNonneg b| ≤ |a - b| := by
  unfold clampNonneg
  rcases le_total 0 a with ha | ha <;> rcases le_total 0 b with hb | hb
  · rw [max_eq_right ha, max_eq_right hb]
  · rw [max_eq_right ha, max_eq_left hb, sub_zero, abs_of_nonneg ha]
    have h1 : a ≤ a - b := by linarith
    exact le_trans h1 (le_abs_self (a - b))
  · rw [max_eq_left ha, max_eq_right hb, zero_sub, abs_neg, abs_of_nonneg hb]
    have h1 : b ≤ b - a := by linarith
    calc
      b ≤ b - a := h1
      _ ≤ |b - a| := le_abs_self (b - a)
      _ = |a - b| := abs_sub_comm b a
  · rw [max_eq_left ha, max_eq_left hb, sub_self, abs_zero]
    exact abs_nonneg _

private lemma patankar_denom_pos (dt_sub alpha gamma kappa : ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 < alpha) (hgamma : 0 ≤ gamma) (hkappa : 0 ≤ kappa) :
    0 < 1 + 4 * alpha + dt_sub * (gamma + kappa) := by
  have h1 : 0 ≤ dt_sub * (gamma + kappa) := mul_nonneg hdt.le (add_nonneg hgamma hkappa)
  linarith

private lemma patankar_single_step_box
    (C_star c_m c_ext s1 s2 s3 s4 dt_sub alpha gamma kappa : ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 < alpha) (hgamma : 0 ≤ gamma) (hkappa : 0 ≤ kappa)
    (hcm : 0 ≤ c_m ∧ c_m ≤ C_star) (hcext : 0 ≤ c_ext ∧ c_ext ≤ C_star)
    (hs1 : 0 ≤ s1 ∧ s1 ≤ C_star) (hs2 : 0 ≤ s2 ∧ s2 ≤ C_star)
    (hs3 : 0 ≤ s3 ∧ s3 ≤ C_star) (hs4 : 0 ≤ s4 ∧ s4 ≤ C_star) :
    0 ≤ patankarNodeExact c_m c_ext s1 s2 s3 s4 dt_sub alpha gamma kappa ∧
      patankarNodeExact c_m c_ext s1 s2 s3 s4 dt_sub alpha gamma kappa ≤ C_star := by
  unfold patankarNodeExact
  have hC : 0 ≤ C_star := le_trans hcm.1 hcm.2
  have hden : 0 < 1 + 4 * alpha + dt_sub * (gamma + kappa) :=
    patankar_denom_pos dt_sub alpha gamma kappa hdt halpha hgamma hkappa
  have hnum_nonneg : 0 ≤ c_m + dt_sub * gamma * c_ext + alpha * (s1 + s2 + s3 + s4) := by
    have h1 : 0 ≤ dt_sub * gamma * c_ext := mul_nonneg (mul_nonneg hdt.le hgamma) hcext.1
    have h2 : 0 ≤ alpha * (s1 + s2 + s3 + s4) :=
      mul_nonneg halpha.le (by linarith [hs1.1, hs2.1, hs3.1, hs4.1])
    linarith [hcm.1]
  refine ⟨div_nonneg hnum_nonneg hden.le, ?_⟩
  rw [div_le_iff₀ hden]
  have h1 : 0 ≤ dt_sub * gamma * (C_star - c_ext) :=
    mul_nonneg (mul_nonneg hdt.le hgamma) (sub_nonneg.mpr hcext.2)
  have h2 : 0 ≤ dt_sub * kappa * C_star := mul_nonneg (mul_nonneg hdt.le hkappa) hC
  have h3 : 0 ≤ alpha * ((C_star - s1) + (C_star - s2) + (C_star - s3) + (C_star - s4)) :=
    mul_nonneg halpha.le (by linarith [hs1.2, hs2.2, hs3.2, hs4.2])
  linarith [hcm.2]

private lemma patankar_contraction_bounds
    (dt_sub alpha gamma kappa : ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 < alpha) (hgamma : 0 ≤ gamma) (hkappa : 0 ≤ kappa) :
    0 < patankarContraction dt_sub alpha gamma kappa ∧
      patankarContraction dt_sub alpha gamma kappa ≤ 1 ∧
      (0 < kappa → patankarContraction dt_sub alpha gamma kappa < 1) := by
  unfold patankarContraction
  have hnum : 0 < 1 + 4 * alpha + dt_sub * gamma := by
    have h1 : 0 ≤ dt_sub * gamma := mul_nonneg hdt.le hgamma
    linarith
  have hden : 0 < 1 + 4 * alpha + dt_sub * (gamma + kappa) :=
    patankar_denom_pos dt_sub alpha gamma kappa hdt halpha hgamma hkappa
  have h_le : 1 + 4 * alpha + dt_sub * gamma ≤ 1 + 4 * alpha + dt_sub * (gamma + kappa) := by
    have hk : 0 ≤ dt_sub * kappa := mul_nonneg hdt.le hkappa
    linarith
  refine ⟨div_pos hnum hden, (div_le_one hden).mpr h_le, ?_⟩
  intro hkap_pos
  have hk_pos : 0 < dt_sub * kappa := mul_pos hdt hkap_pos
  exact (div_lt_one hden).mpr (by linarith)

private lemma patankar_single_step_perturbation
    (c_m c_ext s1 s2 s3 s4 c_m' c_ext' s1' s2' s3' s4' dt_sub alpha gamma kappa E eps delta_fp : ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 < alpha) (hgamma : 0 ≤ gamma) (hkappa : 0 ≤ kappa)
    (hcm : |c_m' - c_m| ≤ E) (hcext : |c_ext' - c_ext| ≤ E)
    (hs1 : |s1' - s1| ≤ E) (hs2 : |s2' - s2| ≤ E) (hs3 : |s3' - s3| ≤ E) (hs4 : |s4' - s4| ≤ E)
    (heps : |eps| ≤ delta_fp) :
    let c_exact := patankarNodeExact c_m c_ext s1 s2 s3 s4 dt_sub alpha gamma kappa
    let c_fp' := patankarNodeExact c_m' c_ext' s1' s2' s3' s4' dt_sub alpha gamma kappa + eps
    let q := patankarContraction dt_sub alpha gamma kappa
    |c_fp' - c_exact| ≤ q * E + delta_fp ∧
      (0 ≤ c_exact → |clampNonneg c_fp' - c_exact| ≤ q * E + delta_fp) := by
  intro c_exact c_fp' q
  have hden : 0 < 1 + 4 * alpha + dt_sub * (gamma + kappa) :=
    patankar_denom_pos dt_sub alpha gamma kappa hdt halpha hgamma hkappa
  have hdiff_exact :
      |patankarNodeExact c_m' c_ext' s1' s2' s3' s4' dt_sub alpha gamma kappa - c_exact| ≤ q * E := by
    dsimp [c_exact, q, patankarNodeExact, patankarContraction]
    have hsub :
        (c_m' + dt_sub * gamma * c_ext' + alpha * (s1' + s2' + s3' + s4')) /
            (1 + 4 * alpha + dt_sub * (gamma + kappa)) -
          (c_m + dt_sub * gamma * c_ext + alpha * (s1 + s2 + s3 + s4)) /
            (1 + 4 * alpha + dt_sub * (gamma + kappa)) =
          ((c_m' - c_m) + dt_sub * gamma * (c_ext' - c_ext) +
            alpha * ((s1' - s1) + (s2' - s2) + (s3' - s3) + (s4' - s4))) /
            (1 + 4 * alpha + dt_sub * (gamma + kappa)) := by
      ring
    rw [hsub, abs_div, abs_of_pos hden]
    have h1 : |(c_m' - c_m) + dt_sub * gamma * (c_ext' - c_ext) +
        alpha * ((s1' - s1) + (s2' - s2) + (s3' - s3) + (s4' - s4))| ≤
        |c_m' - c_m| + |dt_sub * gamma * (c_ext' - c_ext)| +
        |alpha * ((s1' - s1) + (s2' - s2) + (s3' - s3) + (s4' - s4))| := by
      have ha := abs_add_le
        ((c_m' - c_m) + dt_sub * gamma * (c_ext' - c_ext))
        (alpha * ((s1' - s1) + (s2' - s2) + (s3' - s3) + (s4' - s4)))
      have hb := abs_add_le (c_m' - c_m) (dt_sub * gamma * (c_ext' - c_ext))
      linarith
    have h2 : |dt_sub * gamma * (c_ext' - c_ext)| ≤ dt_sub * gamma * E := by
      rw [abs_mul, abs_of_nonneg (mul_nonneg hdt.le hgamma)]
      exact mul_le_mul_of_nonneg_left hcext (mul_nonneg hdt.le hgamma)
    have h3 : |alpha * ((s1' - s1) + (s2' - s2) + (s3' - s3) + (s4' - s4))| ≤ alpha * (4 * E) := by
      rw [abs_mul, abs_of_nonneg halpha.le]
      have hs_sum : |(s1' - s1) + (s2' - s2) + (s3' - s3) + (s4' - s4)| ≤
          |s1' - s1| + |s2' - s2| + |s3' - s3| + |s4' - s4| := by
        have ha := abs_add_le ((s1' - s1) + (s2' - s2) + (s3' - s3)) (s4' - s4)
        have hb := abs_add_le ((s1' - s1) + (s2' - s2)) (s3' - s3)
        have hc := abs_add_le (s1' - s1) (s2' - s2)
        linarith
      exact mul_le_mul_of_nonneg_left (by linarith) halpha.le
    have hnum_bound :
        |(c_m' - c_m) + dt_sub * gamma * (c_ext' - c_ext) +
          alpha * ((s1' - s1) + (s2' - s2) + (s3' - s3) + (s4' - s4))| ≤
          (1 + 4 * alpha + dt_sub * gamma) * E := by
      linarith
    calc
      |(c_m' - c_m) + dt_sub * gamma * (c_ext' - c_ext) +
          alpha * ((s1' - s1) + (s2' - s2) + (s3' - s3) + (s4' - s4))| /
            (1 + 4 * alpha + dt_sub * (gamma + kappa))
          ≤ ((1 + 4 * alpha + dt_sub * gamma) * E) /
              (1 + 4 * alpha + dt_sub * (gamma + kappa)) :=
            div_le_div_of_nonneg_right hnum_bound hden.le
      _ = ((1 + 4 * alpha + dt_sub * gamma) /
            (1 + 4 * alpha + dt_sub * (gamma + kappa))) * E := by ring
  have h_unclamped : |c_fp' - c_exact| ≤ q * E + delta_fp := by
    have hsplit : c_fp' - c_exact =
        (patankarNodeExact c_m' c_ext' s1' s2' s3' s4' dt_sub alpha gamma kappa - c_exact) + eps := by
      dsimp [c_fp']
      ring
    rw [hsplit]
    have htri := abs_add_le
      (patankarNodeExact c_m' c_ext' s1' s2' s3' s4' dt_sub alpha gamma kappa - c_exact) eps
    linarith
  refine ⟨h_unclamped, ?_⟩
  intro hcex_nonneg
  calc
    |clampNonneg c_fp' - c_exact| = |clampNonneg c_fp' - clampNonneg c_exact| := by
      rw [clampNonneg_eq_self hcex_nonneg]
    _ ≤ |c_fp' - c_exact| := clampNonneg_lipschitz c_fp' c_exact
    _ ≤ q * E + delta_fp := h_unclamped

private lemma patankar_error_accumulation
    (q delta_fp : ℝ) (hq0 : 0 ≤ q) (hq1 : q ≤ 1) (hdelta : 0 ≤ delta_fp)
    (err : ℕ → ℝ) (herr0 : err 0 = 0)
    (herr_step : ∀ n : ℕ, 0 ≤ err n ∧ err (n + 1) ≤ q * err n + delta_fp) :
    (∀ n : ℕ, err n ≤ (n : ℝ) * delta_fp) ∧
      (q < 1 → ∀ n : ℕ, err n ≤ delta_fp / (1 - q)) := by
  have h_lin : ∀ n : ℕ, err n ≤ (n : ℝ) * delta_fp := by
    intro n
    induction n with
    | zero =>
        simp [herr0]
    | succ n ih =>
        have hstep := (herr_step n).2
        have hq_mul : q * err n ≤ q * ((n : ℝ) * delta_fp) :=
          mul_le_mul_of_nonneg_left ih hq0
        have h1_mul : q * ((n : ℝ) * delta_fp) ≤ 1 * ((n : ℝ) * delta_fp) :=
          mul_le_mul_of_nonneg_right hq1 (mul_nonneg (Nat.cast_nonneg n) hdelta)
        have hcast : ((n + 1 : ℕ) : ℝ) = (n : ℝ) + 1 := by push_cast; ring
        rw [hcast]
        linarith
  refine ⟨h_lin, ?_⟩
  intro hq_lt1 n
  have h1q_pos : 0 < 1 - q := sub_pos.mpr hq_lt1
  induction n with
  | zero =>
      rw [herr0]
      exact div_nonneg hdelta h1q_pos.le
  | succ n ih =>
      have hstep := (herr_step n).2
      have hq_mul : q * err n ≤ q * (delta_fp / (1 - q)) :=
        mul_le_mul_of_nonneg_left ih hq0
      have hid : q * (delta_fp / (1 - q)) + delta_fp = delta_fp / (1 - q) := by
        field_simp [h1q_pos.ne']
        ring
      linarith

/-- **Theorem 2 (`fp_patankar_perturbed_box_bound`)**:
Comprehensive finite-precision stability contract for Patankar-IMEX:
1. Single-step exact `[0, C_star]`, un-clamped `[-delta_fp, C_star + delta_fp]`, and clamped `[0, C_star + delta_fp]` bounds;
2. Contraction factor `q ∈ (0, 1]` (and `q < 1` when `kappa > 0`);
3. Single-step perturbation propagation with 1-Lipschitz `clampNonneg`;
4. Abstract multi-step error accumulation (`n * delta_fp` unconditionally, `delta_fp / (1 - q)` when `kappa > 0`);
5. Coupled exact vs. clamped-FP trajectory stability (`|c_fp n - c_ex n|` and box bounds). -/
theorem fp_patankar_perturbed_box_bound :
    (∀ (C_star c_m c_ext s1 s2 s3 s4 c_fp dt_sub alpha gamma kappa delta_fp : ℝ),
      0 < dt_sub → 0 < alpha → 0 ≤ gamma → 0 ≤ kappa → 0 ≤ delta_fp →
      (0 ≤ c_m ∧ c_m ≤ C_star) → (0 ≤ c_ext ∧ c_ext ≤ C_star) →
      (0 ≤ s1 ∧ s1 ≤ C_star) → (0 ≤ s2 ∧ s2 ≤ C_star) →
      (0 ≤ s3 ∧ s3 ≤ C_star) → (0 ≤ s4 ∧ s4 ≤ C_star) →
      let c_exact := patankarNodeExact c_m c_ext s1 s2 s3 s4 dt_sub alpha gamma kappa
      |c_fp - c_exact| ≤ delta_fp →
      (0 ≤ c_exact ∧ c_exact ≤ C_star) ∧
      (-delta_fp ≤ c_fp ∧ c_fp ≤ C_star + delta_fp) ∧
      (0 ≤ clampNonneg c_fp ∧ clampNonneg c_fp ≤ C_star + delta_fp)) ∧
    (∀ (dt_sub alpha gamma kappa : ℝ),
      0 < dt_sub → 0 < alpha → 0 ≤ gamma → 0 ≤ kappa →
      0 < patankarContraction dt_sub alpha gamma kappa ∧
      patankarContraction dt_sub alpha gamma kappa ≤ 1 ∧
      (0 < kappa → patankarContraction dt_sub alpha gamma kappa < 1)) ∧
    (∀ (c_m c_ext s1 s2 s3 s4 c_m' c_ext' s1' s2' s3' s4' dt_sub alpha gamma kappa E eps delta_fp : ℝ),
      0 < dt_sub → 0 < alpha → 0 ≤ gamma → 0 ≤ kappa →
      |c_m' - c_m| ≤ E → |c_ext' - c_ext| ≤ E →
      |s1' - s1| ≤ E → |s2' - s2| ≤ E → |s3' - s3| ≤ E → |s4' - s4| ≤ E →
      |eps| ≤ delta_fp →
      let c_exact := patankarNodeExact c_m c_ext s1 s2 s3 s4 dt_sub alpha gamma kappa
      let c_fp' := patankarNodeExact c_m' c_ext' s1' s2' s3' s4' dt_sub alpha gamma kappa + eps
      let q := patankarContraction dt_sub alpha gamma kappa
      |c_fp' - c_exact| ≤ q * E + delta_fp ∧
      (0 ≤ c_exact → |clampNonneg c_fp' - c_exact| ≤ q * E + delta_fp)) ∧
    (∀ (dt_sub alpha gamma kappa delta_fp : ℝ) (err : ℕ → ℝ),
      0 < dt_sub → 0 < alpha → 0 ≤ gamma → 0 ≤ kappa → 0 ≤ delta_fp →
      err 0 = 0 → (∀ n : ℕ, 0 ≤ err n ∧ err (n + 1) ≤ patankarContraction dt_sub alpha gamma kappa * err n + delta_fp) →
      (∀ n : ℕ, err n ≤ (n : ℝ) * delta_fp) ∧
      (0 < kappa → ∀ n : ℕ, err n ≤ delta_fp / (1 - patankarContraction dt_sub alpha gamma kappa))) ∧
    (∀ (C_star dt_sub alpha gamma kappa delta_fp : ℝ)
      (c_ex c_fp c_ext s1 s2 s3 s4 c_ext' s1' s2' s3' s4' eps : ℕ → ℝ),
      0 < dt_sub → 0 < alpha → 0 ≤ gamma → 0 ≤ kappa → 0 ≤ delta_fp →
      c_fp 0 = c_ex 0 →
      (∀ n : ℕ, 0 ≤ c_ex n ∧ c_ex n ≤ C_star) →
      (∀ n : ℕ, c_ex (n + 1) =
        patankarNodeExact (c_ex n) (c_ext n) (s1 n) (s2 n) (s3 n) (s4 n) dt_sub alpha gamma kappa) →
      (∀ n : ℕ, c_fp (n + 1) =
        clampNonneg (patankarNodeExact (c_fp n) (c_ext' n) (s1' n) (s2' n) (s3' n) (s4' n)
          dt_sub alpha gamma kappa + eps n)) →
      (∀ n : ℕ,
        |c_ext' n - c_ext n| ≤ |c_fp n - c_ex n| ∧
        |s1' n - s1 n| ≤ |c_fp n - c_ex n| ∧
        |s2' n - s2 n| ≤ |c_fp n - c_ex n| ∧
        |s3' n - s3 n| ≤ |c_fp n - c_ex n| ∧
        |s4' n - s4 n| ≤ |c_fp n - c_ex n|) →
      (∀ n : ℕ, |eps n| ≤ delta_fp) →
      let q := patankarContraction dt_sub alpha gamma kappa
      (∀ n : ℕ, |c_fp n - c_ex n| ≤ (n : ℝ) * delta_fp ∧ 0 ≤ c_fp n ∧ c_fp n ≤ C_star + (n : ℝ) * delta_fp) ∧
      (0 < kappa → ∀ n : ℕ,
        |c_fp n - c_ex n| ≤ delta_fp / (1 - q) ∧ 0 ≤ c_fp n ∧ c_fp n ≤ C_star + delta_fp / (1 - q))) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro C_star c_m c_ext s1 s2 s3 s4 c_fp dt_sub alpha gamma kappa delta_fp
      hdt halpha hgamma hkappa hdelta hcm hcext hs1 hs2 hs3 hs4 c_exact hfp
    have hbox := patankar_single_step_box C_star c_m c_ext s1 s2 s3 s4 dt_sub alpha gamma kappa
      hdt halpha hgamma hkappa hcm hcext hs1 hs2 hs3 hs4
    have hfp_bounds : -delta_fp ≤ c_fp - c_exact ∧ c_fp - c_exact ≤ delta_fp := abs_le.mp hfp
    have hcfp_lo : -delta_fp ≤ c_fp := by linarith [hbox.1]
    have hcfp_hi : c_fp ≤ C_star + delta_fp := by linarith [hbox.2]
    have hC_nonneg : 0 ≤ C_star := le_trans hbox.1 hbox.2
    have hclamp_hi : clampNonneg c_fp ≤ C_star + delta_fp := by
      unfold clampNonneg
      exact max_le (by linarith) hcfp_hi
    exact ⟨hbox, ⟨hcfp_lo, hcfp_hi⟩, ⟨clampNonneg_nonneg c_fp, hclamp_hi⟩⟩
  · exact patankar_contraction_bounds
  · intro c_m c_ext s1 s2 s3 s4 c_m' c_ext' s1' s2' s3' s4' dt_sub alpha gamma kappa E eps delta_fp
      hdt halpha hgamma hkappa hcm hcext hs1 hs2 hs3 hs4 heps
    exact patankar_single_step_perturbation
      c_m c_ext s1 s2 s3 s4 c_m' c_ext' s1' s2' s3' s4' dt_sub alpha gamma kappa E eps delta_fp
      hdt halpha hgamma hkappa hcm hcext hs1 hs2 hs3 hs4 heps
  · intro dt_sub alpha gamma kappa delta_fp err hdt halpha hgamma hkappa hdelta herr0 herr_step
    have hq := patankar_contraction_bounds dt_sub alpha gamma kappa hdt halpha hgamma hkappa
    have hacc := patankar_error_accumulation (patankarContraction dt_sub alpha gamma kappa)
      delta_fp hq.1.le hq.2.1 hdelta err herr0 herr_step
    exact ⟨hacc.1, fun hkap => hacc.2 (hq.2.2 hkap)⟩
  · intro C_star dt_sub alpha gamma kappa delta_fp
      c_ex c_fp c_ext s1 s2 s3 s4 c_ext' s1' s2' s3' s4' eps
      hdt halpha hgamma hkappa hdelta h0 hex_box hex_step hfp_step hnbr heps q
    have hq := patankar_contraction_bounds dt_sub alpha gamma kappa hdt halpha hgamma hkappa
    let err : ℕ → ℝ := fun n => |c_fp n - c_ex n|
    have herr0 : err 0 = 0 := by
      dsimp [err]
      rw [h0, sub_self, abs_zero]
    have herr_step : ∀ n : ℕ, 0 ≤ err n ∧ err (n + 1) ≤ q * err n + delta_fp := by
      intro n
      refine ⟨abs_nonneg _, ?_⟩
      have hn := hnbr n
      have hpert := patankar_single_step_perturbation
        (c_ex n) (c_ext n) (s1 n) (s2 n) (s3 n) (s4 n)
        (c_fp n) (c_ext' n) (s1' n) (s2' n) (s3' n) (s4' n)
        dt_sub alpha gamma kappa (err n) (eps n) delta_fp
        hdt halpha hgamma hkappa le_rfl hn.1 hn.2.1 hn.2.2.1 hn.2.2.2.1 hn.2.2.2.2 (heps n)
      have hnext_fp : c_fp (n + 1) = clampNonneg
          (patankarNodeExact (c_fp n) (c_ext' n) (s1' n) (s2' n) (s3' n) (s4' n)
            dt_sub alpha gamma kappa + eps n) := hfp_step n
      have hnext_ex : c_ex (n + 1) =
          patankarNodeExact (c_ex n) (c_ext n) (s1 n) (s2 n) (s3 n) (s4 n)
            dt_sub alpha gamma kappa := hex_step n
      have hnext_nonneg : 0 ≤ patankarNodeExact (c_ex n) (c_ext n) (s1 n) (s2 n) (s3 n) (s4 n)
          dt_sub alpha gamma kappa := by
        rw [← hnext_ex]
        exact (hex_box (n + 1)).1
      dsimp [err]
      rw [hnext_fp, hnext_ex]
      exact hpert.2 hnext_nonneg
    have hacc := patankar_error_accumulation q delta_fp hq.1.le hq.2.1 hdelta err herr0 herr_step
    have hfp_nonneg : ∀ n : ℕ, 0 ≤ c_fp n := by
      intro n
      cases n with
      | zero =>
          rw [h0]
          exact (hex_box 0).1
      | succ n =>
          rw [hfp_step n]
          exact clampNonneg_nonneg _
    have hfp_upper_from_err : ∀ n : ℕ, ∀ B : ℝ, err n ≤ B → c_fp n ≤ C_star + B := by
      intro n B hB
      have hsub : c_fp n - c_ex n ≤ err n := le_abs_self _
      linarith [(hex_box n).2]
    refine ⟨fun n => ⟨hacc.1 n, hfp_nonneg n, hfp_upper_from_err n ((n : ℝ) * delta_fp) (hacc.1 n)⟩, ?_⟩
    intro hkap n
    have huni := hacc.2 (hq.2.2 hkap) n
    exact ⟨huni, hfp_nonneg n, hfp_upper_from_err n (delta_fp / (1 - q)) huni⟩

/-! ### 3. Discrete Gronwall / Lipschitz Multi-Step Implementation Equivalence Bound -/

/-- Discrete trajectory generated by iterating `F : ℝ → ℝ` from `x0`. -/
def iterMap (F : ℝ → ℝ) (x0 : ℝ) : ℕ → ℝ
  | 0 => x0
  | n + 1 => F (iterMap F x0 n)

/-- **Theorem 3 (`lipschitz_multistep_equivalence_bound`)**:
Given two implementations `F, F_tilde : ℝ → ℝ` starting from identical `x0` where `F` is
`L`-Lipschitz (`0 ≤ L, L ≠ 1`) and single-step discrepancy is at most `delta_step ≥ 0`:
1. General discrete Gronwall bound: `|x n - x_tilde n| ≤ delta_step * ((L ^ n - 1) / (L - 1))`;
2. Strict contraction (`0 ≤ L < 1`): uniform bound `|x n - x_tilde n| ≤ delta_step / (1 - L)`;
3. Concrete `numba_vs_M3` instantiation (`L = 1/2`, `delta_step ≤ 1e-6`):
   uniform all-time bound `≤ 2e-6 < 1e-5`. -/
theorem lipschitz_multistep_equivalence_bound
    (F F_tilde : ℝ → ℝ) (L delta_step x0 : ℝ)
    (hL0 : 0 ≤ L) (hL1 : L ≠ 1) (hdelta : 0 ≤ delta_step)
    (hLip : ∀ u v : ℝ, |F u - F v| ≤ L * |u - v|)
    (hStep : ∀ x : ℝ, |F x - F_tilde x| ≤ delta_step) :
    let x := iterMap F x0
    let x_tilde := iterMap F_tilde x0
    (∀ n : ℕ, |x n - x_tilde n| ≤ delta_step * ((L ^ n - 1) / (L - 1))) ∧
    (L < 1 → ∀ n : ℕ, |x n - x_tilde n| ≤ delta_step / (1 - L)) ∧
    (L = 1 / 2 → delta_step ≤ 1 / 10 ^ 6 →
      ∀ n : ℕ, |x n - x_tilde n| ≤ 2 / 10 ^ 6 ∧ |x n - x_tilde n| < 1 / 10 ^ 5) := by
  intro x x_tilde
  have hLm1_ne : L - 1 ≠ 0 := sub_ne_zero.mpr hL1
  have h_gen : ∀ n : ℕ, |x n - x_tilde n| ≤ delta_step * ((L ^ n - 1) / (L - 1)) := by
    intro n
    induction n with
    | zero =>
        simp [x, x_tilde, iterMap]
    | succ n ih =>
        have hstep_eq : x (n + 1) - x_tilde (n + 1) =
            (F (x n) - F (x_tilde n)) + (F (x_tilde n) - F_tilde (x_tilde n)) := by
          change F (x n) - F_tilde (x_tilde n) =
            (F (x n) - F (x_tilde n)) + (F (x_tilde n) - F_tilde (x_tilde n))
          ring
        have htri : |x (n + 1) - x_tilde (n + 1)| ≤
            |F (x n) - F (x_tilde n)| + |F (x_tilde n) - F_tilde (x_tilde n)| := by
          rw [hstep_eq]
          exact abs_add_le _ _
        have hrec : |x (n + 1) - x_tilde (n + 1)| ≤ L * |x n - x_tilde n| + delta_step := by
          have h1 := hLip (x n) (x_tilde n)
          have h2 := hStep (x_tilde n)
          linarith
        have hmul : L * |x n - x_tilde n| ≤ L * (delta_step * ((L ^ n - 1) / (L - 1))) :=
          mul_le_mul_of_nonneg_left ih hL0
        have hid : L * (delta_step * ((L ^ n - 1) / (L - 1))) + delta_step =
            delta_step * ((L ^ (n + 1) - 1) / (L - 1)) := by
          rw [pow_succ']
          field_simp [hLm1_ne]
          ring
        linarith
  have h_contr : L < 1 → ∀ n : ℕ, |x n - x_tilde n| ≤ delta_step / (1 - L) := by
    intro hL_lt1 n
    have h1L_pos : 0 < 1 - L := sub_pos.mpr hL_lt1
    have hpow_nonneg : 0 ≤ L ^ n := pow_nonneg hL0 n
    have hfrac_eq : (L ^ n - 1) / (L - 1) = (1 - L ^ n) / (1 - L) := by
      field_simp [hLm1_ne, h1L_pos.ne']
      ring
    have hfrac_le : (1 - L ^ n) / (1 - L) ≤ 1 / (1 - L) :=
      div_le_div_of_nonneg_right (by linarith) h1L_pos.le
    calc
      |x n - x_tilde n| ≤ delta_step * ((L ^ n - 1) / (L - 1)) := h_gen n
      _ = delta_step * ((1 - L ^ n) / (1 - L)) := by rw [hfrac_eq]
      _ ≤ delta_step * (1 / (1 - L)) := mul_le_mul_of_nonneg_left hfrac_le hdelta
      _ = delta_step / (1 - L) := by ring
  have h_numba : L = 1 / 2 → delta_step ≤ 1 / 10 ^ 6 →
      ∀ n : ℕ, |x n - x_tilde n| ≤ 2 / 10 ^ 6 ∧ |x n - x_tilde n| < 1 / 10 ^ 5 := by
    intro hL_half hdelta_le n
    have h_uni := h_contr (by linarith) n
    rw [hL_half] at h_uni
    have h_half_eq : delta_step / (1 - (1 / 2 : ℝ)) = 2 * delta_step := by ring
    have h_bound : delta_step / (1 - (1 / 2 : ℝ)) ≤ 2 / 10 ^ 6 := by
      rw [h_half_eq]
      linarith
    have h_le : |x n - x_tilde n| ≤ 2 / 10 ^ 6 := le_trans h_uni h_bound
    have h_lt : |x n - x_tilde n| < 1 / 10 ^ 5 := lt_of_le_of_lt h_le (by norm_num)
    exact ⟨h_le, h_lt⟩
  exact ⟨h_gen, h_contr, h_numba⟩

/-! ### 4. Max-Subtracted Softmax Shift Invariance & Strict Normalization -/

/-- Unshifted softmax weight `exp (s i) / ∑ j ∈ S, exp (s j)`. -/
noncomputable def softmaxRaw {ι : Type*} (S : Finset ι) (s : ι → ℝ) (i : ι) : ℝ :=
  Real.exp (s i) / ∑ j ∈ S, Real.exp (s j)

/-- Shift-stabilized softmax weight `exp (s i - m) / ∑ j ∈ S, exp (s j - m)`. -/
noncomputable def softmaxShifted {ι : Type*} (S : Finset ι) (s : ι → ℝ) (m : ℝ) (i : ι) : ℝ :=
  Real.exp (s i - m) / ∑ j ∈ S, Real.exp (s j - m)

/-- Maximum logit `m = max_{j ∈ S} s_j` over a nonempty finite set `S`. -/
noncomputable def maxLogit {ι : Type*} (S : Finset ι) (hS : S.Nonempty) (s : ι → ℝ) : ℝ :=
  S.sup' hS s

/-- **Theorem 4a (`max_subtracted_softmax_shift_invariant`)**:
For any nonempty finite set `S` and arbitrary shift `m : ℝ`, max-subtracted softmax equals
raw unshifted softmax identically. -/
theorem max_subtracted_softmax_shift_invariant {ι : Type*}
    (S : Finset ι) (_hS : S.Nonempty) (s : ι → ℝ) (m : ℝ) (i : ι) :
    softmaxShifted S s m i = softmaxRaw S s i := by
  unfold softmaxShifted softmaxRaw
  have hexp_fac : ∀ u : ℝ, Real.exp (u - m) = Real.exp u * Real.exp (-m) := by
    intro u
    rw [sub_eq_add_neg, Real.exp_add]
  have hsum_eq :
      ∑ j ∈ S, Real.exp (s j - m) = (∑ j ∈ S, Real.exp (s j)) * Real.exp (-m) := by
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl (fun j _ => hexp_fac (s j))
  rw [hexp_fac (s i), hsum_eq]
  exact mul_div_mul_right (Real.exp (s i)) (∑ j ∈ S, Real.exp (s j)) (Real.exp_pos (-m)).ne'

/-- **Theorem 4b (`max_subtracted_softmax_sum_one_and_pos`)**:
Under upper bound `∀ j ∈ S, s j ≤ m` and attainment `∃ i_star ∈ S, s i_star = m`:
1. Overflow safety: `0 < exp (s j - m) ≤ 1` for all `j ∈ S`;
2. Non-zero denominator lower bound: `1 ≤ ∑ j ∈ S, exp (s j - m)`;
3. Probability simplex: `0 < softmaxShifted S s m i ≤ 1` for all `i ∈ S` and sum equals `1`. -/
theorem max_subtracted_softmax_sum_one_and_pos {ι : Type*}
    (S : Finset ι) (_hS : S.Nonempty) (s : ι → ℝ) (m : ℝ)
    (hm_ub : ∀ j ∈ S, s j ≤ m) (hm_att : ∃ i_star ∈ S, s i_star = m) :
    (∀ j ∈ S, 0 < Real.exp (s j - m) ∧ Real.exp (s j - m) ≤ 1) ∧
    (1 ≤ ∑ j ∈ S, Real.exp (s j - m)) ∧
    (∀ i ∈ S, 0 < softmaxShifted S s m i ∧ softmaxShifted S s m i ≤ 1) ∧
    (∑ i ∈ S, softmaxShifted S s m i = 1) := by
  have hexp_bound : ∀ j ∈ S, 0 < Real.exp (s j - m) ∧ Real.exp (s j - m) ≤ 1 := by
    intro j hj
    refine ⟨Real.exp_pos _, Real.exp_le_one_iff.mpr (sub_nonpos.mpr (hm_ub j hj))⟩
  have hden_ge1 : 1 ≤ ∑ j ∈ S, Real.exp (s j - m) := by
    obtain ⟨i_star, hi_mem, hi_eq⟩ := hm_att
    have hterm_le : Real.exp (s i_star - m) ≤ ∑ j ∈ S, Real.exp (s j - m) :=
      Finset.single_le_sum (fun j hj => (hexp_bound j hj).1.le) hi_mem
    have hi_one : Real.exp (s i_star - m) = 1 := by
      rw [hi_eq, sub_self, Real.exp_zero]
    linarith
  have hden_pos : 0 < ∑ j ∈ S, Real.exp (s j - m) := lt_of_lt_of_le one_pos hden_ge1
  have hsimplex_elem : ∀ i ∈ S, 0 < softmaxShifted S s m i ∧ softmaxShifted S s m i ≤ 1 := by
    intro i hi
    unfold softmaxShifted
    have hnum_pos : 0 < Real.exp (s i - m) := (hexp_bound i hi).1
    have hnum_le_den : Real.exp (s i - m) ≤ ∑ j ∈ S, Real.exp (s j - m) :=
      Finset.single_le_sum (fun j hj => (hexp_bound j hj).1.le) hi
    exact ⟨div_pos hnum_pos hden_pos, (div_le_one hden_pos).mpr hnum_le_den⟩
  have hsum_one : ∑ i ∈ S, softmaxShifted S s m i = 1 := by
    unfold softmaxShifted
    simp_rw [div_eq_mul_inv]
    rw [← Finset.sum_mul, mul_inv_cancel₀ hden_pos.ne']
  exact ⟨hexp_bound, hden_ge1, hsimplex_elem, hsum_one⟩

/-- Direct corollary specializing `m = maxLogit S hS s` (`Finset.le_sup'` & `Finset.exists_mem_eq_sup'`). -/
theorem max_subtracted_softmax_maxLogit_sum_one_and_pos {ι : Type*}
    (S : Finset ι) (hS : S.Nonempty) (s : ι → ℝ) :
    let m := maxLogit S hS s
    (∀ j ∈ S, 0 < Real.exp (s j - m) ∧ Real.exp (s j - m) ≤ 1) ∧
    (1 ≤ ∑ j ∈ S, Real.exp (s j - m)) ∧
    (∀ i ∈ S, 0 < softmaxShifted S s m i ∧ softmaxShifted S s m i ≤ 1) ∧
    (∑ i ∈ S, softmaxShifted S s m i = 1) := by
  intro m
  have hm_ub : ∀ j ∈ S, s j ≤ m := fun j hj => Finset.le_sup' s hj
  have hm_att : ∃ i_star ∈ S, s i_star = m := by
    obtain ⟨i_star, hi_mem, hi_eq⟩ := Finset.exists_mem_eq_sup' hS s
    exact ⟨i_star, hi_mem, hi_eq.symm⟩
  exact max_subtracted_softmax_sum_one_and_pos S hS s m hm_ub hm_att

/-! ### 5. Regularized Euclidean Distance Non-Singularity & Unit-Direction Bound -/

/-- Regularized pairwise Euclidean distance (`mechanics.py:38-42,60`, `tan_engine.js:673-681`). -/
noncomputable def regDistance (eps1 eps2 dx dy : ℝ) : ℝ :=
  Real.sqrt (dx ^ 2 + dy ^ 2 + eps1) + eps2

/-- Default `eps1 = 1e-16` in `mechanics.py` / `hard_rollout.py` / `tan_engine.js`. -/
noncomputable def eps1_default : ℝ := 1 / 10 ^ 16

/-- Default `eps2 = 1e-8` in `mechanics.py` / `hard_rollout.py` / `tan_engine.js`. -/
noncomputable def eps2_default : ℝ := 1 / 10 ^ 8

/-- **Theorem 5 (`reg_distance_pos_and_unit_direction`)**:
For all `eps1 > 0`, `eps2 > 0`, and all `(dx, dy) ∈ ℝ²`:
1. `r_reg > 0` everywhere (including exact cell overlap `dx = dy = 0`);
2. `|dx| / r_reg < 1` and `|dy| / r_reg < 1`;
3. `(dx / r_reg)^2 + (dy / r_reg)^2 < 1` strictly;
4. Default instantiation `(1e-16, 1e-8)` with overlap value `2e-8`. -/
theorem reg_distance_pos_and_unit_direction :
    (∀ eps1 eps2 dx dy : ℝ, 0 < eps1 → 0 < eps2 →
      let r := regDistance eps1 eps2 dx dy
      0 < r ∧
      regDistance eps1 eps2 0 0 = Real.sqrt eps1 + eps2 ∧
      0 < regDistance eps1 eps2 0 0 ∧
      |dx| / r < 1 ∧
      |dy| / r < 1 ∧
      (dx / r) ^ 2 + (dy / r) ^ 2 < 1) ∧
    ((∀ dx dy : ℝ,
      let r := regDistance eps1_default eps2_default dx dy
      0 < r ∧ |dx| / r < 1 ∧ |dy| / r < 1 ∧ (dx / r) ^ 2 + (dy / r) ^ 2 < 1) ∧
      regDistance eps1_default eps2_default 0 0 = 2 / 10 ^ 8) := by
  have h_gen : ∀ eps1 eps2 dx dy : ℝ, 0 < eps1 → 0 < eps2 →
      let r := regDistance eps1 eps2 dx dy
      0 < r ∧
      regDistance eps1 eps2 0 0 = Real.sqrt eps1 + eps2 ∧
      0 < regDistance eps1 eps2 0 0 ∧
      |dx| / r < 1 ∧
      |dy| / r < 1 ∧
      (dx / r) ^ 2 + (dy / r) ^ 2 < 1 := by
    intro eps1 eps2 dx dy heps1 heps2 r
    have hs_nonneg : 0 ≤ Real.sqrt (dx ^ 2 + dy ^ 2 + eps1) := Real.sqrt_nonneg _
    have hr_pos : 0 < r := by
      dsimp [r, regDistance]
      linarith
    have h0_eq : regDistance eps1 eps2 0 0 = Real.sqrt eps1 + eps2 := by
      unfold regDistance
      simp
    have h0_pos : 0 < regDistance eps1 eps2 0 0 := by
      rw [h0_eq]
      have : 0 ≤ Real.sqrt eps1 := Real.sqrt_nonneg _
      linarith
    have h_inner_pos : 0 < dx ^ 2 + dy ^ 2 + eps1 := by positivity
    have h_sq_lt : dx ^ 2 + dy ^ 2 < dx ^ 2 + dy ^ 2 + eps1 := by linarith
    have h_sqrt_lt : Real.sqrt (dx ^ 2 + dy ^ 2) < Real.sqrt (dx ^ 2 + dy ^ 2 + eps1) :=
      Real.sqrt_lt_sqrt (by positivity) h_sq_lt
    have h_sqrt_lt_r : Real.sqrt (dx ^ 2 + dy ^ 2) < r := by
      dsimp [r, regDistance]
      linarith
    have hdx_lt_r : |dx| < r := by
      have h1 : |dx| = Real.sqrt (dx ^ 2) := (Real.sqrt_sq_eq_abs dx).symm
      have h2 : Real.sqrt (dx ^ 2) ≤ Real.sqrt (dx ^ 2 + dy ^ 2) :=
        Real.sqrt_le_sqrt (by linarith [sq_nonneg dy])
      linarith
    have hdy_lt_r : |dy| < r := by
      have h1 : |dy| = Real.sqrt (dy ^ 2) := (Real.sqrt_sq_eq_abs dy).symm
      have h2 : Real.sqrt (dy ^ 2) ≤ Real.sqrt (dx ^ 2 + dy ^ 2) :=
        Real.sqrt_le_sqrt (by linarith [sq_nonneg dx])
      linarith
    have hdx_div : |dx| / r < 1 := (div_lt_one hr_pos).mpr hdx_lt_r
    have hdy_div : |dy| / r < 1 := (div_lt_one hr_pos).mpr hdy_lt_r
    have hsum_lt_rsq : dx ^ 2 + dy ^ 2 < r ^ 2 := by
      have h_sqrt_sq : Real.sqrt (dx ^ 2 + dy ^ 2 + eps1) ^ 2 = dx ^ 2 + dy ^ 2 + eps1 :=
        Real.sq_sqrt h_inner_pos.le
      have hr_sq : r ^ 2 = Real.sqrt (dx ^ 2 + dy ^ 2 + eps1) ^ 2 +
          2 * eps2 * Real.sqrt (dx ^ 2 + dy ^ 2 + eps1) + eps2 ^ 2 := by
        dsimp [r, regDistance]
        ring
      have hcross : 0 ≤ 2 * eps2 * Real.sqrt (dx ^ 2 + dy ^ 2 + eps1) := by positivity
      have heps2_sq : 0 < eps2 ^ 2 := sq_pos_of_pos heps2
      linarith
    have hr2_pos : 0 < r ^ 2 := sq_pos_of_pos hr_pos
    have hunit_sq : (dx / r) ^ 2 + (dy / r) ^ 2 < 1 := by
      have hid : (dx / r) ^ 2 + (dy / r) ^ 2 = (dx ^ 2 + dy ^ 2) / r ^ 2 := by ring
      rw [hid]
      exact (div_lt_one hr2_pos).mpr hsum_lt_rsq
    exact ⟨hr_pos, h0_eq, h0_pos, hdx_div, hdy_div, hunit_sq⟩
  refine ⟨h_gen, ?_, ?_⟩
  · intro dx dy
    have h := h_gen eps1_default eps2_default dx dy
      (by norm_num [eps1_default]) (by norm_num [eps2_default])
    exact ⟨h.1, h.2.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2⟩
  · unfold regDistance eps1_default eps2_default
    have hsqrt_val : Real.sqrt ((0 : ℝ) ^ 2 + 0 ^ 2 + 1 / 10 ^ 16) = 1 / 10 ^ 8 := by
      have heq : (0 : ℝ) ^ 2 + 0 ^ 2 + 1 / 10 ^ 16 = (1 / 10 ^ 8) ^ 2 := by norm_num
      rw [heq, Real.sqrt_sq (by norm_num)]
    rw [hsqrt_val]
    norm_num

/-! ### 6. Axiom Audit -/

#print axioms fp_exp_euler_perturbed_bound
#print axioms fp_patankar_perturbed_box_bound
#print axioms lipschitz_multistep_equivalence_bound
#print axioms max_subtracted_softmax_shift_invariant
#print axioms max_subtracted_softmax_sum_one_and_pos
#print axioms max_subtracted_softmax_maxLogit_sum_one_and_pos
#print axioms reg_distance_pos_and_unit_direction

end TANTissue.NumericalRefinement
