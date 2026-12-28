import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.Module.LinearMap.Defs
import Mathlib.Algebra.Module.LinearMap.Basic
import Mathlib.Algebra.Module.LinearMap.End
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.BigOperators.Group.LocallyFinite
import Mathlib.Order.Interval.Finset.Defs
import Mathlib.Order.Interval.Finset.Nat
import Mathlib.Data.Matrix.Mul
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Abel
import Mathlib.Tactic.GCongr

/-!
# Module 2: Mori-Zwanzig Projection, Prony Truncation & Parameter Scaling (`TANTissue.MoriZwanzig`)

Formalizes the non-Markovian Mori-Zwanzig theory and RG-minimal parameter scaling
of `tan-tissue-micro` (`track01_rg_minimal_params.md` §§1.1–1.3, §2.2, §3.2;
`track02_identifiability_and_tan_theorems.md` §1.2; and `src/tan_tissue/models.py`):

1. **Discrete Mori-Zwanzig / Dyson Decomposition**:
   - `discrete_mori_zwanzig_dyson_identity`
   - `discrete_mori_zwanzig_residual_orth`
2. **Irreducible Markovian Projection Error Floor**:
   - `orthProj_mem_range_iff`
   - `markov_projection_irreducible_error_floor`
3. **Prony Memory Kernel Exponential Truncation Bound**:
   - `prony_memory_truncation_bound`
4. **Exact Parameter Counts & `W`-Independence**:
   - `m3_tan_cell_exact_params_578`
   - `m0_exact_params_588`
   - `m1_exact_params_68360`
   - `tan_cell_params_independent_of_W`
   - `tan_blueprint_params_independent_of_W`
-/

namespace TANTissue.MoriZwanzig

/-! ### 1. Discrete Mori-Zwanzig / Dyson Operator Identity -/

/-- Complementary idempotent projection pair `(P, Q)` on a real vector space `E`. -/
structure MZProjection {E : Type*} [AddCommGroup E] [Module ℝ E]
    (P Q : Module.End ℝ E) : Prop where
  add_eq_one : P + Q = 1
  p_idem : P * P = P
  q_idem : Q * Q = Q
  pq_zero : P * Q = 0
  qp_zero : Q * P = 0

/-- Exact discrete left-propagating Mori-Zwanzig / Dyson decomposition of `T ^ (n + 1)`
into Markovian drift `T ^ n * P * T`, non-Markovian memory convolution sum, and
orthogonal fluctuation residual `(Q * T) ^ n * Q * T`. -/
theorem discrete_mori_zwanzig_dyson_identity
    {E : Type*} [AddCommGroup E] [Module ℝ E]
    (P Q T : Module.End ℝ E) (hPQ : MZProjection P Q) (n : ℕ) :
    T ^ (n + 1) =
      T ^ n * P * T +
      (∑ k ∈ Finset.range n, T ^ k * P * T * (Q * T) ^ (n - k)) +
      (Q * T) ^ n * Q * T := by
  induction n with
  | zero =>
      simp only [pow_zero, one_mul, Finset.range_zero, Finset.sum_empty, add_zero]
      calc
        T ^ 1 = T := pow_one T
        _ = (1 : Module.End ℝ E) * T := (one_mul T).symm
        _ = (P + Q) * T := by rw [hPQ.add_eq_one]
        _ = P * T + Q * T := add_mul P Q T
  | succ n ih =>
      have hpow : T ^ (n + 2) = T * T ^ (n + 1) := pow_succ' T (n + 1)
      conv_lhs => rw [hpow, ih]
      simp only [mul_add, Finset.mul_sum]
      have h_markov : T * (T ^ n * P * T) = T ^ (n + 1) * P * T := by
        rw [← mul_assoc, ← mul_assoc, ← pow_succ' T n]
      have h_sum_shift :
          (∑ k ∈ Finset.range n, T * (T ^ k * P * T * (Q * T) ^ (n - k))) =
            ∑ k ∈ Finset.range n,
              T ^ (k + 1) * P * T * (Q * T) ^ ((n + 1) - (k + 1)) := by
        refine Finset.sum_congr rfl ?_
        intro k _
        have h_sub : n + 1 - (k + 1) = n - k := Nat.succ_sub_succ n k
        rw [h_sub]
        have h_left : T * (T ^ k * P * T * (Q * T) ^ (n - k)) =
            (T * T ^ k) * P * T * (Q * T) ^ (n - k) := by
          simp only [mul_assoc]
        rw [h_left, ← pow_succ' T k]
      have h_res :
          T * ((Q * T) ^ n * Q * T) =
            P * T * (Q * T) ^ (n + 1) + (Q * T) ^ (n + 1) * Q * T := by
        have hqt_pow : (Q * T) ^ n * Q * T = (Q * T) ^ (n + 1) := by
          rw [mul_assoc, ← pow_succ (Q * T) n]
        have hqt_pow2 : Q * T * (Q * T) ^ (n + 1) = (Q * T) ^ (n + 1) * Q * T := by
          rw [← pow_succ' (Q * T) (n + 1), pow_succ (Q * T) (n + 1), ← mul_assoc]
        calc
          T * ((Q * T) ^ n * Q * T)
              = T * (Q * T) ^ (n + 1) := by rw [hqt_pow]
          _ = (1 : Module.End ℝ E) * T * (Q * T) ^ (n + 1) := by rw [one_mul]
          _ = (P + Q) * T * (Q * T) ^ (n + 1) := by rw [hPQ.add_eq_one]
          _ = P * T * (Q * T) ^ (n + 1) + Q * T * (Q * T) ^ (n + 1) := by
              rw [add_mul, add_mul]
          _ = P * T * (Q * T) ^ (n + 1) + (Q * T) ^ (n + 1) * Q * T := by
              rw [hqt_pow2]
      have h_range_split :
          (∑ k ∈ Finset.range (n + 1),
              T ^ k * P * T * (Q * T) ^ (n + 1 - k)) =
            P * T * (Q * T) ^ (n + 1) +
              ∑ k ∈ Finset.range n,
                T ^ (k + 1) * P * T * (Q * T) ^ (n + 1 - (k + 1)) := by
        rw [Finset.sum_range_succ']
        simp only [Nat.sub_zero, pow_zero, one_mul]
        rw [add_comm]
      rw [h_markov, h_sum_shift, h_res]
      conv_rhs => rw [h_range_split]
      abel

/-- Orthogonality & subspace invariants of the discrete Mori-Zwanzig decomposition:
the residual `(Q * T) ^ n * Q * T` lies in `ker(P) = range(Q)`, the `n = 0` Markov term
lies in `ker(Q) = range(P)`, and every memory kernel term originates in `range(Q)`. -/
theorem discrete_mori_zwanzig_residual_orth
    {E : Type*} [AddCommGroup E] [Module ℝ E]
    (P Q T : Module.End ℝ E) (hPQ : MZProjection P Q) (n : ℕ) :
    P * ((Q * T) ^ n * Q * T) = 0 ∧
      Q * ((Q * T) ^ n * Q * T) = (Q * T) ^ n * Q * T ∧
      P * (P * T) = P * T ∧
      Q * (P * T) = 0 ∧
      ∀ k ∈ Finset.range n, (Q * T) ^ (n - k) = Q * T * (Q * T) ^ (n - k - 1) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · cases n with
    | zero =>
        simp only [pow_zero, one_mul]
        rw [← mul_assoc, hPQ.pq_zero, zero_mul]
    | succ m =>
        rw [pow_succ' (Q * T) m]
        have h_assoc :
            P * (Q * T * (Q * T) ^ m * Q * T) =
              (P * Q) * (T * (Q * T) ^ m * Q * T) := by
          simp only [mul_assoc]
        rw [h_assoc, hPQ.pq_zero, zero_mul]
  · cases n with
    | zero =>
        simp only [pow_zero, one_mul]
        rw [← mul_assoc, hPQ.q_idem]
    | succ m =>
        rw [pow_succ' (Q * T) m]
        have h_assoc :
            Q * (Q * T * (Q * T) ^ m * Q * T) =
              (Q * Q) * T * (Q * T) ^ m * Q * T := by
          simp only [mul_assoc]
        rw [h_assoc, hPQ.q_idem]
  · rw [← mul_assoc, hPQ.p_idem]
  · rw [← mul_assoc, hPQ.qp_zero, zero_mul]
  · intro k hk
    have hk_lt : k < n := Finset.mem_range.mp hk
    have hpos : 0 < n - k := Nat.sub_pos_of_lt hk_lt
    have h_eq : n - k = (n - k - 1) + 1 := (Nat.sub_add_cancel hpos).symm
    conv_lhs => rw [h_eq, pow_succ']

/-! ### 2. Finite-Dimensional Euclidean Orthogonal Projection Error Floor -/

/-- `d`-dimensional real Euclidean vector. -/
abbrev Vec (d : ℕ) := Fin d → ℝ

/-- Euclidean inner product on `Vec d`. -/
def dot {d : ℕ} (u v : Vec d) : ℝ := ∑ i : Fin d, u i * v i

/-- Squared Euclidean norm on `Vec d`. -/
def normSq {d : ℕ} (u : Vec d) : ℝ := dot u u

/-- Orthogonal projection matrix `P ∈ ℝ^{d × d}` (`Matrix.transpose P = P`, `P * P = P`). -/
structure OrthProjMat {d : ℕ} (P : Matrix (Fin d) (Fin d) ℝ) : Prop where
  symm : Matrix.transpose P = P
  idem : P * P = P

lemma dot_comm {d : ℕ} (u v : Vec d) : dot u v = dot v u := by
  unfold dot
  refine Finset.sum_congr rfl ?_
  intro i _
  ring

lemma dot_add_left {d : ℕ} (u v w : Vec d) :
    dot (u + v) w = dot u w + dot v w := by
  unfold dot
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl ?_
  intro i _
  simp only [Pi.add_apply]
  ring

lemma dot_add_right {d : ℕ} (u v w : Vec d) :
    dot u (v + w) = dot u v + dot u w := by
  rw [dot_comm u (v + w), dot_add_left v w u, dot_comm v u, dot_comm w u]

lemma normSq_add {d : ℕ} (u v : Vec d) :
    normSq (u + v) = normSq u + 2 * dot u v + normSq v := by
  unfold normSq
  rw [dot_add_left, dot_add_right, dot_add_right, dot_comm v u]
  ring

lemma normSq_nonneg {d : ℕ} (u : Vec d) : 0 ≤ normSq u := by
  unfold normSq dot
  refine Finset.sum_nonneg ?_
  intro i _
  exact mul_self_nonneg (u i)

lemma normSq_pos_of_ne_zero {d : ℕ} {u : Vec d} (hu : u ≠ 0) : 0 < normSq u := by
  have hne : ∃ i : Fin d, u i ≠ 0 := by
    by_contra h
    push Not at h
    exact hu (funext h)
  rcases hne with ⟨i₀, hi₀⟩
  have h_le : u i₀ * u i₀ ≤ normSq u := by
    unfold normSq dot
    exact Finset.single_le_sum (fun i _ => mul_self_nonneg (u i)) (Finset.mem_univ i₀)
  have h_pos : 0 < u i₀ * u i₀ := mul_self_pos.mpr hi₀
  linarith

lemma dot_mulVec_left {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) (u v : Vec d) :
    dot (A.mulVec u) v = dot u ((Matrix.transpose A).mulVec v) := by
  unfold dot
  simp only [Matrix.mulVec, Matrix.transpose_apply, dotProduct, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl ?_
  intro j _
  refine Finset.sum_congr rfl ?_
  intro i _
  ring

/-- Membership in the range of an idempotent matrix `P` is equivalent to `P *ᵥ yHat = yHat`. -/
lemma orthProj_mem_range_iff {d : ℕ} {P : Matrix (Fin d) (Fin d) ℝ}
    (hP : OrthProjMat P) (yHat : Vec d) :
    (∃ w : Vec d, yHat = P.mulVec w) ↔ P.mulVec yHat = yHat := by
  constructor
  · rintro ⟨w, rfl⟩
    rw [Matrix.mulVec_mulVec, hP.idem]
  · intro h
    exact ⟨yHat, h.symm⟩

/-- Every vector in `range(P)` is orthogonal to `Q *ᵥ v` where `Q = 1 - P`. -/
lemma orthProj_dot_P_Q_eq_zero {d : ℕ} {P : Matrix (Fin d) (Fin d) ℝ}
    (hP : OrthProjMat P) (u v : Vec d) :
    dot (P.mulVec u) (((1 : Matrix (Fin d) (Fin d) ℝ) - P).mulVec v) = 0 := by
  have hQ_vec : ((1 : Matrix (Fin d) (Fin d) ℝ) - P).mulVec v = v - P.mulVec v := by
    rw [Matrix.sub_mulVec, Matrix.one_mulVec]
  have hdot_neg : dot (P.mulVec u) (v - P.mulVec v) =
      dot (P.mulVec u) v - dot (P.mulVec u) (P.mulVec v) := by
    unfold dot
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl ?_
    intro i _
    simp only [Pi.sub_apply]
    ring
  have h_pp : dot (P.mulVec u) (P.mulVec v) = dot (P.mulVec u) v := by
    calc
      dot (P.mulVec u) (P.mulVec v)
          = dot u ((Matrix.transpose P).mulVec (P.mulVec v)) := dot_mulVec_left P u (P.mulVec v)
      _ = dot u (P.mulVec (P.mulVec v)) := by rw [hP.symm]
      _ = dot u ((P * P).mulVec v) := by rw [Matrix.mulVec_mulVec]
      _ = dot u (P.mulVec v) := by rw [hP.idem]
      _ = dot (P.mulVec u) v :=
        (by rw [dot_mulVec_left, hP.symm] : dot (P.mulVec u) v = dot u (P.mulVec v)).symm
  rw [hQ_vec, hdot_neg, h_pp, sub_self]

/-- Irreducible Markovian projection error floor: for any orthogonal projection `P`
(`Pᵀ = P`, `P * P = P`) and any memoryless predictor `yHat ∈ range(P)`,
1. Exact Pythagorean decomposition:
   `‖y - yHat‖² = ‖P y - yHat‖² + ‖Q y‖²`, where `Q = 1 - P`;
2. Irreducible floor: `‖Q y‖² ≤ ‖y - yHat‖²`;
3. Strict positivity: `Q y ≠ 0 → 0 < ‖Q y‖² ∧ 0 < ‖y - yHat‖²`. -/
theorem markov_projection_irreducible_error_floor
    {d : ℕ} (P : Matrix (Fin d) (Fin d) ℝ) (hP : OrthProjMat P)
    (y yHat : Vec d) (hRange : ∃ w : Vec d, yHat = P.mulVec w) :
    let Q : Matrix (Fin d) (Fin d) ℝ := 1 - P
    normSq (y - yHat) = normSq (P.mulVec y - yHat) + normSq (Q.mulVec y) ∧
      normSq (Q.mulVec y) ≤ normSq (y - yHat) ∧
      (Q.mulVec y ≠ 0 → 0 < normSq (Q.mulVec y) ∧ 0 < normSq (y - yHat)) := by
  intro Q
  have hyHat_fix : P.mulVec yHat = yHat := (orthProj_mem_range_iff hP yHat).mp hRange
  have h_proj_diff : P.mulVec (y - yHat) = P.mulVec y - yHat := by
    rw [Matrix.mulVec_sub, hyHat_fix]
  have h_decomp : y - yHat = (P.mulVec y - yHat) + Q.mulVec y := by
    have hQ_y : Q.mulVec y = y - P.mulVec y := by
      dsimp [Q]
      rw [Matrix.sub_mulVec, Matrix.one_mulVec]
    rw [hQ_y]
    ext i
    simp only [Pi.add_apply, Pi.sub_apply]
    ring
  have h_orth : dot (P.mulVec y - yHat) (Q.mulVec y) = 0 := by
    rw [← h_proj_diff]
    exact orthProj_dot_P_Q_eq_zero hP (y - yHat) y
  have h_pyth : normSq (y - yHat) = normSq (P.mulVec y - yHat) + normSq (Q.mulVec y) := by
    rw [h_decomp, normSq_add, h_orth, mul_zero, add_zero]
  have h_floor : normSq (Q.mulVec y) ≤ normSq (y - yHat) := by
    have h0 : 0 ≤ normSq (P.mulVec y - yHat) := normSq_nonneg _
    linarith
  refine ⟨h_pyth, h_floor, ?_⟩
  intro hQ_ne
  have hQ_pos : 0 < normSq (Q.mulVec y) := normSq_pos_of_ne_zero hQ_ne
  exact ⟨hQ_pos, lt_of_lt_of_le hQ_pos h_floor⟩

/-! ### 3. Prony Memory Kernel Exponential Truncation Bound -/

/-- Exact finite geometric sum identity `(1 - ρ) * ∑ k ∈ range m, ρ ^ k = 1 - ρ ^ m`. -/
lemma one_sub_mul_geom_sum (ρ : ℝ) (m : ℕ) :
    (1 - ρ) * (∑ k ∈ Finset.range m, ρ ^ k) = 1 - ρ ^ m := by
  induction m with
  | zero => simp
  | succ m ih =>
      rw [Finset.sum_range_succ, mul_add, ih, pow_succ]
      ring

/-- Finite geometric series upper bound for `0 ≤ ρ < 1`. -/
lemma geom_sum_le_inv_one_sub {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (m : ℕ) :
    ∑ k ∈ Finset.range m, ρ ^ k ≤ 1 / (1 - ρ) := by
  have h1ρ : 0 < 1 - ρ := sub_pos.mpr hρ1
  have hmul : (1 - ρ) * (∑ k ∈ Finset.range m, ρ ^ k) ≤ 1 := by
    rw [one_sub_mul_geom_sum]
    have hpow : 0 ≤ ρ ^ m := pow_nonneg hρ0 m
    linarith
  exact (le_div_iff₀' h1ρ).mpr hmul

/-- Prony memory kernel exponential tail truncation bound:
if `|K τ| ≤ C * ρ ^ τ` with `0 ≤ ρ < 1`, `0 ≤ C`, and `|u s| ≤ U` (`0 ≤ U`),
then truncating lags `τ ≥ W` up to horizon `n` incurs error at most
`C * U * (ρ ^ W / (1 - ρ))`. -/
theorem prony_memory_truncation_bound
    (K u : ℕ → ℝ) (C ρ U : ℝ) (W n : ℕ)
    (hC : 0 ≤ C) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hU : 0 ≤ U)
    (hK : ∀ τ : ℕ, |K τ| ≤ C * ρ ^ τ)
    (hu : ∀ s : ℕ, |u s| ≤ U) :
    |∑ τ ∈ Finset.Ico W (n + 1), K τ * u (n - τ)| ≤ C * U * (ρ ^ W / (1 - ρ)) := by
  have h_abs :
      |∑ τ ∈ Finset.Ico W (n + 1), K τ * u (n - τ)| ≤
        ∑ τ ∈ Finset.Ico W (n + 1), |K τ * u (n - τ)| :=
    Finset.abs_sum_le_sum_abs _ _
  have h_term :
      ∑ τ ∈ Finset.Ico W (n + 1), |K τ * u (n - τ)| ≤
        ∑ τ ∈ Finset.Ico W (n + 1), C * U * ρ ^ τ := by
    refine Finset.sum_le_sum ?_
    intro τ _
    rw [abs_mul]
    have hKτ := hK τ
    have huτ := hu (n - τ)
    have hCU : 0 ≤ C * ρ ^ τ := mul_nonneg hC (pow_nonneg hρ0 τ)
    have h_mul := mul_le_mul hKτ huτ (abs_nonneg _) hCU
    linarith [h_mul]
  have h_factor :
      (∑ τ ∈ Finset.Ico W (n + 1), C * U * ρ ^ τ) =
        C * U * ∑ τ ∈ Finset.Ico W (n + 1), ρ ^ τ := by
    rw [← Finset.mul_sum]
  have h_ico_bound : ∑ τ ∈ Finset.Ico W (n + 1), ρ ^ τ ≤ ρ ^ W / (1 - ρ) := by
    by_cases hW : W ≤ n + 1
    · have h_shift :
          (∑ τ ∈ Finset.Ico W (n + 1), ρ ^ τ) =
            ρ ^ W * ∑ k ∈ Finset.range (n + 1 - W), ρ ^ k := by
        rw [Finset.sum_Ico_eq_sum_range, Finset.mul_sum]
        refine Finset.sum_congr rfl ?_
        intro k _
        rw [pow_add]
      rw [h_shift]
      have h_geom := geom_sum_le_inv_one_sub hρ0 hρ1 (n + 1 - W)
      have h_pow_nn : 0 ≤ ρ ^ W := pow_nonneg hρ0 W
      calc
        ρ ^ W * ∑ k ∈ Finset.range (n + 1 - W), ρ ^ k
            ≤ ρ ^ W * (1 / (1 - ρ)) := mul_le_mul_of_nonneg_left h_geom h_pow_nn
        _ = ρ ^ W / (1 - ρ) := by ring
    · have h_empty : Finset.Ico W (n + 1) = ∅ := Finset.Ico_eq_empty_of_le (Nat.le_of_not_ge hW)
      rw [h_empty, Finset.sum_empty]
      have h1ρ : 0 < 1 - ρ := sub_pos.mpr hρ1
      positivity
  have h_CU_nn : 0 ≤ C * U := mul_nonneg hC hU
  calc
    |∑ τ ∈ Finset.Ico W (n + 1), K τ * u (n - τ)|
        ≤ ∑ τ ∈ Finset.Ico W (n + 1), |K τ * u (n - τ)| := h_abs
    _ ≤ ∑ τ ∈ Finset.Ico W (n + 1), C * U * ρ ^ τ := h_term
    _ = C * U * ∑ τ ∈ Finset.Ico W (n + 1), ρ ^ τ := h_factor
    _ ≤ C * U * (ρ ^ W / (1 - ρ)) := mul_le_mul_of_nonneg_left h_ico_bound h_CU_nn

/-! ### 4. Exact Parameter Counts & `W`-Independence (`src/tan_tissue/models.py`) -/

/-- Trainable parameters in a standard biased linear layer `nn.Linear(in_dim, out_dim)`. -/
def linearParams (in_dim out_dim : ℕ) : ℕ := in_dim * out_dim + out_dim

/-- Trainable parameters in a bias-free linear layer `nn.Linear(in_dim, out_dim, bias=False)`. -/
def linearNoBiasParams (in_dim out_dim : ℕ) : ℕ := in_dim * out_dim

/-- Stage 1 rectified surprise threshold `eps_raw` (`d_u = 4`). -/
def m3Stage1SurpriseParams : ℕ := 4

/-- Stage 2 2-head temporal attention (`q_projs`, `k_projs`, `v_projs`, `gamma_raw`). -/
def m3Stage2AttnParams : ℕ :=
  2 * linearParams (4 + 4) 1 + 2 * linearParams 4 1 + 2 * linearParams 4 2 + 2

/-- Stage 3 bias-free surprise modulation `W_s : Linear(4, 4, bias=False)`. -/
def m3Stage3ModParams : ℕ := linearNoBiasParams 4 4

/-- Stage 4 dissipative latent ODE (`state_mlp : 16 → 16 → 4`, `alpha_z_raw`, `lambda_raw`). -/
def m3Stage4OdeParams : ℕ := linearParams 16 16 + linearParams 16 4 + 4 + 4

/-- Stage 5 physics-locked phenotypic readout (`readout_mlp : 8 → 12 → 4`). -/
def m3Stage5ReadoutParams : ℕ := linearParams (4 + 4) 12 + linearParams 12 4

/-- Total trainable parameters of `M3TANCell` (and `M2NoMetricTAN`) parameterized by window `W`. -/
def m3TanCellParams (_W : ℕ) : ℕ :=
  m3Stage1SurpriseParams + m3Stage2AttnParams + m3Stage3ModParams +
    m3Stage4OdeParams + m3Stage5ReadoutParams

/-- Arbitrary-width `TAN-Cell` parameter formula parameterized by window `W`. -/
def tanCellParamsGeneral
    (d_u d_z n_heads d_v h_state h_ro n_out _W : ℕ) : ℕ :=
  d_u +
    (n_heads * linearParams (d_z + d_u) 1 + n_heads * linearParams d_u 1 +
      n_heads * linearParams d_u d_v + n_heads) +
    linearNoBiasParams d_u d_u +
    (linearParams (d_u + n_heads * d_v + d_u + d_z) h_state +
      linearParams h_state d_z + d_z + d_z) +
    (linearParams (d_z + d_u) h_ro + linearParams h_ro n_out)

/-- Total trainable parameters of `M0MarkovMLP` (`4 → 24 → 16 → 4`). -/
def m0MarkovParams : ℕ :=
  linearParams 4 24 + linearParams 24 16 + linearParams 16 4

/-- Total trainable parameters of `M1OverparamMLP` (`(4 + 4W + 4) → 192 → 192 → 128 → 8`). -/
def m1OverparamParams (W : ℕ) : ℕ :=
  linearParams (4 + W * 4 + 4) 192 + linearParams 192 192 +
    linearParams 192 128 + linearParams 128 8

/-- Optional RG-minimal canonical `TAN-Cell` blueprint (`track01` §2.2 eq. 2.6, §3.2). -/
def tanBlueprintParams (M_in d_h C_heads d_v K M _W : ℕ) : ℕ :=
  (M_in + 1) * d_h + 2 * d_h +
    (C_heads * (3 * d_h + 3) + C_heads * d_v * d_h) +
    (2 * d_h * d_h + 2 * d_h) +
    K * (d_h + M_in + 1) +
    M * (d_h + M_in + 1)

/-- Exact `M3TANCell` parameter count `578` with stage-by-stage breakdown matching `models.py`. -/
theorem m3_tan_cell_exact_params_578 :
    m3Stage1SurpriseParams = 4 ∧
      m3Stage2AttnParams = 50 ∧
      m3Stage3ModParams = 16 ∧
      m3Stage4OdeParams = 348 ∧
      m3Stage5ReadoutParams = 160 ∧
      4 + 50 + 16 + 348 + 160 = 578 ∧
      (∀ W : ℕ, m3TanCellParams W = 578) ∧
      tanCellParamsGeneral 4 4 2 2 16 12 4 5 = 578 := by
  refine ⟨rfl, ?_, rfl, ?_, ?_, rfl, ?_, ?_⟩
  · decide
  · decide
  · decide
  · intro W
    rfl
  · decide

/-- Exact `M0MarkovMLP` parameter count `588` with layer breakdown matching `models.py`. -/
theorem m0_exact_params_588 :
    linearParams 4 24 = 120 ∧
      linearParams 24 16 = 400 ∧
      linearParams 16 4 = 68 ∧
      120 + 400 + 68 = 588 ∧
      m0MarkovParams = 588 := by
  refine ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- Exact `M1OverparamMLP` parameter count `68360` at `W = 5` and linear scaling `64520 + 768 * W`. -/
theorem m1_exact_params_68360 :
    linearParams (4 + 5 * 4 + 4) 192 = 5568 ∧
      linearParams 192 192 = 37056 ∧
      linearParams 192 128 = 24704 ∧
      linearParams 128 8 = 1032 ∧
      5568 + 37056 + 24704 + 1032 = 68360 ∧
      m1OverparamParams 5 = 68360 ∧
      (∀ W : ℕ, m1OverparamParams W = 64520 + 768 * W) := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_⟩
  intro W
  unfold m1OverparamParams linearParams
  ring

/-- `TAN-Cell` parameter count is strictly `O(1)` (independent of temporal window length `W`),
both for `M3TANCell` and for arbitrary widths `tanCellParamsGeneral`. -/
theorem tan_cell_params_independent_of_W :
    (∀ W₁ W₂ : ℕ, m3TanCellParams W₁ = m3TanCellParams W₂) ∧
      (∀ d_u d_z n_heads d_v h_state h_ro n_out W₁ W₂ : ℕ,
        tanCellParamsGeneral d_u d_z n_heads d_v h_state h_ro n_out W₁ =
          tanCellParamsGeneral d_u d_z n_heads d_v h_state h_ro n_out W₂) := by
  refine ⟨?_, ?_⟩
  · intro W₁ W₂
    rfl
  · intro d_u d_z n_heads d_v h_state h_ro n_out W₁ W₂
    rfl

/-- Canonical RG-minimal `TAN-Cell` blueprint (`P = 560`) is likewise `W`-independent. -/
theorem tan_blueprint_params_independent_of_W :
    (∀ M_in d_h C_heads d_v K M W₁ W₂ : ℕ,
      tanBlueprintParams M_in d_h C_heads d_v K M W₁ =
        tanBlueprintParams M_in d_h C_heads d_v K M W₂) ∧
      (∀ W : ℕ, tanBlueprintParams 6 9 3 3 4 4 W = 560) := by
  refine ⟨?_, ?_⟩
  · intro M_in d_h C_heads d_v K M W₁ W₂
    rfl
  · intro W
    rfl

/-! ### 5. Kernel Axiom Audit -/

#print axioms discrete_mori_zwanzig_dyson_identity
#print axioms discrete_mori_zwanzig_residual_orth
#print axioms orthProj_mem_range_iff
#print axioms markov_projection_irreducible_error_floor
#print axioms prony_memory_truncation_bound
#print axioms m3_tan_cell_exact_params_578
#print axioms m0_exact_params_588
#print axioms m1_exact_params_68360
#print axioms tan_cell_params_independent_of_W
#print axioms tan_blueprint_params_independent_of_W

end TANTissue.MoriZwanzig
