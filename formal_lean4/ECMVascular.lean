import Mathlib.Basic.Real.Basic
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Data.Finset.Card
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.Fin
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.GCongr

/-!
# Module 11: 3D Nematic ECM Q-Tensor & Implicit Upwind ADR Box Invariance

Namespace: `TANTissue.ECMVascular`

Formalizes the core mathematical foundations of Phase 2 (`research_phase2_ecm_vascular/`):

1. **Theorem 1 (`antiparallel_vector_cancellation_vs_q_tensor_preservation`)**:
   Equal-weight antiparallel vector averaging vanishes (`vecAvg n (-n) = 0`), whereas nematic
   tensor averaging `qAvg n (-n) = nematicQ n` preserves exact symmetry, trace `0`, Frobenius norm
   squared `2 / 3 > 0`, and principal eigenvalue `2 / 3` along `n`
   (`S_ECM = (3 / 2) * (2 / 3) = 1`).
2. **Theorem 2 (`nematic_contact_guidance_mobility_pos_def`)**:
   The contact-guidance mobility tensor `M_guid(n, alpha) = I + alpha * Q(n)` satisfies the exact
   quadratic form `(1 - alpha / 3) * ||v||^2 + alpha * (n . v)^2`, strict positive definiteness
   for `0 <= alpha < 3`, exact axial (`1 + 2*alpha/3`) vs orthogonal (`1 - alpha/3`) mobilities,
   strict anisotropy ratio `> 1` for `alpha > 0`, and concrete witness at `alpha = 2`
   (`7 / 3` vs `1 / 3`).
3. **Theorem 3 (`implicit_upwind_adr_3d_m_matrix_row_dominance_and_box`)**:
   Unconditional M-matrix strict row diagonal dominance (`margin >= 1 + dt * (kappa + gamma) >= 1`)
   for the 3D implicit upwind ADR operator for all `a_x, a_y, a_z, alpha >= 0` (including
   `CFL_adv = 81000`), full 3D grid Discrete Maximum Principle (`lower` and `upper`), and
   unconditional `[0, C_star]` box invariance for any exact solution on `Grid3D Nx Ny Nz`.
4. **Theorem 4 (`hepatic_lobule_monotone_zonation_under_implicit_upwind`)**:
   Strict geometric decay `0 < c_{i+1} < c_i <= c_inflow` and strict `Zone 1 > Zone 2 > Zone 3`
   spatial zonation for both steady and transient 1D implicit-upwind sinusoid chains across all
   `a > 0, k > 0`, including `a = 81000`.
5. **Theorem 5 (`ecm_vascular_tan_cell_exact_params_692`)**:
   Exact parameter accounting (`7 + 74 + 28 + 348 + 235 = 692`) matching `ECMVascularTANCell`,
   strict `O(1)`-in-`W` parameter invariance, and FP32 memory footprint `< 2.2%` of 128 KB GPU SMEM.
-/

namespace TANTissue.ECMVascular

open scoped BigOperators

/-! ## Section 1: 3D Nematic ECM Q-Tensor Algebra & Antiparallel Preservation -/

section NematicQTensor

/-- 3D Euclidean dot product on `Fin 3 → ℝ`. -/
def dot3 (u v : Fin 3 → ℝ) : ℝ :=
  ∑ i : Fin 3, u i * v i

/-- 3D Euclidean squared norm `||v||^2` on `Fin 3 → ℝ`. -/
def normSq3 (v : Fin 3 → ℝ) : ℝ :=
  ∑ i : Fin 3, v i ^ 2

/-- Unit 3D vector predicate `normSq3 n = 1`. -/
def isUnitVec3 (n : Fin 3 → ℝ) : Prop :=
  normSq3 n = 1

/-- Kronecker delta `delta_{ij}` on `Fin 3`. -/
def kroneckerDelta (i j : Fin 3) : ℝ :=
  if i = j then 1 else 0

/-- 3D traceless symmetric nematic ECM tensor `Q_{ij}(n) = n_i n_j - (1/3) delta_{ij}`. -/
noncomputable def nematicQ (n : Fin 3 → ℝ) (i j : Fin 3) : ℝ :=
  n i * n j - (1 / 3 : ℝ) * kroneckerDelta i j

/-- Equal-weight linear vector average `(1/2)(u + v)`. -/
noncomputable def vecAvg (u v : Fin 3 → ℝ) (i : Fin 3) : ℝ :=
  (1 / 2 : ℝ) * (u i + v i)

/-- Equal-weight nematic Q-tensor average `(1/2)(Q(u) + Q(v))`. -/
noncomputable def qAvg (u v : Fin 3 → ℝ) (i j : Fin 3) : ℝ :=
  (1 / 2 : ℝ) * (nematicQ u i j + nematicQ v i j)

/-- Squared Frobenius norm `sum_{i,j} A_{ij}^2` of a `3 x 3` matrix. -/
def frobeniusNormSq3 (A : Fin 3 → Fin 3 → ℝ) : ℝ :=
  ∑ i : Fin 3, ∑ j : Fin 3, (A i j) ^ 2

/-- Matrix trace `sum_i A_{ii}` of a `3 x 3` matrix. -/
def trace3 (A : Fin 3 → Fin 3 → ℝ) : ℝ :=
  ∑ i : Fin 3, A i i

/-- Matrix-vector product `(A v)_i = sum_j A_{ij} v_j`. -/
def matVec3 (A : Fin 3 → Fin 3 → ℝ) (v : Fin 3 → ℝ) (i : Fin 3) : ℝ :=
  ∑ j : Fin 3, A i j * v j

/-- Canonical unit basis vector along axis 0 (`(1, 0, 0)`). -/
def unitE0 : Fin 3 → ℝ :=
  fun i : Fin 3 => if i = 0 then (1 : ℝ) else 0

/-- Canonical unit basis vector along axis 1 (`(0, 1, 0)`). -/
def unitE1 : Fin 3 → ℝ :=
  fun i : Fin 3 => if i = 1 then (1 : ℝ) else 0

private lemma unitE0_isUnit : isUnitVec3 unitE0 := by
  unfold isUnitVec3 normSq3 unitE0
  rw [Fin.sum_univ_three]
  norm_num

private lemma unitE1_isUnit : isUnitVec3 unitE1 := by
  unfold isUnitVec3 normSq3 unitE1
  rw [Fin.sum_univ_three]
  norm_num

private lemma dot3_unitE0_unitE1 : dot3 unitE0 unitE1 = 0 := by
  unfold dot3 unitE0 unitE1
  rw [Fin.sum_univ_three]
  norm_num

private lemma kroneckerDelta_symm (i j : Fin 3) :
    kroneckerDelta i j = kroneckerDelta j i := by
  unfold kroneckerDelta
  by_cases h : i = j
  · subst h
    rfl
  · have hji : j ≠ i := Ne.symm h
    simp [h, hji]

private lemma nematicQ_antiparallel (n : Fin 3 → ℝ) (i j : Fin 3) :
    nematicQ (-n) i j = nematicQ n i j := by
  unfold nematicQ
  simp [Pi.neg_apply]

private lemma qAvg_antiparallel (n : Fin 3 → ℝ) (i j : Fin 3) :
    qAvg n (-n) i j = nematicQ n i j := by
  unfold qAvg
  rw [nematicQ_antiparallel]
  ring

/-- **Theorem 1 (`antiparallel_vector_cancellation_vs_q_tensor_preservation`)**:
1. Antiparallel linear vector average vanishes identically (`vecAvg n (-n) = 0`, `normSq3 = 0`).
2. Antiparallel nematic tensor average preserves `Q(n)` (`qAvg n (-n) = Q(n)`) and symmetry.
3. Exact tracelessness `trace3 (qAvg n (-n)) = 0` for every unit vector `n`.
4. Exact Frobenius norm squared `frobeniusNormSq3 (qAvg n (-n)) = 2 / 3 > 0`.
5. Exact principal eigenvalue `2 / 3` along `n` (`matVec3 (qAvg n (-n)) n i = (2 / 3) * n i`),
   giving `S_ECM = (3 / 2) * (2 / 3) = 1`.
6. Non-vacuous unit-vector witness `∃ n₀, isUnitVec3 n₀`. -/
theorem antiparallel_vector_cancellation_vs_q_tensor_preservation :
    (∀ (n : Fin 3 → ℝ), isUnitVec3 n →
      ((∀ i : Fin 3, vecAvg n (-n) i = 0) ∧ normSq3 (vecAvg n (-n)) = 0) ∧
      ((∀ i j : Fin 3, qAvg n (-n) i j = nematicQ n i j) ∧
        (∀ i j : Fin 3, nematicQ n i j = nematicQ n j i)) ∧
      trace3 (qAvg n (-n)) = 0 ∧
      (frobeniusNormSq3 (qAvg n (-n)) = 2 / 3 ∧ 0 < frobeniusNormSq3 (qAvg n (-n))) ∧
      ((∀ i : Fin 3, matVec3 (qAvg n (-n)) n i = (2 / 3 : ℝ) * n i) ∧
        ((3 / 2 : ℝ) * (2 / 3 : ℝ) = 1))) ∧
    (∃ n₀ : Fin 3 → ℝ, isUnitVec3 n₀) := by
  refine ⟨?_, ⟨unitE0, unitE0_isUnit⟩⟩
  intro n hn
  have hunit_sum : n 0 ^ 2 + n 1 ^ 2 + n 2 ^ 2 = 1 := by
    unfold isUnitVec3 normSq3 at hn
    rwa [Fin.sum_univ_three] at hn
  have hvec_zero : ∀ i : Fin 3, vecAvg n (-n) i = 0 := by
    intro i
    unfold vecAvg
    simp [Pi.neg_apply]
  have hnorm_zero : normSq3 (vecAvg n (-n)) = 0 := by
    unfold normSq3
    simp [hvec_zero]
  have hq_eq : ∀ i j : Fin 3, qAvg n (-n) i j = nematicQ n i j :=
    qAvg_antiparallel n
  have hq_symm : ∀ i j : Fin 3, nematicQ n i j = nematicQ n j i := by
    intro i j
    unfold nematicQ
    rw [mul_comm (n i) (n j), kroneckerDelta_symm i j]
  have htrace : trace3 (qAvg n (-n)) = 0 := by
    unfold trace3
    simp only [hq_eq, nematicQ, kroneckerDelta, Fin.sum_univ_three, ↓reduceIte]
    linarith
  have hfrob : frobeniusNormSq3 (qAvg n (-n)) = 2 / 3 := by
    unfold frobeniusNormSq3
    simp only [hq_eq, nematicQ, kroneckerDelta, Fin.sum_univ_three]
    have h01 : ((0 : Fin 3) ≠ 1) := by decide
    have h02 : ((0 : Fin 3) ≠ 2) := by decide
    have h10 : ((1 : Fin 3) ≠ 0) := by decide
    have h12 : ((1 : Fin 3) ≠ 2) := by decide
    have h20 : ((2 : Fin 3) ≠ 0) := by decide
    have h21 : ((2 : Fin 3) ≠ 1) := by decide
    simp only [h01, h02, h10, h12, h20, h21, ↓reduceIte]
    calc
      (n 0 * n 0 - 1 / 3 * 1) ^ 2 + (n 0 * n 1 - 1 / 3 * 0) ^ 2 +
            (n 0 * n 2 - 1 / 3 * 0) ^ 2 +
          ((n 1 * n 0 - 1 / 3 * 0) ^ 2 + (n 1 * n 1 - 1 / 3 * 1) ^ 2 +
            (n 1 * n 2 - 1 / 3 * 0) ^ 2) +
          ((n 2 * n 0 - 1 / 3 * 0) ^ 2 + (n 2 * n 1 - 1 / 3 * 0) ^ 2 +
            (n 2 * n 2 - 1 / 3 * 1) ^ 2)
          = (n 0 ^ 2 + n 1 ^ 2 + n 2 ^ 2) ^ 2 -
              (2 / 3 : ℝ) * (n 0 ^ 2 + n 1 ^ 2 + n 2 ^ 2) + 1 / 3 := by
        ring
      _ = 1 ^ 2 - (2 / 3 : ℝ) * 1 + 1 / 3 := by rw [hunit_sum]
      _ = 2 / 3 := by norm_num
  have fin3_forall : ∀ (P : Fin 3 → Prop), P 0 → P 1 → P 2 → ∀ i : Fin 3, P i := by
    intro P h0 h1 h2 ⟨ival, hival⟩
    match ival, hival with
    | 0, _ => exact h0
    | 1, _ => exact h1
    | 2, _ => exact h2
  have heig : ∀ i : Fin 3, matVec3 (qAvg n (-n)) n i = (2 / 3 : ℝ) * n i := by
    refine fin3_forall _ ?_ ?_ ?_
    · unfold matVec3
      simp only [hq_eq, nematicQ, kroneckerDelta, Fin.sum_univ_three]
      have h01 : ((0 : Fin 3) ≠ 1) := by decide
      have h02 : ((0 : Fin 3) ≠ 2) := by decide
      simp only [h01, h02, ↓reduceIte]
      calc
        (n 0 * n 0 - 1 / 3 * 1) * n 0 + (n 0 * n 1 - 1 / 3 * 0) * n 1 +
            (n 0 * n 2 - 1 / 3 * 0) * n 2
            = (n 0 ^ 2 + n 1 ^ 2 + n 2 ^ 2 - 1 / 3) * n 0 := by ring
        _ = (1 - 1 / 3) * n 0 := by rw [hunit_sum]
        _ = (2 / 3 : ℝ) * n 0 := by ring
    · unfold matVec3
      simp only [hq_eq, nematicQ, kroneckerDelta, Fin.sum_univ_three]
      have h10 : ((1 : Fin 3) ≠ 0) := by decide
      have h12 : ((1 : Fin 3) ≠ 2) := by decide
      simp only [h10, h12, ↓reduceIte]
      calc
        (n 1 * n 0 - 1 / 3 * 0) * n 0 + (n 1 * n 1 - 1 / 3 * 1) * n 1 +
            (n 1 * n 2 - 1 / 3 * 0) * n 2
            = (n 0 ^ 2 + n 1 ^ 2 + n 2 ^ 2 - 1 / 3) * n 1 := by ring
        _ = (1 - 1 / 3) * n 1 := by rw [hunit_sum]
        _ = (2 / 3 : ℝ) * n 1 := by ring
    · unfold matVec3
      simp only [hq_eq, nematicQ, kroneckerDelta, Fin.sum_univ_three]
      have h20 : ((2 : Fin 3) ≠ 0) := by decide
      have h21 : ((2 : Fin 3) ≠ 1) := by decide
      simp only [h20, h21, ↓reduceIte]
      calc
        (n 2 * n 0 - 1 / 3 * 0) * n 0 + (n 2 * n 1 - 1 / 3 * 0) * n 1 +
            (n 2 * n 2 - 1 / 3 * 1) * n 2
            = (n 0 ^ 2 + n 1 ^ 2 + n 2 ^ 2 - 1 / 3) * n 2 := by ring
        _ = (1 - 1 / 3) * n 2 := by rw [hunit_sum]
        _ = (2 / 3 : ℝ) * n 2 := by ring
  refine ⟨⟨hvec_zero, hnorm_zero⟩, ⟨hq_eq, hq_symm⟩, htrace, ⟨hfrob, ?_⟩, ⟨heig, by norm_num⟩⟩
  linarith

end NematicQTensor

/-! ## Section 2: Nematic Contact-Guidance Mobility Tensor Positivity & Anisotropy -/

section ContactGuidanceMobility

/-- Nematic contact-guidance mobility tensor `M_{guid}(n, alpha) = I + alpha * Q(n)`. -/
noncomputable def mobilityTensor (n : Fin 3 → ℝ) (alpha : ℝ) (i j : Fin 3) : ℝ :=
  kroneckerDelta i j + alpha * nematicQ n i j

/-- Quadratic form `v^T M_{guid}(n, alpha) v`. -/
noncomputable def mobilityQuadForm (n : Fin 3 → ℝ) (alpha : ℝ) (v : Fin 3 → ℝ) : ℝ :=
  ∑ i : Fin 3, ∑ j : Fin 3, v i * (mobilityTensor n alpha i j * v j)

private lemma mobilityQuadForm_identity (n v : Fin 3 → ℝ) (alpha : ℝ) :
    mobilityQuadForm n alpha v = (1 - alpha / 3) * normSq3 v + alpha * (dot3 n v) ^ 2 := by
  unfold mobilityQuadForm mobilityTensor nematicQ kroneckerDelta normSq3 dot3
  simp only [Fin.sum_univ_three]
  have h01 : ((0 : Fin 3) ≠ 1) := by decide
  have h02 : ((0 : Fin 3) ≠ 2) := by decide
  have h10 : ((1 : Fin 3) ≠ 0) := by decide
  have h12 : ((1 : Fin 3) ≠ 2) := by decide
  have h20 : ((2 : Fin 3) ≠ 0) := by decide
  have h21 : ((2 : Fin 3) ≠ 1) := by decide
  simp only [h01, h02, h10, h12, h20, h21, ↓reduceIte]
  ring

private lemma normSq3_pos_of_ne_zero (v : Fin 3 → ℝ) (hv : ∃ i : Fin 3, v i ≠ 0) :
    0 < normSq3 v := by
  rcases hv with ⟨i, hi⟩
  unfold normSq3
  rw [Fin.sum_univ_three]
  have h0 : 0 ≤ v 0 ^ 2 := sq_nonneg (v 0)
  have h1 : 0 ≤ v 1 ^ 2 := sq_nonneg (v 1)
  have h2 : 0 ≤ v 2 ^ 2 := sq_nonneg (v 2)
  have hpos : 0 < v i ^ 2 := sq_pos_of_ne_zero hi
  rcases i with ⟨ival, hival⟩
  match ival, hival with
  | 0, _ =>
    change 0 < v 0 ^ 2 at hpos
    linarith
  | 1, _ =>
    change 0 < v 1 ^ 2 at hpos
    linarith
  | 2, _ =>
    change 0 < v 2 ^ 2 at hpos
    linarith

private lemma matVec3_mobilityTensor_eq (n v : Fin 3 → ℝ) (alpha : ℝ) :
    ∀ i : Fin 3, matVec3 (mobilityTensor n alpha) v i =
      (1 - (1 / 3 : ℝ) * alpha) * v i + alpha * dot3 n v * n i := by
  intro ⟨ival, hival⟩
  match ival, hival with
  | 0, _ =>
    change matVec3 (mobilityTensor n alpha) v 0 =
      (1 - (1 / 3 : ℝ) * alpha) * v 0 + alpha * dot3 n v * n 0
    unfold matVec3 mobilityTensor nematicQ kroneckerDelta dot3
    simp only [Fin.sum_univ_three]
    have h01 : ((0 : Fin 3) ≠ 1) := by decide
    have h02 : ((0 : Fin 3) ≠ 2) := by decide
    simp only [h01, h02, ↓reduceIte]
    ring
  | 1, _ =>
    change matVec3 (mobilityTensor n alpha) v 1 =
      (1 - (1 / 3 : ℝ) * alpha) * v 1 + alpha * dot3 n v * n 1
    unfold matVec3 mobilityTensor nematicQ kroneckerDelta dot3
    simp only [Fin.sum_univ_three]
    have h10 : ((1 : Fin 3) ≠ 0) := by decide
    have h12 : ((1 : Fin 3) ≠ 2) := by decide
    simp only [h10, h12, ↓reduceIte]
    ring
  | 2, _ =>
    change matVec3 (mobilityTensor n alpha) v 2 =
      (1 - (1 / 3 : ℝ) * alpha) * v 2 + alpha * dot3 n v * n 2
    unfold matVec3 mobilityTensor nematicQ kroneckerDelta dot3
    simp only [Fin.sum_univ_three]
    have h20 : ((2 : Fin 3) ≠ 0) := by decide
    have h21 : ((2 : Fin 3) ≠ 1) := by decide
    simp only [h20, h21, ↓reduceIte]
    ring

/-- **Theorem 2 (`nematic_contact_guidance_mobility_pos_def`)**:
1. Exact quadratic-form identity:
   `v^T (I + alpha Q(n)) v = (1 - alpha/3)||v||^2 + alpha (n . v)^2`.
2. Strict positive definiteness for all `0 <= alpha < 3` and nonzero `v`.
3. Exact directional eigenvalues & quadratic forms along the fiber (`1 + 2*alpha/3`)
   and orthogonal to the fiber (`1 - alpha/3`) under `isUnitVec3 n`.
4. Strict directional anisotropy ratio `(1 + 2*alpha/3) / (1 - alpha/3) > 1` for `0 < alpha < 3`.
5. Concrete witness at `DEFAULT_ALPHA_GUID_CAP = 2` (`7 / 3` axial, `1 / 3 > 0` orthogonal,
   ratio `7 > 1`). -/
theorem nematic_contact_guidance_mobility_pos_def :
    (∀ (n v : Fin 3 → ℝ) (alpha : ℝ),
      mobilityQuadForm n alpha v = (1 - alpha / 3) * normSq3 v + alpha * (dot3 n v) ^ 2) ∧
    (∀ (n v : Fin 3 → ℝ) (alpha : ℝ),
      0 ≤ alpha → alpha < 3 → (∃ i : Fin 3, v i ≠ 0) →
      (1 - alpha / 3) * normSq3 v ≤ mobilityQuadForm n alpha v ∧
      0 < mobilityQuadForm n alpha v) ∧
    (∀ (n : Fin 3 → ℝ) (alpha : ℝ), isUnitVec3 n →
      mobilityQuadForm n alpha n = 1 + (2 / 3 : ℝ) * alpha ∧
      (∀ i : Fin 3, matVec3 (mobilityTensor n alpha) n i = (1 + (2 / 3 : ℝ) * alpha) * n i) ∧
      (∀ v : Fin 3 → ℝ, dot3 n v = 0 →
        (∀ i : Fin 3, matVec3 (mobilityTensor n alpha) v i = (1 - (1 / 3 : ℝ) * alpha) * v i) ∧
        (normSq3 v = 1 → mobilityQuadForm n alpha v = 1 - (1 / 3 : ℝ) * alpha))) ∧
    (∀ alpha : ℝ, 0 < alpha → alpha < 3 →
      0 < 1 - (1 / 3 : ℝ) * alpha ∧
      1 < (1 + (2 / 3 : ℝ) * alpha) / (1 - (1 / 3 : ℝ) * alpha)) ∧
    (isUnitVec3 unitE0 ∧ isUnitVec3 unitE1 ∧ dot3 unitE0 unitE1 = 0 ∧
      mobilityQuadForm unitE0 2 unitE0 = 7 / 3 ∧
      mobilityQuadForm unitE0 2 unitE1 = 1 / 3 ∧
      0 < mobilityQuadForm unitE0 2 unitE1 ∧
      mobilityQuadForm unitE0 2 unitE0 / mobilityQuadForm unitE0 2 unitE1 = 7 ∧
      1 < mobilityQuadForm unitE0 2 unitE0 / mobilityQuadForm unitE0 2 unitE1) := by
  refine ⟨mobilityQuadForm_identity, ?_, ?_, ?_, ?_⟩
  · intro n v alpha halpha0 halpha3 hv
    rw [mobilityQuadForm_identity]
    have hnorm : 0 < normSq3 v := normSq3_pos_of_ne_zero v hv
    have hcoeff : 0 < 1 - alpha / 3 := by linarith
    have hbase : 0 < (1 - alpha / 3) * normSq3 v := mul_pos hcoeff hnorm
    have hquad_nonneg : 0 ≤ alpha * (dot3 n v) ^ 2 :=
      mul_nonneg halpha0 (sq_nonneg (dot3 n v))
    exact ⟨by linarith, by linarith⟩
  · intro n alpha hn
    have hdot_nn : dot3 n n = 1 := by
      unfold dot3
      unfold isUnitVec3 normSq3 at hn
      calc
        ∑ i : Fin 3, n i * n i = ∑ i : Fin 3, n i ^ 2 := by
          refine Finset.sum_congr rfl (fun i _ => ?_)
          ring
        _ = 1 := hn
    have hnorm_n : normSq3 n = 1 := hn
    refine ⟨?_, ?_, ?_⟩
    · rw [mobilityQuadForm_identity, hnorm_n, hdot_nn]
      ring
    · intro i
      rw [matVec3_mobilityTensor_eq, hdot_nn]
      ring
    · intro v hnv
      refine ⟨?_, ?_⟩
      · intro i
        rw [matVec3_mobilityTensor_eq, hnv]
        ring
      · intro hv1
        rw [mobilityQuadForm_identity, hv1, hnv]
        ring
  · intro alpha halpha0 halpha3
    have hden : 0 < 1 - (1 / 3 : ℝ) * alpha := by linarith
    refine ⟨hden, ?_⟩
    rw [one_lt_div hden]
    linarith
  · have hq0 : mobilityQuadForm unitE0 2 unitE0 = 7 / 3 := by
      rw [mobilityQuadForm_identity]
      have h1 : normSq3 unitE0 = 1 := unitE0_isUnit
      have h2 : dot3 unitE0 unitE0 = 1 := by
        unfold dot3 unitE0
        rw [Fin.sum_univ_three]
        norm_num
      rw [h1, h2]
      norm_num
    have hq1 : mobilityQuadForm unitE0 2 unitE1 = 1 / 3 := by
      rw [mobilityQuadForm_identity, unitE1_isUnit, dot3_unitE0_unitE1]
      norm_num
    refine ⟨unitE0_isUnit, unitE1_isUnit, dot3_unitE0_unitE1, hq0, hq1, ?_, ?_, ?_⟩
    · rw [hq1]; norm_num
    · rw [hq0, hq1]; norm_num
    · rw [hq0, hq1]; norm_num

end ContactGuidanceMobility

/-! ## Section 3: 3D Implicit Upwind ADR M-Matrix Row Dominance & Box Invariance -/

section ImplicitUpwindADR3D

/-- Interior node diagonal entry `D = 1 + a_x + a_y + a_z + 6 * alpha + dt * (kappa + gamma)`. -/
def diag3D (a_x a_y a_z alpha dt kappa gamma : ℝ) : ℝ :=
  1 + a_x + a_y + a_z + 6 * alpha + dt * (kappa + gamma)

/-- Sum of the 6 interior off-diagonal stencil magnitudes `a_x + a_y + a_z + 6 * alpha`. -/
def offDiagSum3D (a_x a_y a_z alpha : ℝ) : ℝ :=
  a_x + a_y + a_z + 6 * alpha

/-- Finite 3D grid index `Fin Nx x Fin Ny x Fin Nz`. -/
abbrev Grid3D (Nx Ny Nz : ℕ) := Fin Nx × Fin Ny × Fin Nz

/-- 3D Z-matrix linear operator `(A u)_x = d_x u_x - sum_{y != x} a_{x,y} u_y`. -/
def matApply3D {Nx Ny Nz : ℕ} (d : Grid3D Nx Ny Nz → ℝ)
    (a : Grid3D Nx Ny Nz → Grid3D Nx Ny Nz → ℝ)
    (u : Grid3D Nx Ny Nz → ℝ) (x : Grid3D Nx Ny Nz) : ℝ :=
  d x * u x - ∑ y ∈ Finset.univ.erase x, a x y * u y

/-- **3D Z-matrix Discrete Maximum Principle (Lower Bound)**:
If `a x y >= 0` and `sum_{y != x} a x y < d x` on a nonempty `Grid3D Nx Ny Nz`,
then `(forall x, 0 <= matApply3D d a u x) -> forall x, 0 <= u x`. -/
theorem discrete_maximum_principle_lower_3d {Nx Ny Nz : ℕ}
    (hx : 0 < Nx) (hy : 0 < Ny) (hz : 0 < Nz)
    (d : Grid3D Nx Ny Nz → ℝ) (a : Grid3D Nx Ny Nz → Grid3D Nx Ny Nz → ℝ)
    (u : Grid3D Nx Ny Nz → ℝ)
    (ha : ∀ x y, 0 ≤ a x y)
    (hdom : ∀ x, ∑ y ∈ Finset.univ.erase x, a x y < d x)
    (hAu : ∀ x, 0 ≤ matApply3D d a u x) :
    ∀ x, 0 ≤ u x := by
  let x_init : Grid3D Nx Ny Nz := (⟨0, hx⟩, ⟨0, hy⟩, ⟨0, hz⟩)
  obtain ⟨x₀, _, hx₀_min⟩ :=
    Finset.exists_min_image Finset.univ u ⟨x_init, Finset.mem_univ x_init⟩
  have hx₀_nonneg : 0 ≤ u x₀ := by
    by_contra hneg
    push Not at hneg
    have hsum_le :
        (∑ y ∈ Finset.univ.erase x₀, a x₀ y) * u x₀ ≤
          ∑ y ∈ Finset.univ.erase x₀, a x₀ y * u y := by
      rw [Finset.sum_mul]
      refine Finset.sum_le_sum (fun y _ => ?_)
      exact mul_le_mul_of_nonneg_left (hx₀_min y (Finset.mem_univ y)) (ha x₀ y)
    have hmargin : 0 < d x₀ - ∑ y ∈ Finset.univ.erase x₀, a x₀ y := sub_pos.mpr (hdom x₀)
    have hprod_neg : (d x₀ - ∑ y ∈ Finset.univ.erase x₀, a x₀ y) * u x₀ < 0 :=
      mul_neg_of_pos_of_neg hmargin hneg
    have hAu_neg : matApply3D d a u x₀ < 0 := by
      unfold matApply3D
      linarith
    linarith [hAu x₀]
  intro x
  exact le_trans hx₀_nonneg (hx₀_min x (Finset.mem_univ x))

private lemma matApply3D_sub {Nx Ny Nz : ℕ}
    (d : Grid3D Nx Ny Nz → ℝ) (a : Grid3D Nx Ny Nz → Grid3D Nx Ny Nz → ℝ)
    (u v : Grid3D Nx Ny Nz → ℝ) (x : Grid3D Nx Ny Nz) :
    matApply3D d a (fun y => u y - v y) x = matApply3D d a u x - matApply3D d a v x := by
  unfold matApply3D
  have hsum :
      ∑ y ∈ Finset.univ.erase x, a x y * (u y - v y) =
        (∑ y ∈ Finset.univ.erase x, a x y * u y) -
          ∑ y ∈ Finset.univ.erase x, a x y * v y := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun y _ => ?_)
    ring
  rw [hsum]
  ring

/-- **3D Z-matrix Discrete Maximum Principle (Upper Bound)**:
Under strict diagonal dominance and `a x y >= 0`,
`(forall x, matApply3D d a u x <= matApply3D d a (fun _ => C_star) x)`
implies `forall x, u x <= C_star`. -/
theorem discrete_maximum_principle_upper_3d {Nx Ny Nz : ℕ}
    (hx : 0 < Nx) (hy : 0 < Ny) (hz : 0 < Nz)
    (d : Grid3D Nx Ny Nz → ℝ) (a : Grid3D Nx Ny Nz → Grid3D Nx Ny Nz → ℝ)
    (u : Grid3D Nx Ny Nz → ℝ) (C_star : ℝ)
    (ha : ∀ x y, 0 ≤ a x y)
    (hdom : ∀ x, ∑ y ∈ Finset.univ.erase x, a x y < d x)
    (hAu : ∀ x, matApply3D d a u x ≤ matApply3D d a (fun _ => C_star) x) :
    ∀ x, u x ≤ C_star := by
  have hdiff_nonneg : ∀ x, 0 ≤ matApply3D d a (fun y => C_star - u y) x := by
    intro x
    rw [matApply3D_sub]
    exact sub_nonneg.mpr (hAu x)
  have hv :=
    discrete_maximum_principle_lower_3d hx hy hz d a (fun y => C_star - u y) ha hdom hdiff_nonneg
  intro x
  linarith [hv x]

/-- Guarded 6-neighbor off-diagonal coupling weights on `Grid3D Nx Ny Nz`
with explicit `i.1 > 0` / `i.1 + 1 < Nx` (and `y, z`) boundary guards so `Nat` subtraction
never aliases a boundary node to itself. -/
def adrOffDiag3D {Nx Ny Nz : ℕ}
    (w_xm w_xp w_ym w_yp w_zm w_zp : Grid3D Nx Ny Nz → ℝ)
    (x y : Grid3D Nx Ny Nz) : ℝ :=
  (if _ : 0 < x.1.1 then
    if y = (⟨x.1.1 - 1, Nat.lt_of_le_of_lt (Nat.sub_le _ _) x.1.2⟩, x.2.1, x.2.2)
    then w_xm x else 0
   else 0) +
  (if h : x.1.1 + 1 < Nx then
    if y = (⟨x.1.1 + 1, h⟩, x.2.1, x.2.2) then w_xp x else 0
   else 0) +
  (if _ : 0 < x.2.1.1 then
    if y = (x.1, ⟨x.2.1.1 - 1, Nat.lt_of_le_of_lt (Nat.sub_le _ _) x.2.1.2⟩, x.2.2)
    then w_ym x else 0
   else 0) +
  (if h : x.2.1.1 + 1 < Ny then
    if y = (x.1, ⟨x.2.1.1 + 1, h⟩, x.2.2) then w_yp x else 0
   else 0) +
  (if _ : 0 < x.2.2.1 then
    if y = (x.1, x.2.1, ⟨x.2.2.1 - 1, Nat.lt_of_le_of_lt (Nat.sub_le _ _) x.2.2.2⟩)
    then w_zm x else 0
   else 0) +
  (if h : x.2.2.1 + 1 < Nz then
    if y = (x.1, x.2.1, ⟨x.2.2.1 + 1, h⟩) then w_zp x else 0
   else 0)

/-- Sum of exterior Dirichlet boundary face weights at node `x` across the 6 faces
(`dirXM, dirXP, dirYM, dirYP, dirZM, dirZP : Bool`). -/
def adrBndWeight3D {Nx Ny Nz : ℕ}
    (dirXM dirXP dirYM dirYP dirZM dirZP : Bool)
    (w_xm w_xp w_ym w_yp w_zm w_zp : Grid3D Nx Ny Nz → ℝ)
    (x : Grid3D Nx Ny Nz) : ℝ :=
  (if ¬ (0 < x.1.1) ∧ dirXM then w_xm x else 0) +
  (if ¬ (x.1.1 + 1 < Nx) ∧ dirXP then w_xp x else 0) +
  (if ¬ (0 < x.2.1.1) ∧ dirYM then w_ym x else 0) +
  (if ¬ (x.2.1.1 + 1 < Ny) ∧ dirYP then w_yp x else 0) +
  (if ¬ (0 < x.2.2.1) ∧ dirZM then w_zm x else 0) +
  (if ¬ (x.2.2.1 + 1 < Nz) ∧ dirZP then w_zp x else 0)

/-- Sum of directional Dirichlet boundary RHS contributions `w_bnd_dir * c_bnd_dir`
across the 6 faces, cleanly supporting corners and edges with distinct face values. -/
def adrBndRhs3D {Nx Ny Nz : ℕ}
    (dirXM dirXP dirYM dirYP dirZM dirZP : Bool)
    (w_xm w_xp w_ym w_yp w_zm w_zp : Grid3D Nx Ny Nz → ℝ)
    (c_xm c_xp c_ym c_yp c_zm c_zp : Grid3D Nx Ny Nz → ℝ)
    (x : Grid3D Nx Ny Nz) : ℝ :=
  (if ¬ (0 < x.1.1) ∧ dirXM then w_xm x * c_xm x else 0) +
  (if ¬ (x.1.1 + 1 < Nx) ∧ dirXP then w_xp x * c_xp x else 0) +
  (if ¬ (0 < x.2.1.1) ∧ dirYM then w_ym x * c_ym x else 0) +
  (if ¬ (x.2.1.1 + 1 < Ny) ∧ dirYP then w_yp x * c_yp x else 0) +
  (if ¬ (0 < x.2.2.1) ∧ dirZM then w_zm x * c_zm x else 0) +
  (if ¬ (x.2.2.1 + 1 < Nz) ∧ dirZP then w_zp x * c_zp x else 0)

/-- Exact 3D implicit upwind ADR diagonal entry at node `x`:
`1 + dt * (kappa x + gamma x) + bndWeight(x) + sum_{y != x} offDiag(x, y)`. -/
def adrDiag3D {Nx Ny Nz : ℕ}
    (dirXM dirXP dirYM dirYP dirZM dirZP : Bool)
    (w_xm w_xp w_ym w_yp w_zm w_zp : Grid3D Nx Ny Nz → ℝ)
    (dt : ℝ) (kappa gamma : Grid3D Nx Ny Nz → ℝ)
    (x : Grid3D Nx Ny Nz) : ℝ :=
  1 + dt * (kappa x + gamma x) +
    adrBndWeight3D dirXM dirXP dirYM dirYP dirZM dirZP w_xm w_xp w_ym w_yp w_zm w_zp x +
    ((if 0 < x.1.1 then w_xm x else 0) +
     (if x.1.1 + 1 < Nx then w_xp x else 0) +
     (if 0 < x.2.1.1 then w_ym x else 0) +
     (if x.2.1.1 + 1 < Ny then w_yp x else 0) +
     (if 0 < x.2.2.1 then w_zm x else 0) +
     (if x.2.2.1 + 1 < Nz then w_zp x else 0))

private lemma sum_erase_ite_eq {α : Type*} [DecidableEq α] [Fintype α]
    (x nbr : α) (hne : nbr ≠ x) (w : ℝ) :
    (∑ y ∈ Finset.univ.erase x, if y = nbr then w else 0) = w := by
  have hmem : nbr ∈ Finset.univ.erase x := Finset.mem_erase.mpr ⟨hne, Finset.mem_univ nbr⟩
  rw [Finset.sum_eq_single_of_mem nbr hmem]
  · simp
  · intro y _ hy
    simp [hy]

private lemma adrOffDiag3D_row_sum {Nx Ny Nz : ℕ}
    (w_xm w_xp w_ym w_yp w_zm w_zp : Grid3D Nx Ny Nz → ℝ)
    (x : Grid3D Nx Ny Nz) :
    ∑ y ∈ Finset.univ.erase x, adrOffDiag3D w_xm w_xp w_ym w_yp w_zm w_zp x y =
      (if 0 < x.1.1 then w_xm x else 0) +
      (if x.1.1 + 1 < Nx then w_xp x else 0) +
      (if 0 < x.2.1.1 then w_ym x else 0) +
      (if x.2.1.1 + 1 < Ny then w_yp x else 0) +
      (if 0 < x.2.2.1 then w_zm x else 0) +
      (if x.2.2.1 + 1 < Nz then w_zp x else 0) := by
  unfold adrOffDiag3D
  simp only [Finset.sum_add_distrib]
  have s1 :
      (∑ y ∈ Finset.univ.erase x,
        if _ : 0 < x.1.1 then
          if y = (⟨x.1.1 - 1, Nat.lt_of_le_of_lt (Nat.sub_le _ _) x.1.2⟩, x.2.1, x.2.2)
          then w_xm x else 0
        else 0) = if 0 < x.1.1 then w_xm x else 0 := by
    by_cases h : 0 < x.1.1
    · simp only [h, ↓reduceDIte, ↓reduceIte]
      refine sum_erase_ite_eq x _ ?_ (w_xm x)
      intro heq
      have hfst : x.1.1 - 1 = x.1.1 := congrArg (fun p => p.1.1) heq
      omega
    · simp [h]
  have s2 :
      (∑ y ∈ Finset.univ.erase x,
        if h : x.1.1 + 1 < Nx then
          if y = (⟨x.1.1 + 1, h⟩, x.2.1, x.2.2) then w_xp x else 0
        else 0) = if x.1.1 + 1 < Nx then w_xp x else 0 := by
    by_cases h : x.1.1 + 1 < Nx
    · simp only [h, ↓reduceDIte, ↓reduceIte]
      refine sum_erase_ite_eq x _ ?_ (w_xp x)
      intro heq
      have hfst : x.1.1 + 1 = x.1.1 := congrArg (fun p => p.1.1) heq
      omega
    · simp [h]
  have s3 :
      (∑ y ∈ Finset.univ.erase x,
        if _ : 0 < x.2.1.1 then
          if y = (x.1, ⟨x.2.1.1 - 1, Nat.lt_of_le_of_lt (Nat.sub_le _ _) x.2.1.2⟩, x.2.2)
          then w_ym x else 0
        else 0) = if 0 < x.2.1.1 then w_ym x else 0 := by
    by_cases h : 0 < x.2.1.1
    · simp only [h, ↓reduceDIte, ↓reduceIte]
      refine sum_erase_ite_eq x _ ?_ (w_ym x)
      intro heq
      have hsnd : x.2.1.1 - 1 = x.2.1.1 := congrArg (fun p => p.2.1.1) heq
      omega
    · simp [h]
  have s4 :
      (∑ y ∈ Finset.univ.erase x,
        if h : x.2.1.1 + 1 < Ny then
          if y = (x.1, ⟨x.2.1.1 + 1, h⟩, x.2.2) then w_yp x else 0
        else 0) = if x.2.1.1 + 1 < Ny then w_yp x else 0 := by
    by_cases h : x.2.1.1 + 1 < Ny
    · simp only [h, ↓reduceDIte, ↓reduceIte]
      refine sum_erase_ite_eq x _ ?_ (w_yp x)
      intro heq
      have hsnd : x.2.1.1 + 1 = x.2.1.1 := congrArg (fun p => p.2.1.1) heq
      omega
    · simp [h]
  have s5 :
      (∑ y ∈ Finset.univ.erase x,
        if _ : 0 < x.2.2.1 then
          if y = (x.1, x.2.1, ⟨x.2.2.1 - 1, Nat.lt_of_le_of_lt (Nat.sub_le _ _) x.2.2.2⟩)
          then w_zm x else 0
        else 0) = if 0 < x.2.2.1 then w_zm x else 0 := by
    by_cases h : 0 < x.2.2.1
    · simp only [h, ↓reduceDIte, ↓reduceIte]
      refine sum_erase_ite_eq x _ ?_ (w_zm x)
      intro heq
      have hthd : x.2.2.1 - 1 = x.2.2.1 := congrArg (fun p => p.2.2.1) heq
      omega
    · simp [h]
  have s6 :
      (∑ y ∈ Finset.univ.erase x,
        if h : x.2.2.1 + 1 < Nz then
          if y = (x.1, x.2.1, ⟨x.2.2.1 + 1, h⟩) then w_zp x else 0
        else 0) = if x.2.2.1 + 1 < Nz then w_zp x else 0 := by
    by_cases h : x.2.2.1 + 1 < Nz
    · simp only [h, ↓reduceDIte, ↓reduceIte]
      refine sum_erase_ite_eq x _ ?_ (w_zp x)
      intro heq
      have hthd : x.2.2.1 + 1 = x.2.2.1 := congrArg (fun p => p.2.2.1) heq
      omega
    · simp [h]
  rw [s1, s2, s3, s4, s5, s6]

private lemma adrOffDiag3D_nonneg {Nx Ny Nz : ℕ}
    (w_xm w_xp w_ym w_yp w_zm w_zp : Grid3D Nx Ny Nz → ℝ)
    (hw_xm : ∀ x, 0 ≤ w_xm x) (hw_xp : ∀ x, 0 ≤ w_xp x)
    (hw_ym : ∀ x, 0 ≤ w_ym x) (hw_yp : ∀ x, 0 ≤ w_yp x)
    (hw_zm : ∀ x, 0 ≤ w_zm x) (hw_zp : ∀ x, 0 ≤ w_zp x)
    (x y : Grid3D Nx Ny Nz) :
    0 ≤ adrOffDiag3D w_xm w_xp w_ym w_yp w_zm w_zp x y := by
  unfold adrOffDiag3D
  have h1 : 0 ≤ if _ : 0 < x.1.1 then
      if y = (⟨x.1.1 - 1, Nat.lt_of_le_of_lt (Nat.sub_le _ _) x.1.2⟩, x.2.1, x.2.2)
      then w_xm x else 0 else 0 := by
    split_ifs <;> [exact hw_xm x; exact le_rfl; exact le_rfl]
  have h2 : 0 ≤ if h : x.1.1 + 1 < Nx then
      if y = (⟨x.1.1 + 1, h⟩, x.2.1, x.2.2) then w_xp x else 0 else 0 := by
    split_ifs <;> [exact hw_xp x; exact le_rfl; exact le_rfl]
  have h3 : 0 ≤ if _ : 0 < x.2.1.1 then
      if y = (x.1, ⟨x.2.1.1 - 1, Nat.lt_of_le_of_lt (Nat.sub_le _ _) x.2.1.2⟩, x.2.2)
      then w_ym x else 0 else 0 := by
    split_ifs <;> [exact hw_ym x; exact le_rfl; exact le_rfl]
  have h4 : 0 ≤ if h : x.2.1.1 + 1 < Ny then
      if y = (x.1, ⟨x.2.1.1 + 1, h⟩, x.2.2) then w_yp x else 0 else 0 := by
    split_ifs <;> [exact hw_yp x; exact le_rfl; exact le_rfl]
  have h5 : 0 ≤ if _ : 0 < x.2.2.1 then
      if y = (x.1, x.2.1, ⟨x.2.2.1 - 1, Nat.lt_of_le_of_lt (Nat.sub_le _ _) x.2.2.2⟩)
      then w_zm x else 0 else 0 := by
    split_ifs <;> [exact hw_zm x; exact le_rfl; exact le_rfl]
  have h6 : 0 ≤ if h : x.2.2.1 + 1 < Nz then
      if y = (x.1, x.2.1, ⟨x.2.2.1 + 1, h⟩) then w_zp x else 0 else 0 := by
    split_ifs <;> [exact hw_zp x; exact le_rfl; exact le_rfl]
  linarith

private lemma adrBndWeight3D_nonneg {Nx Ny Nz : ℕ}
    (dirXM dirXP dirYM dirYP dirZM dirZP : Bool)
    (w_xm w_xp w_ym w_yp w_zm w_zp : Grid3D Nx Ny Nz → ℝ)
    (hw_xm : ∀ x, 0 ≤ w_xm x) (hw_xp : ∀ x, 0 ≤ w_xp x)
    (hw_ym : ∀ x, 0 ≤ w_ym x) (hw_yp : ∀ x, 0 ≤ w_yp x)
    (hw_zm : ∀ x, 0 ≤ w_zm x) (hw_zp : ∀ x, 0 ≤ w_zp x)
    (x : Grid3D Nx Ny Nz) :
    0 ≤ adrBndWeight3D dirXM dirXP dirYM dirYP dirZM dirZP w_xm w_xp w_ym w_yp w_zm w_zp x := by
  unfold adrBndWeight3D
  have h1 : 0 ≤ if ¬ (0 < x.1.1) ∧ dirXM then w_xm x else 0 := by
    split_ifs <;> [exact hw_xm x; exact le_rfl]
  have h2 : 0 ≤ if ¬ (x.1.1 + 1 < Nx) ∧ dirXP then w_xp x else 0 := by
    split_ifs <;> [exact hw_xp x; exact le_rfl]
  have h3 : 0 ≤ if ¬ (0 < x.2.1.1) ∧ dirYM then w_ym x else 0 := by
    split_ifs <;> [exact hw_ym x; exact le_rfl]
  have h4 : 0 ≤ if ¬ (x.2.1.1 + 1 < Ny) ∧ dirYP then w_yp x else 0 := by
    split_ifs <;> [exact hw_yp x; exact le_rfl]
  have h5 : 0 ≤ if ¬ (0 < x.2.2.1) ∧ dirZM then w_zm x else 0 := by
    split_ifs <;> [exact hw_zm x; exact le_rfl]
  have h6 : 0 ≤ if ¬ (x.2.2.1 + 1 < Nz) ∧ dirZP then w_zp x else 0 := by
    split_ifs <;> [exact hw_zp x; exact le_rfl]
  linarith

private lemma adrBndRhs3D_bounds {Nx Ny Nz : ℕ}
    (dirXM dirXP dirYM dirYP dirZM dirZP : Bool)
    (w_xm w_xp w_ym w_yp w_zm w_zp : Grid3D Nx Ny Nz → ℝ)
    (c_xm c_xp c_ym c_yp c_zm c_zp : Grid3D Nx Ny Nz → ℝ)
    (C_star : ℝ)
    (hw_xm : ∀ x, 0 ≤ w_xm x) (hw_xp : ∀ x, 0 ≤ w_xp x)
    (hw_ym : ∀ x, 0 ≤ w_ym x) (hw_yp : ∀ x, 0 ≤ w_yp x)
    (hw_zm : ∀ x, 0 ≤ w_zm x) (hw_zp : ∀ x, 0 ≤ w_zp x)
    (hc_xm : ∀ x, 0 ≤ c_xm x ∧ c_xm x ≤ C_star)
    (hc_xp : ∀ x, 0 ≤ c_xp x ∧ c_xp x ≤ C_star)
    (hc_ym : ∀ x, 0 ≤ c_ym x ∧ c_ym x ≤ C_star)
    (hc_yp : ∀ x, 0 ≤ c_yp x ∧ c_yp x ≤ C_star)
    (hc_zm : ∀ x, 0 ≤ c_zm x ∧ c_zm x ≤ C_star)
    (hc_zp : ∀ x, 0 ≤ c_zp x ∧ c_zp x ≤ C_star)
    (x : Grid3D Nx Ny Nz) :
    0 ≤ adrBndRhs3D dirXM dirXP dirYM dirYP dirZM dirZP
        w_xm w_xp w_ym w_yp w_zm w_zp c_xm c_xp c_ym c_yp c_zm c_zp x ∧
      adrBndRhs3D dirXM dirXP dirYM dirYP dirZM dirZP
        w_xm w_xp w_ym w_yp w_zm w_zp c_xm c_xp c_ym c_yp c_zm c_zp x ≤
        adrBndWeight3D dirXM dirXP dirYM dirYP dirZM dirZP
          w_xm w_xp w_ym w_yp w_zm w_zp x * C_star := by
  unfold adrBndRhs3D adrBndWeight3D
  have h1 : 0 ≤ (if ¬ (0 < x.1.1) ∧ dirXM then w_xm x * c_xm x else 0) ∧
      (if ¬ (0 < x.1.1) ∧ dirXM then w_xm x * c_xm x else 0) ≤
        (if ¬ (0 < x.1.1) ∧ dirXM then w_xm x else 0) * C_star := by
    split_ifs
    · exact ⟨mul_nonneg (hw_xm x) (hc_xm x).1, mul_le_mul_of_nonneg_left (hc_xm x).2 (hw_xm x)⟩
    · simp
  have h2 : 0 ≤ (if ¬ (x.1.1 + 1 < Nx) ∧ dirXP then w_xp x * c_xp x else 0) ∧
      (if ¬ (x.1.1 + 1 < Nx) ∧ dirXP then w_xp x * c_xp x else 0) ≤
        (if ¬ (x.1.1 + 1 < Nx) ∧ dirXP then w_xp x else 0) * C_star := by
    split_ifs
    · exact ⟨mul_nonneg (hw_xp x) (hc_xp x).1, mul_le_mul_of_nonneg_left (hc_xp x).2 (hw_xp x)⟩
    · simp
  have h3 : 0 ≤ (if ¬ (0 < x.2.1.1) ∧ dirYM then w_ym x * c_ym x else 0) ∧
      (if ¬ (0 < x.2.1.1) ∧ dirYM then w_ym x * c_ym x else 0) ≤
        (if ¬ (0 < x.2.1.1) ∧ dirYM then w_ym x else 0) * C_star := by
    split_ifs
    · exact ⟨mul_nonneg (hw_ym x) (hc_ym x).1, mul_le_mul_of_nonneg_left (hc_ym x).2 (hw_ym x)⟩
    · simp
  have h4 : 0 ≤ (if ¬ (x.2.1.1 + 1 < Ny) ∧ dirYP then w_yp x * c_yp x else 0) ∧
      (if ¬ (x.2.1.1 + 1 < Ny) ∧ dirYP then w_yp x * c_yp x else 0) ≤
        (if ¬ (x.2.1.1 + 1 < Ny) ∧ dirYP then w_yp x else 0) * C_star := by
    split_ifs
    · exact ⟨mul_nonneg (hw_yp x) (hc_yp x).1, mul_le_mul_of_nonneg_left (hc_yp x).2 (hw_yp x)⟩
    · simp
  have h5 : 0 ≤ (if ¬ (0 < x.2.2.1) ∧ dirZM then w_zm x * c_zm x else 0) ∧
      (if ¬ (0 < x.2.2.1) ∧ dirZM then w_zm x * c_zm x else 0) ≤
        (if ¬ (0 < x.2.2.1) ∧ dirZM then w_zm x else 0) * C_star := by
    split_ifs
    · exact ⟨mul_nonneg (hw_zm x) (hc_zm x).1, mul_le_mul_of_nonneg_left (hc_zm x).2 (hw_zm x)⟩
    · simp
  have h6 : 0 ≤ (if ¬ (x.2.2.1 + 1 < Nz) ∧ dirZP then w_zp x * c_zp x else 0) ∧
      (if ¬ (x.2.2.1 + 1 < Nz) ∧ dirZP then w_zp x * c_zp x else 0) ≤
        (if ¬ (x.2.2.1 + 1 < Nz) ∧ dirZP then w_zp x else 0) * C_star := by
    split_ifs
    · exact ⟨mul_nonneg (hw_zp x) (hc_zp x).1, mul_le_mul_of_nonneg_left (hc_zp x).2 (hw_zp x)⟩
    · simp
  constructor <;> linarith

/-- **Theorem 3 (`implicit_upwind_adr_3d_m_matrix_row_dominance_and_box`)**:
1. Interior 3D node M-matrix row dominance for all `a_x, a_y, a_z, alpha, kappa, gamma >= 0`,
   `dt > 0`: `diag3D - offDiagSum3D = 1 + dt * (kappa + gamma) >= 1` and `1 <= diag3D`.
2. Explicit `CFL_adv = 81000` witness (`a_x = 81000, a_y = 0, a_z = 0`):
   strict dominance margin `>= 1`.
3. General 3D Z-matrix Discrete Maximum Principle (lower & upper) on any nonempty
   `Grid3D Nx Ny Nz`.
4. Full 3D 6-neighbor implicit upwind ADR exact-solution `[0, C_star]` box invariance on
   `Grid3D Nx Ny Nz` (`2 <= Nx, 2 <= Ny, 2 <= Nz`), supporting general nonnegative directional
   couplings and distinct Dirichlet/Neumann face boundary values in `[0, C_star]`, including
   direct instantiation from constant advection-diffusion weights `(a_x + alpha, alpha, ...)`. -/
theorem implicit_upwind_adr_3d_m_matrix_row_dominance_and_box :
    (∀ a_x a_y a_z alpha dt kappa gamma : ℝ,
      0 ≤ a_x → 0 ≤ a_y → 0 ≤ a_z → 0 ≤ alpha → 0 < dt → 0 ≤ kappa → 0 ≤ gamma →
      1 ≤ diag3D a_x a_y a_z alpha dt kappa gamma ∧
      diag3D a_x a_y a_z alpha dt kappa gamma - offDiagSum3D a_x a_y a_z alpha =
        1 + dt * (kappa + gamma) ∧
      1 ≤ 1 + dt * (kappa + gamma)) ∧
    (∀ alpha dt kappa gamma : ℝ,
      0 ≤ alpha → 0 < dt → 0 ≤ kappa → 0 ≤ gamma →
      1 ≤ diag3D 81000 0 0 alpha dt kappa gamma - offDiagSum3D 81000 0 0 alpha ∧
      offDiagSum3D 81000 0 0 alpha < diag3D 81000 0 0 alpha dt kappa gamma) ∧
    (∀ (Nx Ny Nz : ℕ), 0 < Nx → 0 < Ny → 0 < Nz →
      ∀ (d : Grid3D Nx Ny Nz → ℝ) (a : Grid3D Nx Ny Nz → Grid3D Nx Ny Nz → ℝ)
        (u : Grid3D Nx Ny Nz → ℝ) (C_star : ℝ),
      (∀ x y, 0 ≤ a x y) →
      (∀ x, ∑ y ∈ Finset.univ.erase x, a x y < d x) →
      ((∀ x, 0 ≤ matApply3D d a u x) → ∀ x, 0 ≤ u x) ∧
      ((∀ x, matApply3D d a u x ≤ matApply3D d a (fun _ => C_star) x) → ∀ x, u x ≤ C_star)) ∧
    (∀ (Nx Ny Nz : ℕ), 2 ≤ Nx → 2 ≤ Ny → 2 ≤ Nz →
      ∀ (dirXM dirXP dirYM dirYP dirZM dirZP : Bool)
        (w_xm w_xp w_ym w_yp w_zm w_zp : Grid3D Nx Ny Nz → ℝ)
        (c_xm c_xp c_ym c_yp c_zm c_zp : Grid3D Nx Ny Nz → ℝ)
        (dt C_star : ℝ)
        (kappa gamma c_prev c_ext c : Grid3D Nx Ny Nz → ℝ),
      0 < dt → 0 ≤ C_star →
      (∀ x, 0 ≤ w_xm x) → (∀ x, 0 ≤ w_xp x) →
      (∀ x, 0 ≤ w_ym x) → (∀ x, 0 ≤ w_yp x) →
      (∀ x, 0 ≤ w_zm x) → (∀ x, 0 ≤ w_zp x) →
      (∀ x, 0 ≤ kappa x) → (∀ x, 0 ≤ gamma x) →
      (∀ x, 0 ≤ c_prev x ∧ c_prev x ≤ C_star) →
      (∀ x, 0 ≤ c_ext x ∧ c_ext x ≤ C_star) →
      (∀ x, 0 ≤ c_xm x ∧ c_xm x ≤ C_star) → (∀ x, 0 ≤ c_xp x ∧ c_xp x ≤ C_star) →
      (∀ x, 0 ≤ c_ym x ∧ c_ym x ≤ C_star) → (∀ x, 0 ≤ c_yp x ∧ c_yp x ≤ C_star) →
      (∀ x, 0 ≤ c_zm x ∧ c_zm x ≤ C_star) → (∀ x, 0 ≤ c_zp x ∧ c_zp x ≤ C_star) →
      (∀ x,
        matApply3D
          (adrDiag3D dirXM dirXP dirYM dirYP dirZM dirZP
            w_xm w_xp w_ym w_yp w_zm w_zp dt kappa gamma)
          (adrOffDiag3D w_xm w_xp w_ym w_yp w_zm w_zp) c x =
        c_prev x + dt * gamma x * c_ext x +
          adrBndRhs3D dirXM dirXP dirYM dirYP dirZM dirZP
            w_xm w_xp w_ym w_yp w_zm w_zp c_xm c_xp c_ym c_yp c_zm c_zp x) →
      (∀ x y, 0 ≤ adrOffDiag3D w_xm w_xp w_ym w_yp w_zm w_zp x y) ∧
      (∀ x,
        1 + dt * (kappa x + gamma x) ≤
          adrDiag3D dirXM dirXP dirYM dirYP dirZM dirZP
              w_xm w_xp w_ym w_yp w_zm w_zp dt kappa gamma x -
            ∑ y ∈ Finset.univ.erase x, adrOffDiag3D w_xm w_xp w_ym w_yp w_zm w_zp x y ∧
        1 ≤
          adrDiag3D dirXM dirXP dirYM dirYP dirZM dirZP
              w_xm w_xp w_ym w_yp w_zm w_zp dt kappa gamma x -
            ∑ y ∈ Finset.univ.erase x, adrOffDiag3D w_xm w_xp w_ym w_yp w_zm w_zp x y) ∧
      (∀ x, 0 ≤ c x ∧ c x ≤ C_star)) := by
  have hnode : ∀ a_x a_y a_z alpha dt kappa gamma : ℝ,
      0 ≤ a_x → 0 ≤ a_y → 0 ≤ a_z → 0 ≤ alpha → 0 < dt → 0 ≤ kappa → 0 ≤ gamma →
      1 ≤ diag3D a_x a_y a_z alpha dt kappa gamma ∧
      diag3D a_x a_y a_z alpha dt kappa gamma - offDiagSum3D a_x a_y a_z alpha =
        1 + dt * (kappa + gamma) ∧
      1 ≤ 1 + dt * (kappa + gamma) := by
    intro a_x a_y a_z alpha dt kappa gamma hax hay haz halpha hdt hkappa hgamma
    have hdtkg : 0 ≤ dt * (kappa + gamma) := mul_nonneg hdt.le (add_nonneg hkappa hgamma)
    unfold diag3D offDiagSum3D
    refine ⟨by linarith, by ring, by linarith⟩
  refine ⟨hnode, ?_, ?_, ?_⟩
  · intro alpha dt kappa gamma halpha hdt hkappa hgamma
    have h := hnode 81000 0 0 alpha dt kappa gamma
      (by norm_num) le_rfl le_rfl halpha hdt hkappa hgamma
    refine ⟨by linarith [h.2.1, h.2.2], by linarith [h.2.1, h.2.2]⟩
  · intro Nx Ny Nz hx hy hz d a u C_star ha hdom
    exact ⟨discrete_maximum_principle_lower_3d hx hy hz d a u ha hdom,
      discrete_maximum_principle_upper_3d hx hy hz d a u C_star ha hdom⟩
  · intro Nx Ny Nz hNx hNy hNz dirXM dirXP dirYM dirYP dirZM dirZP
      w_xm w_xp w_ym w_yp w_zm w_zp c_xm c_xp c_ym c_yp c_zm c_zp
      dt C_star kappa gamma c_prev c_ext c
      hdt hC hw_xm hw_xp hw_ym hw_yp hw_zm hw_zp hkappa hgamma
      hc_prev hc_ext hc_xm hc_xp hc_ym hc_yp hc_zm hc_zp hsolve
    have hx_pos : 0 < Nx := by omega
    have hy_pos : 0 < Ny := by omega
    have hz_pos : 0 < Nz := by omega
    let d := adrDiag3D dirXM dirXP dirYM dirYP dirZM dirZP
      w_xm w_xp w_ym w_yp w_zm w_zp dt kappa gamma
    let a := adrOffDiag3D w_xm w_xp w_ym w_yp w_zm w_zp
    have ha : ∀ x y, 0 ≤ a x y :=
      adrOffDiag3D_nonneg w_xm w_xp w_ym w_yp w_zm w_zp hw_xm hw_xp hw_ym hw_yp hw_zm hw_zp
    have hmargin : ∀ x,
        1 + dt * (kappa x + gamma x) ≤ d x - ∑ y ∈ Finset.univ.erase x, a x y ∧
        1 ≤ d x - ∑ y ∈ Finset.univ.erase x, a x y := by
      intro x
      have hrow := adrOffDiag3D_row_sum w_xm w_xp w_ym w_yp w_zm w_zp x
      have hbnd := adrBndWeight3D_nonneg dirXM dirXP dirYM dirYP dirZM dirZP
        w_xm w_xp w_ym w_yp w_zm w_zp hw_xm hw_xp hw_ym hw_yp hw_zm hw_zp x
      have hdtkg : 0 ≤ dt * (kappa x + gamma x) :=
        mul_nonneg hdt.le (add_nonneg (hkappa x) (hgamma x))
      have hdiff : d x - ∑ y ∈ Finset.univ.erase x, a x y =
          1 + dt * (kappa x + gamma x) +
            adrBndWeight3D dirXM dirXP dirYM dirYP dirZM dirZP w_xm w_xp w_ym w_yp w_zm w_zp x := by
        dsimp only [d, a]
        rw [hrow]
        unfold adrDiag3D
        ring
      rw [hdiff]
      exact ⟨by linarith, by linarith⟩
    have hdom : ∀ x, ∑ y ∈ Finset.univ.erase x, a x y < d x := by
      intro x
      linarith [(hmargin x).2]
    have hAu_nonneg : ∀ x, 0 ≤ matApply3D d a c x := by
      intro x
      dsimp only [d, a]
      rw [hsolve x]
      have hgam : 0 ≤ dt * gamma x * c_ext x :=
        mul_nonneg (mul_nonneg hdt.le (hgamma x)) (hc_ext x).1
      have hbnd := (adrBndRhs3D_bounds dirXM dirXP dirYM dirYP dirZM dirZP
        w_xm w_xp w_ym w_yp w_zm w_zp c_xm c_xp c_ym c_yp c_zm c_zp C_star
        hw_xm hw_xp hw_ym hw_yp hw_zm hw_zp hc_xm hc_xp hc_ym hc_yp hc_zm hc_zp x).1
      linarith [(hc_prev x).1]
    have hAu_upper : ∀ x, matApply3D d a c x ≤ matApply3D d a (fun _ => C_star) x := by
      intro x
      have hconst : matApply3D d a (fun _ => C_star) x =
          C_star + dt * kappa x * C_star + dt * gamma x * C_star +
            adrBndWeight3D dirXM dirXP dirYM dirYP dirZM dirZP
              w_xm w_xp w_ym w_yp w_zm w_zp x * C_star := by
        unfold matApply3D
        have hmul : ∑ y ∈ Finset.univ.erase x, a x y * C_star =
            (∑ y ∈ Finset.univ.erase x, a x y) * C_star := by
          rw [Finset.sum_mul]
        rw [hmul]
        dsimp only [d, a]
        rw [adrOffDiag3D_row_sum]
        unfold adrDiag3D
        ring
      dsimp only [d, a] at hconst ⊢
      rw [hsolve x, hconst]
      have hgam_le : dt * gamma x * c_ext x ≤ dt * gamma x * C_star :=
        mul_le_mul_of_nonneg_left (hc_ext x).2 (mul_nonneg hdt.le (hgamma x))
      have hkap_nonneg : 0 ≤ dt * kappa x * C_star :=
        mul_nonneg (mul_nonneg hdt.le (hkappa x)) hC
      have hbnd_le := (adrBndRhs3D_bounds dirXM dirXP dirYM dirYP dirZM dirZP
        w_xm w_xp w_ym w_yp w_zm w_zp c_xm c_xp c_ym c_yp c_zm c_zp C_star
        hw_xm hw_xp hw_ym hw_yp hw_zm hw_zp hc_xm hc_xp hc_ym hc_yp hc_zm hc_zp x).2
      linarith [(hc_prev x).2]
    have hlower :=
      discrete_maximum_principle_lower_3d hx_pos hy_pos hz_pos d a c ha hdom hAu_nonneg
    have hupper :=
      discrete_maximum_principle_upper_3d hx_pos hy_pos hz_pos d a c C_star ha hdom hAu_upper
    exact ⟨ha, hmargin, fun x => ⟨hlower x, hupper x⟩⟩

end ImplicitUpwindADR3D

/-! ## Section 4: Hepatic Lobule Monotone Zonation Under Implicit Upwind -/

section HepaticLobuleZonation

/-- Steady 1D implicit-upwind perfused sinusoid chain:
`c_0 = c_inflow`, `(a + k) * c_{i+1} = a * c_i` (`a * (c_i - c_{i+1}) = k * c_{i+1}`). -/
noncomputable def steadyLobuleChain (c_inflow a k : ℝ) (i : ℕ) : ℝ :=
  c_inflow * (a / (a + k)) ^ i

/-- One transient implicit-upwind sinusoid step `(c_prev + a * c_up) / (1 + a + k)`. -/
noncomputable def transientLobuleStep (a k c_prev c_up : ℝ) : ℝ :=
  (c_prev + a * c_up) / (1 + a + k)

/-- Transient 1D implicit-upwind perfused sinusoid chain starting from `c_0 = c_inflow`:
`(1 + a + k) * c_{i+1} = c_prev (i + 1) + a * c_i`. -/
noncomputable def transientLobuleChain (a k c_inflow : ℝ) (c_prev : ℕ → ℝ) : ℕ → ℝ
  | 0 => c_inflow
  | i + 1 => transientLobuleStep a k (c_prev (i + 1)) (transientLobuleChain a k c_inflow c_prev i)

/-- Spatial zone average `(sum_{j=0}^{M-1} c(start + j)) / M`. -/
noncomputable def zoneMean (c : ℕ → ℝ) (start M : ℕ) : ℝ :=
  (∑ j : Fin M, c (start + j.1)) / (M : ℝ)

private lemma strict_antitone_of_succ_lt (c : ℕ → ℝ) (hstep : ∀ i : ℕ, c (i + 1) < c i) :
    ∀ i j : ℕ, i < j → c j < c i := by
  intro i j hij
  induction j with
  | zero => omega
  | succ k ih =>
      by_cases h : i < k
      · exact lt_trans (hstep k) (ih h)
      · have heq : i = k := by omega
        subst heq
        exact hstep i

private lemma zoneMean_strict_gt (c : ℕ → ℝ)
    (hstep : ∀ i : ℕ, 0 < c (i + 1) ∧ c (i + 1) < c i)
    (M : ℕ) (hM : 0 < M) :
    zoneMean c (2 * M) M < zoneMean c M M ∧
    zoneMean c M M < zoneMean c 0 M ∧
    0 < zoneMean c (2 * M) M := by
  have hanti := strict_antitone_of_succ_lt c (fun i => (hstep i).2)
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr hM
  have hne : (Finset.univ : Finset (Fin M)).Nonempty := ⟨⟨0, hM⟩, Finset.mem_univ _⟩
  have hsum21 :
      ∑ j : Fin M, c (2 * M + j.1) < ∑ j : Fin M, c (M + j.1) := by
    refine Finset.sum_lt_sum_of_nonempty hne (fun j _ => ?_)
    exact hanti (M + j.1) (2 * M + j.1) (by omega)
  have hsum10 :
      ∑ j : Fin M, c (M + j.1) < ∑ j : Fin M, c (0 + j.1) := by
    refine Finset.sum_lt_sum_of_nonempty hne (fun j _ => ?_)
    exact hanti (0 + j.1) (M + j.1) (by omega)
  have hpos2 : 0 < ∑ j : Fin M, c (2 * M + j.1) := by
    refine Finset.sum_pos (fun j _ => ?_) hne
    by_cases hj : 2 * M + j.1 = 0
    · omega
    · obtain ⟨m, hm⟩ := Nat.exists_eq_succ_of_ne_zero hj
      rw [hm]
      exact (hstep m).1
  unfold zoneMean
  refine ⟨div_lt_div_of_pos_right hsum21 hM_pos,
    div_lt_div_of_pos_right hsum10 hM_pos,
    div_pos hpos2 hM_pos⟩

/-- **Theorem 4 (`hepatic_lobule_monotone_zonation_under_implicit_upwind`)**:
1. Steady 1D implicit-upwind sinusoid chain (`(a + k) * c_{i+1} = a * c_i`, `c_0 = c_inflow`):
   strict geometric decay `0 < c_{i+1} < c_i <= c_inflow` for all `a > 0, k > 0, c_inflow > 0`.
2. Transient 1D implicit-upwind sinusoid chain (`(1 + a + k) * c_{i+1} = c_prev(i+1) + a * c_i`):
   strict decay `0 < c_{i+1} < c_i <= c_inflow` for any non-increasing `0 <= c_prev <= c_inflow`
   (including `c_prev = 0`, where `c_i = c_inflow * (a / (1 + a + k))^i`).
3. Strict `Zone 1 > Zone 2 > Zone 3 > 0` spatial zonation for any strictly decreasing positive
   profile across any zone size `M > 0`.
4. Explicit `a = 81000` witness confirming strict geometric decay and `Zone 1 > Zone 2 > Zone 3`
   with zero breakdown at `CFL_adv = 81000`. -/
theorem hepatic_lobule_monotone_zonation_under_implicit_upwind :
    (∀ c_inflow a k : ℝ, 0 < c_inflow → 0 < a → 0 < k →
      steadyLobuleChain c_inflow a k 0 = c_inflow ∧
      (∀ i : ℕ, (a + k) * steadyLobuleChain c_inflow a k (i + 1) =
        a * steadyLobuleChain c_inflow a k i) ∧
      (∀ i : ℕ, 0 < steadyLobuleChain c_inflow a k (i + 1) ∧
        steadyLobuleChain c_inflow a k (i + 1) < steadyLobuleChain c_inflow a k i ∧
        steadyLobuleChain c_inflow a k i ≤ c_inflow) ∧
      (∀ i j : ℕ, i < j → steadyLobuleChain c_inflow a k j < steadyLobuleChain c_inflow a k i)) ∧
    (∀ (a k c_inflow : ℝ) (c_prev : ℕ → ℝ),
      0 < a → 0 < k → 0 < c_inflow →
      (∀ i : ℕ, 0 ≤ c_prev i) →
      (∀ i : ℕ, c_prev (i + 1) ≤ c_prev i) →
      c_prev 0 ≤ c_inflow →
      transientLobuleChain a k c_inflow c_prev 0 = c_inflow ∧
      (∀ i : ℕ, (1 + a + k) * transientLobuleChain a k c_inflow c_prev (i + 1) =
        c_prev (i + 1) + a * transientLobuleChain a k c_inflow c_prev i) ∧
      (∀ i : ℕ, 0 < transientLobuleChain a k c_inflow c_prev (i + 1) ∧
        transientLobuleChain a k c_inflow c_prev (i + 1) <
          transientLobuleChain a k c_inflow c_prev i ∧
        transientLobuleChain a k c_inflow c_prev i ≤ c_inflow) ∧
      (∀ i : ℕ, transientLobuleChain a k c_inflow (fun _ => 0) i =
        c_inflow * (a / (1 + a + k)) ^ i)) ∧
    (∀ (c : ℕ → ℝ), (∀ i : ℕ, 0 < c (i + 1) ∧ c (i + 1) < c i) →
      ∀ M : ℕ, 0 < M →
      zoneMean c (2 * M) M < zoneMean c M M ∧
      zoneMean c M M < zoneMean c 0 M ∧
      0 < zoneMean c (2 * M) M) ∧
    (∀ k c_inflow : ℝ, ∀ M : ℕ, 0 < k → 0 < c_inflow → 0 < M →
      (∀ i : ℕ, 0 < steadyLobuleChain c_inflow 81000 k (i + 1) ∧
        steadyLobuleChain c_inflow 81000 k (i + 1) < steadyLobuleChain c_inflow 81000 k i) ∧
      zoneMean (steadyLobuleChain c_inflow 81000 k) (2 * M) M <
        zoneMean (steadyLobuleChain c_inflow 81000 k) M M ∧
      zoneMean (steadyLobuleChain c_inflow 81000 k) M M <
        zoneMean (steadyLobuleChain c_inflow 81000 k) 0 M ∧
      (∀ i : ℕ, 0 < transientLobuleChain 81000 k c_inflow (fun _ => 0) (i + 1) ∧
        transientLobuleChain 81000 k c_inflow (fun _ => 0) (i + 1) <
          transientLobuleChain 81000 k c_inflow (fun _ => 0) i) ∧
      zoneMean (transientLobuleChain 81000 k c_inflow (fun _ => 0)) (2 * M) M <
        zoneMean (transientLobuleChain 81000 k c_inflow (fun _ => 0)) M M ∧
      zoneMean (transientLobuleChain 81000 k c_inflow (fun _ => 0)) M M <
        zoneMean (transientLobuleChain 81000 k c_inflow (fun _ => 0)) 0 M) := by
  have hsteady : ∀ c_inflow a k : ℝ, 0 < c_inflow → 0 < a → 0 < k →
      steadyLobuleChain c_inflow a k 0 = c_inflow ∧
      (∀ i : ℕ, (a + k) * steadyLobuleChain c_inflow a k (i + 1) =
        a * steadyLobuleChain c_inflow a k i) ∧
      (∀ i : ℕ, 0 < steadyLobuleChain c_inflow a k (i + 1) ∧
        steadyLobuleChain c_inflow a k (i + 1) < steadyLobuleChain c_inflow a k i ∧
        steadyLobuleChain c_inflow a k i ≤ c_inflow) ∧
      (∀ i j : ℕ, i < j → steadyLobuleChain c_inflow a k j < steadyLobuleChain c_inflow a k i) := by
    intro c_inflow a k hc ha hk
    have hden : 0 < a + k := by linarith
    have hr_pos : 0 < a / (a + k) := div_pos ha hden
    have hr_lt1 : a / (a + k) < 1 := (div_lt_one hden).mpr (by linarith)
    have h0 : steadyLobuleChain c_inflow a k 0 = c_inflow := by
      unfold steadyLobuleChain
      simp
    have heq : ∀ i : ℕ, (a + k) * steadyLobuleChain c_inflow a k (i + 1) =
        a * steadyLobuleChain c_inflow a k i := by
      intro i
      unfold steadyLobuleChain
      rw [pow_succ]
      field_simp [hden.ne']
    have hstep : ∀ i : ℕ, 0 < steadyLobuleChain c_inflow a k (i + 1) ∧
        steadyLobuleChain c_inflow a k (i + 1) < steadyLobuleChain c_inflow a k i ∧
        steadyLobuleChain c_inflow a k i ≤ c_inflow := by
      intro i
      have hi_pos : 0 < steadyLobuleChain c_inflow a k i := by
        unfold steadyLobuleChain
        exact mul_pos hc (pow_pos hr_pos i)
      have hsucc_pos : 0 < steadyLobuleChain c_inflow a k (i + 1) := by
        unfold steadyLobuleChain
        exact mul_pos hc (pow_pos hr_pos (i + 1))
      have hsucc_lt :
          steadyLobuleChain c_inflow a k (i + 1) < steadyLobuleChain c_inflow a k i := by
        unfold steadyLobuleChain
        rw [pow_succ]
        have h1 : (a / (a + k)) ^ i * (a / (a + k)) < (a / (a + k)) ^ i * 1 :=
          mul_lt_mul_of_pos_left hr_lt1 (pow_pos hr_pos i)
        rw [mul_one] at h1
        exact mul_lt_mul_of_pos_left h1 hc
      have hle : steadyLobuleChain c_inflow a k i ≤ c_inflow := by
        unfold steadyLobuleChain
        have hpow_le : (a / (a + k)) ^ i ≤ 1 := pow_le_one₀ hr_pos.le hr_lt1.le
        calc
          c_inflow * (a / (a + k)) ^ i ≤ c_inflow * 1 := mul_le_mul_of_nonneg_left hpow_le hc.le
          _ = c_inflow := mul_one _
      exact ⟨hsucc_pos, hsucc_lt, hle⟩
    exact ⟨h0, heq, hstep, strict_antitone_of_succ_lt _ (fun i => (hstep i).2.1)⟩
  have htrans : ∀ (a k c_inflow : ℝ) (c_prev : ℕ → ℝ),
      0 < a → 0 < k → 0 < c_inflow →
      (∀ i : ℕ, 0 ≤ c_prev i) →
      (∀ i : ℕ, c_prev (i + 1) ≤ c_prev i) →
      c_prev 0 ≤ c_inflow →
      transientLobuleChain a k c_inflow c_prev 0 = c_inflow ∧
      (∀ i : ℕ, (1 + a + k) * transientLobuleChain a k c_inflow c_prev (i + 1) =
        c_prev (i + 1) + a * transientLobuleChain a k c_inflow c_prev i) ∧
      (∀ i : ℕ, 0 < transientLobuleChain a k c_inflow c_prev (i + 1) ∧
        transientLobuleChain a k c_inflow c_prev (i + 1) <
          transientLobuleChain a k c_inflow c_prev i ∧
        transientLobuleChain a k c_inflow c_prev i ≤ c_inflow) ∧
      (∀ i : ℕ, transientLobuleChain a k c_inflow (fun _ => 0) i =
        c_inflow * (a / (1 + a + k)) ^ i) := by
    intro a k c_inflow c_prev ha hk hc hprev_nonneg hprev_anti hprev0
    have hden : 0 < 1 + a + k := by linarith
    have h0 : transientLobuleChain a k c_inflow c_prev 0 = c_inflow := rfl
    have heq : ∀ i : ℕ, (1 + a + k) * transientLobuleChain a k c_inflow c_prev (i + 1) =
        c_prev (i + 1) + a * transientLobuleChain a k c_inflow c_prev i := by
      intro i
      change (1 + a + k) * ((c_prev (i + 1) + a * transientLobuleChain a k c_inflow c_prev i) /
          (1 + a + k)) = _
      field_simp [hden.ne']
    have hchain_props : ∀ i : ℕ,
        0 < transientLobuleChain a k c_inflow c_prev i ∧
        transientLobuleChain a k c_inflow c_prev (i + 1) <
          transientLobuleChain a k c_inflow c_prev i ∧
        transientLobuleChain a k c_inflow c_prev i ≤ c_inflow := by
      intro i
      induction i with
      | zero =>
          have hc1_lt : transientLobuleChain a k c_inflow c_prev 1 <
              transientLobuleChain a k c_inflow c_prev 0 := by
            have hprev1_le : c_prev 1 ≤ c_inflow := le_trans (hprev_anti 0) hprev0
            have hkc : 0 < k * c_inflow := mul_pos hk hc
            have hmul : (1 + a + k) * transientLobuleChain a k c_inflow c_prev 1 <
                (1 + a + k) * transientLobuleChain a k c_inflow c_prev 0 := by
              rw [heq 0, h0]
              linarith
            exact lt_of_mul_lt_mul_left hmul hden.le
          exact ⟨hc, hc1_lt, le_rfl⟩
      | succ i ih =>
          have hsucc_pos : 0 < transientLobuleChain a k c_inflow c_prev (i + 1) := by
            change 0 < (c_prev (i + 1) + a * transientLobuleChain a k c_inflow c_prev i) /
              (1 + a + k)
            exact div_pos (by nlinarith [hprev_nonneg (i + 1), ih.1]) hden
          have hsucc_lt : transientLobuleChain a k c_inflow c_prev (i + 2) <
              transientLobuleChain a k c_inflow c_prev (i + 1) := by
            have hanti := hprev_anti (i + 1)
            have ha_lt : a * transientLobuleChain a k c_inflow c_prev (i + 1) <
                a * transientLobuleChain a k c_inflow c_prev i :=
              mul_lt_mul_of_pos_left ih.2.1 ha
            have hmul : (1 + a + k) * transientLobuleChain a k c_inflow c_prev (i + 2) <
                (1 + a + k) * transientLobuleChain a k c_inflow c_prev (i + 1) := by
              rw [heq (i + 1), heq i]
              linarith
            exact lt_of_mul_lt_mul_left hmul hden.le
          exact ⟨hsucc_pos, hsucc_lt, le_trans ih.2.1.le ih.2.2⟩
    have hstep : ∀ i : ℕ, 0 < transientLobuleChain a k c_inflow c_prev (i + 1) ∧
        transientLobuleChain a k c_inflow c_prev (i + 1) <
          transientLobuleChain a k c_inflow c_prev i ∧
        transientLobuleChain a k c_inflow c_prev i ≤ c_inflow :=
      fun i => ⟨(hchain_props (i + 1)).1, (hchain_props i).2.1, (hchain_props i).2.2⟩
    have hzero : ∀ i : ℕ, transientLobuleChain a k c_inflow (fun _ => 0) i =
        c_inflow * (a / (1 + a + k)) ^ i := by
      intro i
      induction i with
      | zero => simp [transientLobuleChain]
      | succ i ih =>
          change (0 + a * transientLobuleChain a k c_inflow (fun _ => 0) i) / (1 + a + k) = _
          rw [ih, pow_succ]
          ring
    exact ⟨h0, heq, hstep, hzero⟩
  refine ⟨hsteady, htrans, zoneMean_strict_gt, ?_⟩
  intro k c_inflow M hk hc hM
  have hs := hsteady c_inflow 81000 k hc (by norm_num) hk
  have hs_step : ∀ i : ℕ, 0 < steadyLobuleChain c_inflow 81000 k (i + 1) ∧
      steadyLobuleChain c_inflow 81000 k (i + 1) < steadyLobuleChain c_inflow 81000 k i :=
    fun i => ⟨(hs.2.2.1 i).1, (hs.2.2.1 i).2.1⟩
  have hsz := zoneMean_strict_gt (steadyLobuleChain c_inflow 81000 k) hs_step M hM
  have ht := htrans 81000 k c_inflow (fun _ => 0) (by norm_num) hk hc
    (fun _ => le_rfl) (fun _ => le_rfl) hc.le
  have ht_step : ∀ i : ℕ, 0 < transientLobuleChain 81000 k c_inflow (fun _ => 0) (i + 1) ∧
      transientLobuleChain 81000 k c_inflow (fun _ => 0) (i + 1) <
        transientLobuleChain 81000 k c_inflow (fun _ => 0) i :=
    fun i => ⟨(ht.2.2.1 i).1, (ht.2.2.1 i).2.1⟩
  have htz := zoneMean_strict_gt (transientLobuleChain 81000 k c_inflow (fun _ => 0)) ht_step M hM
  exact ⟨hs_step, hsz.1, hsz.2.1, ht_step, htz.1, htz.2.1⟩

end HepaticLobuleZonation

/-! ## Section 5: `ECMVascularTANCell` Parameter Budget (`692` params, `< 2.2%` SMEM, `O(1)`) -/

section ECMVascularParamBudget

/-- Stage 1 surprise threshold parameters (`eps_raw`: `d_u = 7`). -/
def ecmStage1SurpriseParams : ℕ := 7

/-- Stage 2 P1-A 2-head metric band-pass temporal attention parameters
(`q_projs`: `24`, `k_projs`: `16`, `v_projs`: `32`, `gamma_raw`: `2`, total `74`). -/
def ecmStage2AttnParams : ℕ := 74

/-- Stage 3 bias-free surprise modulation parameters (`W_s`: `7 * 4 = 28`). -/
def ecmStage3ModParams : ℕ := 28

/-- Stage 4 dissipative latent ODE parameters (`s0`: `280`, `s1`: `60`,
`alpha_z_raw`: `4`, `lambda_raw`: `4`, total `348`). -/
def ecmStage4OdeParams : ℕ := 348

/-- Stage 5 physics-locked phenotypic readout parameters
(`ro0`: `11 * 12 + 12 = 144`, `readout_out`: `12 * 7 + 7 = 91`, total `235`). -/
def ecmStage5ReadoutParams : ℕ := 235

/-- Total trainable parameters of `ECMVascularTANCell`, strictly `O(1)` in window size `W`. -/
def ecmVascularParamCount (_W : ℕ) : ℕ :=
  ecmStage1SurpriseParams + ecmStage2AttnParams + ecmStage3ModParams +
    ecmStage4OdeParams + ecmStage5ReadoutParams

/-- General architectural parameter count formula for `ECMVascularTANCell`,
matching `research_phase2_ecm_vascular/ecm_q_tensor.py`. -/
def ecmVascularParamCountGeneral (d_u d_z d_out n_heads d_v h_state h_ro _W : ℕ) : ℕ :=
  let d_c := n_heads * d_v
  let d_e := d_u + 2 * d_c + d_z
  d_u +
    (n_heads * ((d_z + d_u + 1) + (d_u + 1) + (d_u * d_v + d_v)) + n_heads) +
    (d_u * d_c) +
    ((d_e * h_state + h_state) + (h_state * d_z + d_z) + 2 * d_z) +
    (((d_z + d_u) * h_ro + h_ro) + (h_ro * d_out + d_out))

/-- 128 KB GPU shared memory byte budget (`128 * 1024 = 131072`). -/
def smem128KBBytes : ℕ := 128 * 1024

/-- **Theorem 5 (`ecm_vascular_tan_cell_exact_params_692`)**:
Exact parameter verification for `ECMVascularTANCell` (`692` trainable parameters =
`7 + 74 + 28 + 348 + 235`), `2768` FP32 bytes (`< 3072 < 131072`, strictly `< 2.2%` of
128 KB GPU shared memory), and strict `O(1)` independence of history window length `W`. -/
theorem ecm_vascular_tan_cell_exact_params_692 :
    ecmStage1SurpriseParams = 7 ∧
    ecmStage2AttnParams = 74 ∧
    ecmStage3ModParams = 28 ∧
    ecmStage4OdeParams = 348 ∧
    ecmStage5ReadoutParams = 235 ∧
    ecmStage1SurpriseParams + ecmStage2AttnParams + ecmStage3ModParams +
      ecmStage4OdeParams + ecmStage5ReadoutParams = 692 ∧
    (∀ W : ℕ, ecmVascularParamCount W = 692 ∧
      ecmVascularParamCountGeneral 7 4 7 2 2 14 12 W = 692) ∧
    (∀ W₁ W₂ : ℕ, ecmVascularParamCount W₁ = ecmVascularParamCount W₂) ∧
    (4 * ecmVascularParamCount 5 = 2768 ∧
      2768 < 3072 ∧
      3072 < smem128KBBytes ∧
      2768 * 1000 < 22 * smem128KBBytes) := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, ?_, ?_, ?_, ?_⟩
  · norm_num [ecmStage1SurpriseParams, ecmStage2AttnParams, ecmStage3ModParams,
      ecmStage4OdeParams, ecmStage5ReadoutParams]
  · intro W
    constructor
    · norm_num [ecmVascularParamCount, ecmStage1SurpriseParams, ecmStage2AttnParams,
        ecmStage3ModParams, ecmStage4OdeParams, ecmStage5ReadoutParams]
    · norm_num [ecmVascularParamCountGeneral]
  · intro W₁ W₂
    rfl
  · norm_num [ecmVascularParamCount, ecmStage1SurpriseParams, ecmStage2AttnParams,
      ecmStage3ModParams, ecmStage4OdeParams, ecmStage5ReadoutParams, smem128KBBytes]

end ECMVascularParamBudget

/-! ## Axiom Audit (`#print axioms` for all 5 required main theorems) -/

#print axioms antiparallel_vector_cancellation_vs_q_tensor_preservation
#print axioms nematic_contact_guidance_mobility_pos_def
#print axioms implicit_upwind_adr_3d_m_matrix_row_dominance_and_box
#print axioms hepatic_lobule_monotone_zonation_under_implicit_upwind
#print axioms ecm_vascular_tan_cell_exact_params_692

end TANTissue.ECMVascular
