import Mathlib.Basic.Real.Basic
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Data.Finset.Card
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum

/-!
# Module 3: Patankar-IMEX PDE Solver, M-Matrix Invariance & CIC Operators (`TANTissue.PDESolver`)

Formalizes the spatial discretization and unconditional stability invariants of
`src/tan_tissue/pde.py` and `theory_teamwork/track03_stability_and_anti_hacking.md`
(Section 1.1 Stage 3 & Section 1.2 Theorem 1.1):

1. **Group 1 — Node-Level Patankar-IMEX Box Invariance**:
   - `patankar_2d_node_box_invariance`
   - `patankar_3d_node_box_invariance`
   - `patankar_drug_box_invariance`
2. **Group 2 — Full 2D Grid RB-GS Sweep & Multistep Box Invariance**:
   - `rb_gs_red_pass_box_invariance`, `rb_gs_black_pass_box_invariance`, `rb_gs_sweep_box_invariance`
   - `patankar_multistep_box_invariance`
   - `patankar_drug_multistep_box_invariance`
3. **Group 3 — M-Matrix Row Dominance, Discrete Maximum Principle & Exact Solve Box Invariance**:
   - `interior_nbr_count_le_four`
   - `m_matrix_row_dominance`
   - `discrete_maximum_principle_lower`
   - `discrete_maximum_principle_upper`
   - `patankar_exact_solve_box_invariance`
4. **Group 4 — 2D Bilinear & 3D Trilinear CIC Properties**:
   - `cic_2d_weights_nonneg_and_sum_one`
   - `cic_3d_weights_nonneg_and_sum_one`
   - `cic_gather_preserves_box`
   - `cic_gather_3d_preserves_box`
   - `cic_splat_mass_conservation`
   - `cic_splat_3d_mass_conservation`
5. **Group 5 — Explicit Euler CFL Breakdown Counterexamples**:
   - `explicit_euler_cfl_violation_negative`
   - `explicit_euler_simconfig_default_negative`
6. **Group 6 — Negative `V_max` Breaks Upper-Bound Invariance**:
   - `s_minus_pos_and_kappa_zero_of_neg_vmax`
   - `negative_vmax_breaks_upper_bound`
-/

namespace TANTissue.PDESolver

open scoped BigOperators

/-! ## Group 1: Node-Level Patankar-IMEX Box Invariance -/

section Group1NodePatankar

/-- 2D 4-neighbor Patankar-IMEX node update (`pde.py:128,137`). -/
noncomputable def patankarUpdate2D (c_m c_ext s1 s2 s3 s4 dt_sub alpha gamma kappa : ℝ) : ℝ :=
  (c_m + dt_sub * gamma * c_ext + alpha * (s1 + s2 + s3 + s4)) /
    (1 + dt_sub * (gamma + kappa) + 4 * alpha)

/-- 3D 6-neighbor Patankar-IMEX node update. -/
noncomputable def patankarUpdate3D (c_m c_ext s1 s2 s3 s4 s5 s6 dt_sub alpha gamma kappa : ℝ) : ℝ :=
  (c_m + dt_sub * gamma * c_ext + alpha * (s1 + s2 + s3 + s4 + s5 + s6)) /
    (1 + dt_sub * (gamma + kappa) + 6 * alpha)

/-- 2D 4-neighbor Patankar-IMEX drug node update with linear clearance `lambda_p > 0` (`pde.py:260-263`). -/
noncomputable def patankarDrugUpdate (p_m p_ext s1 s2 s3 s4 dt_sub alpha gamma kappa lambda_p : ℝ) : ℝ :=
  (p_m + dt_sub * gamma * p_ext + alpha * (s1 + s2 + s3 + s4)) /
    (1 + dt_sub * (gamma + kappa + lambda_p) + 4 * alpha)

/-- **Theorem 1 (`patankar_2d_node_box_invariance`)**:
Unconditional `[0, C_star]` box invariance of the 2D 4-neighbor Patankar-IMEX node update
for all `dt_sub > 0`, `alpha > 0`, `gamma ≥ 0`, `kappa ≥ 0`. -/
theorem patankar_2d_node_box_invariance
    (C_star c_m c_ext s1 s2 s3 s4 dt_sub alpha gamma kappa : ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 < alpha)
    (hgamma : 0 ≤ gamma) (hkappa : 0 ≤ kappa)
    (hcm : 0 ≤ c_m ∧ c_m ≤ C_star)
    (hcext : 0 ≤ c_ext ∧ c_ext ≤ C_star)
    (hs1 : 0 ≤ s1 ∧ s1 ≤ C_star)
    (hs2 : 0 ≤ s2 ∧ s2 ≤ C_star)
    (hs3 : 0 ≤ s3 ∧ s3 ≤ C_star)
    (hs4 : 0 ≤ s4 ∧ s4 ≤ C_star) :
    0 ≤ patankarUpdate2D c_m c_ext s1 s2 s3 s4 dt_sub alpha gamma kappa ∧
      patankarUpdate2D c_m c_ext s1 s2 s3 s4 dt_sub alpha gamma kappa ≤ C_star := by
  unfold patankarUpdate2D
  have hC : 0 ≤ C_star := le_trans hcm.1 hcm.2
  have hgk : 0 ≤ gamma + kappa := add_nonneg hgamma hkappa
  have hdt_gk : 0 ≤ dt_sub * (gamma + kappa) := mul_nonneg (le_of_lt hdt) hgk
  have hden : 0 < 1 + dt_sub * (gamma + kappa) + 4 * alpha := by linarith
  have hnum_nonneg : 0 ≤ c_m + dt_sub * gamma * c_ext + alpha * (s1 + s2 + s3 + s4) := by
    have h1 : 0 ≤ dt_sub * gamma * c_ext :=
      mul_nonneg (mul_nonneg (le_of_lt hdt) hgamma) hcext.1
    have h2 : 0 ≤ alpha * (s1 + s2 + s3 + s4) :=
      mul_nonneg (le_of_lt halpha) (by linarith [hs1.1, hs2.1, hs3.1, hs4.1])
    linarith [hcm.1]
  refine ⟨div_nonneg hnum_nonneg (le_of_lt hden), ?_⟩
  rw [div_le_iff₀ hden]
  have hdiff1 : 0 ≤ dt_sub * gamma * (C_star - c_ext) :=
    mul_nonneg (mul_nonneg (le_of_lt hdt) hgamma) (sub_nonneg.mpr hcext.2)
  have hdiff2 : 0 ≤ dt_sub * kappa * C_star :=
    mul_nonneg (mul_nonneg (le_of_lt hdt) hkappa) hC
  have hdiff3 : 0 ≤ alpha * ((C_star - s1) + (C_star - s2) + (C_star - s3) + (C_star - s4)) :=
    mul_nonneg (le_of_lt halpha) (by linarith [hs1.2, hs2.2, hs3.2, hs4.2])
  linarith [hcm.2]

/-- **Theorem 2 (`patankar_3d_node_box_invariance`)**:
Unconditional `[0, C_star]` box invariance of the 3D 6-neighbor Patankar-IMEX node update
for all `dt_sub > 0`, `alpha > 0`, `gamma ≥ 0`, `kappa ≥ 0`. -/
theorem patankar_3d_node_box_invariance
    (C_star c_m c_ext s1 s2 s3 s4 s5 s6 dt_sub alpha gamma kappa : ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 < alpha)
    (hgamma : 0 ≤ gamma) (hkappa : 0 ≤ kappa)
    (hcm : 0 ≤ c_m ∧ c_m ≤ C_star)
    (hcext : 0 ≤ c_ext ∧ c_ext ≤ C_star)
    (hs1 : 0 ≤ s1 ∧ s1 ≤ C_star)
    (hs2 : 0 ≤ s2 ∧ s2 ≤ C_star)
    (hs3 : 0 ≤ s3 ∧ s3 ≤ C_star)
    (hs4 : 0 ≤ s4 ∧ s4 ≤ C_star)
    (hs5 : 0 ≤ s5 ∧ s5 ≤ C_star)
    (hs6 : 0 ≤ s6 ∧ s6 ≤ C_star) :
    0 ≤ patankarUpdate3D c_m c_ext s1 s2 s3 s4 s5 s6 dt_sub alpha gamma kappa ∧
      patankarUpdate3D c_m c_ext s1 s2 s3 s4 s5 s6 dt_sub alpha gamma kappa ≤ C_star := by
  unfold patankarUpdate3D
  have hC : 0 ≤ C_star := le_trans hcm.1 hcm.2
  have hdt_gk : 0 ≤ dt_sub * (gamma + kappa) :=
    mul_nonneg (le_of_lt hdt) (add_nonneg hgamma hkappa)
  have hden : 0 < 1 + dt_sub * (gamma + kappa) + 6 * alpha := by linarith
  have hnum_nonneg :
      0 ≤ c_m + dt_sub * gamma * c_ext + alpha * (s1 + s2 + s3 + s4 + s5 + s6) := by
    have h1 : 0 ≤ dt_sub * gamma * c_ext :=
      mul_nonneg (mul_nonneg (le_of_lt hdt) hgamma) hcext.1
    have h2 : 0 ≤ alpha * (s1 + s2 + s3 + s4 + s5 + s6) :=
      mul_nonneg (le_of_lt halpha)
        (by linarith [hs1.1, hs2.1, hs3.1, hs4.1, hs5.1, hs6.1])
    linarith [hcm.1]
  refine ⟨div_nonneg hnum_nonneg (le_of_lt hden), ?_⟩
  rw [div_le_iff₀ hden]
  have hdiff1 : 0 ≤ dt_sub * gamma * (C_star - c_ext) :=
    mul_nonneg (mul_nonneg (le_of_lt hdt) hgamma) (sub_nonneg.mpr hcext.2)
  have hdiff2 : 0 ≤ dt_sub * kappa * C_star :=
    mul_nonneg (mul_nonneg (le_of_lt hdt) hkappa) hC
  have hdiff3 :
      0 ≤ alpha * ((C_star - s1) + (C_star - s2) + (C_star - s3) +
        (C_star - s4) + (C_star - s5) + (C_star - s6)) :=
    mul_nonneg (le_of_lt halpha)
      (by linarith [hs1.2, hs2.2, hs3.2, hs4.2, hs5.2, hs6.2])
  linarith [hcm.2]

/-- **Theorem 3 (`patankar_drug_box_invariance`)**:
Unconditional `[0, P_star]` box invariance of the drug Patankar-IMEX node update with
`lambda_p > 0`, proved by direct reduction to `patankar_2d_node_box_invariance` via `kappa + lambda_p`. -/
theorem patankar_drug_box_invariance
    (P_star p_m p_ext s1 s2 s3 s4 dt_sub alpha gamma kappa lambda_p : ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 < alpha)
    (hgamma : 0 ≤ gamma) (hkappa : 0 ≤ kappa) (hlam : 0 < lambda_p)
    (hpm : 0 ≤ p_m ∧ p_m ≤ P_star)
    (hpext : 0 ≤ p_ext ∧ p_ext ≤ P_star)
    (hs1 : 0 ≤ s1 ∧ s1 ≤ P_star)
    (hs2 : 0 ≤ s2 ∧ s2 ≤ P_star)
    (hs3 : 0 ≤ s3 ∧ s3 ≤ P_star)
    (hs4 : 0 ≤ s4 ∧ s4 ≤ P_star) :
    0 ≤ patankarDrugUpdate p_m p_ext s1 s2 s3 s4 dt_sub alpha gamma kappa lambda_p ∧
      patankarDrugUpdate p_m p_ext s1 s2 s3 s4 dt_sub alpha gamma kappa lambda_p ≤ P_star := by
  have heq :
      patankarDrugUpdate p_m p_ext s1 s2 s3 s4 dt_sub alpha gamma kappa lambda_p =
        patankarUpdate2D p_m p_ext s1 s2 s3 s4 dt_sub alpha gamma (kappa + lambda_p) := by
    unfold patankarDrugUpdate patankarUpdate2D
    ring
  rw [heq]
  exact patankar_2d_node_box_invariance P_star p_m p_ext s1 s2 s3 s4 dt_sub alpha gamma
    (kappa + lambda_p) hdt halpha hgamma (by linarith) hpm hpext hs1 hs2 hs3 hs4

end Group1NodePatankar

/-! ## Group 2: Full 2D Grid RB-GS Sweep & Multistep Box Invariance -/

section Group2GridRBGS

/-- Interior node predicate on a `G × G` grid (`pde.py:165`). -/
def isInterior (G : ℕ) (i j : Fin G) : Prop :=
  1 ≤ i.val ∧ i.val + 1 < G ∧ 1 ≤ j.val ∧ j.val + 1 < G

instance (G : ℕ) (i j : Fin G) : Decidable (isInterior G i j) :=
  inferInstanceAs (Decidable (1 ≤ i.val ∧ i.val + 1 < G ∧ 1 ≤ j.val ∧ j.val + 1 < G))

/-- Red checkerboard interior mask (`pde.py:166`). -/
def isRed (G : ℕ) (i j : Fin G) : Prop :=
  isInterior G i j ∧ (i.val + j.val) % 2 = 0

instance (G : ℕ) (i j : Fin G) : Decidable (isRed G i j) :=
  inferInstanceAs (Decidable (isInterior G i j ∧ (i.val + j.val) % 2 = 0))

/-- Black checkerboard interior mask (`pde.py:167`). -/
def isBlack (G : ℕ) (i j : Fin G) : Prop :=
  isInterior G i j ∧ (i.val + j.val) % 2 = 1

instance (G : ℕ) (i j : Fin G) : Decidable (isBlack G i j) :=
  inferInstanceAs (Decidable (isInterior G i j ∧ (i.val + j.val) % 2 = 1))

/-- 4-neighbor values `(u[i+1,j], u[i-1,j], u[i,j+1], u[i,j-1])` at interior nodes (`pde.py:122-127`). -/
def nbrValues (G : ℕ) (u : Fin G → Fin G → ℝ) (i j : Fin G) : ℝ × ℝ × ℝ × ℝ :=
  if h : isInterior G i j then
    (u ⟨i.val + 1, h.2.1⟩ j,
     u ⟨i.val - 1, by omega⟩ j,
     u i ⟨j.val + 1, h.2.2.2⟩,
     u i ⟨j.val - 1, by omega⟩)
  else
    (0, 0, 0, 0)

/-- Dirichlet boundary imposition: interior retains `u`, boundary set to `c_ext` (`pde.py:118`). -/
def applyDirichlet (G : ℕ) (u : Fin G → Fin G → ℝ) (c_ext : ℝ) (i j : Fin G) : ℝ :=
  if isInterior G i j then u i j else c_ext

/-- Red pass of Red-Black Gauss-Seidel (`pde.py:122-129`). -/
noncomputable def rbGsRedPass (G : ℕ) (u_m u_curr : Fin G → Fin G → ℝ)
    (c_ext dt_sub alpha : ℝ) (gamma kappa : Fin G → Fin G → ℝ)
    (i j : Fin G) : ℝ :=
  if isRed G i j then
    let (s1, s2, s3, s4) := nbrValues G u_curr i j
    patankarUpdate2D (u_m i j) c_ext s1 s2 s3 s4 dt_sub alpha (gamma i j) (kappa i j)
  else
    u_curr i j

/-- Black pass of Red-Black Gauss-Seidel reading neighbors from `u_red` (`pde.py:131-138`). -/
noncomputable def rbGsBlackPass (G : ℕ) (u_m u_red : Fin G → Fin G → ℝ)
    (c_ext dt_sub alpha : ℝ) (gamma kappa : Fin G → Fin G → ℝ)
    (i j : Fin G) : ℝ :=
  if isBlack G i j then
    let (s1, s2, s3, s4) := nbrValues G u_red i j
    patankarUpdate2D (u_m i j) c_ext s1 s2 s3 s4 dt_sub alpha (gamma i j) (kappa i j)
  else
    u_red i j

/-- Single sequential Red-then-Black Gauss-Seidel sweep (`pde.py:121-138`). -/
noncomputable def rbGsSweep (G : ℕ) (u_m u_curr : Fin G → Fin G → ℝ)
    (c_ext dt_sub alpha : ℝ) (gamma kappa : Fin G → Fin G → ℝ) :
    Fin G → Fin G → ℝ :=
  rbGsBlackPass G u_m (rbGsRedPass G u_m u_curr c_ext dt_sub alpha gamma kappa)
    c_ext dt_sub alpha gamma kappa

/-- `K_rb` sequential RB-GS sweeps with frozen substep-start field `u_m` (`pde.py:121-138`). -/
noncomputable def rbGsSweeps : ℕ → (G : ℕ) → (Fin G → Fin G → ℝ) → (Fin G → Fin G → ℝ) →
    ℝ → ℝ → ℝ → (Fin G → Fin G → ℝ) → (Fin G → Fin G → ℝ) → (Fin G → Fin G → ℝ)
  | 0, _, _, u_curr, _, _, _, _, _ => u_curr
  | k + 1, G, u_m, u_curr, c_ext, dt_sub, alpha, gamma, kappa =>
      rbGsSweeps k G u_m (rbGsSweep G u_m u_curr c_ext dt_sub alpha gamma kappa)
        c_ext dt_sub alpha gamma kappa

/-- `M_pde` Patankar-IMEX substeps, each running `K_rb` RB-GS sweeps (`pde.py:119-139`). -/
noncomputable def patankarSubsteps : ℕ → ℕ → (G : ℕ) → (Fin G → Fin G → ℝ) →
    ℝ → ℝ → ℝ → (Fin G → Fin G → ℝ) → (Fin G → Fin G → ℝ) → (Fin G → Fin G → ℝ)
  | 0, _, _, u_curr, _, _, _, _, _ => u_curr
  | m + 1, K_rb, G, u_curr, c_ext, dt_sub, alpha, gamma, kappa =>
      patankarSubsteps m K_rb G
        (rbGsSweeps K_rb G u_curr u_curr c_ext dt_sub alpha gamma kappa)
        c_ext dt_sub alpha gamma kappa

/-- Full `M_pde`-substep, `K_rb`-sweep Patankar-IMEX RB-GS solver with initial Dirichlet imposition (`pde.py:118-139`). -/
noncomputable def patankarMultistep (M_pde K_rb G : ℕ) (u_init : Fin G → Fin G → ℝ)
    (c_ext dt_sub alpha : ℝ) (gamma kappa : Fin G → Fin G → ℝ) :
    Fin G → Fin G → ℝ :=
  patankarSubsteps M_pde K_rb G (applyDirichlet G u_init c_ext) c_ext dt_sub alpha gamma kappa

lemma nbrValues_box {G : ℕ} {C_star : ℝ} (u : Fin G → Fin G → ℝ)
    (hu : ∀ i j, 0 ≤ u i j ∧ u i j ≤ C_star) (i j : Fin G) (hi : isInterior G i j) :
    let (s1, s2, s3, s4) := nbrValues G u i j
    (0 ≤ s1 ∧ s1 ≤ C_star) ∧ (0 ≤ s2 ∧ s2 ≤ C_star) ∧
      (0 ≤ s3 ∧ s3 ≤ C_star) ∧ (0 ≤ s4 ∧ s4 ≤ C_star) := by
  unfold nbrValues
  split_ifs
  exact ⟨hu _ _, hu _ _, hu _ _, hu _ _⟩

/-- Red pass preserves global `[0, C_star]` bounds and Dirichlet boundary values. -/
theorem rb_gs_red_pass_box_invariance
    (G : ℕ) (C_star : ℝ)
    (u_m u_curr : Fin G → Fin G → ℝ)
    (c_ext dt_sub alpha : ℝ) (gamma kappa : Fin G → Fin G → ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 < alpha)
    (hgamma : ∀ i j, 0 ≤ gamma i j) (hkappa : ∀ i j, 0 ≤ kappa i j)
    (hcext : 0 ≤ c_ext ∧ c_ext ≤ C_star)
    (hum : ∀ i j, 0 ≤ u_m i j ∧ u_m i j ≤ C_star)
    (huc : ∀ i j, 0 ≤ u_curr i j ∧ u_curr i j ≤ C_star)
    (hbnd : ∀ i j, ¬ isInterior G i j → u_curr i j = c_ext) :
    let u_red := rbGsRedPass G u_m u_curr c_ext dt_sub alpha gamma kappa
    (∀ i j, 0 ≤ u_red i j ∧ u_red i j ≤ C_star) ∧
      (∀ i j, ¬ isInterior G i j → u_red i j = c_ext) := by
  dsimp only
  constructor
  · intro i j
    unfold rbGsRedPass
    split_ifs with hr
    · have hnbr := nbrValues_box u_curr huc i j hr.1
      dsimp only at hnbr
      exact patankar_2d_node_box_invariance C_star (u_m i j) c_ext
        (nbrValues G u_curr i j).1 (nbrValues G u_curr i j).2.1
        (nbrValues G u_curr i j).2.2.1 (nbrValues G u_curr i j).2.2.2
        dt_sub alpha (gamma i j) (kappa i j)
        hdt halpha (hgamma i j) (hkappa i j)
        (hum i j) hcext hnbr.1 hnbr.2.1 hnbr.2.2.1 hnbr.2.2.2
    · exact huc i j
  · intro i j hnot
    unfold rbGsRedPass
    split_ifs with hr
    · exact absurd hr.1 hnot
    · exact hbnd i j hnot

/-- Black pass preserves global `[0, C_star]` bounds and Dirichlet boundary values. -/
theorem rb_gs_black_pass_box_invariance
    (G : ℕ) (C_star : ℝ)
    (u_m u_red : Fin G → Fin G → ℝ)
    (c_ext dt_sub alpha : ℝ) (gamma kappa : Fin G → Fin G → ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 < alpha)
    (hgamma : ∀ i j, 0 ≤ gamma i j) (hkappa : ∀ i j, 0 ≤ kappa i j)
    (hcext : 0 ≤ c_ext ∧ c_ext ≤ C_star)
    (hum : ∀ i j, 0 ≤ u_m i j ∧ u_m i j ≤ C_star)
    (hur : ∀ i j, 0 ≤ u_red i j ∧ u_red i j ≤ C_star)
    (hbnd : ∀ i j, ¬ isInterior G i j → u_red i j = c_ext) :
    let u_black := rbGsBlackPass G u_m u_red c_ext dt_sub alpha gamma kappa
    (∀ i j, 0 ≤ u_black i j ∧ u_black i j ≤ C_star) ∧
      (∀ i j, ¬ isInterior G i j → u_black i j = c_ext) := by
  dsimp only
  constructor
  · intro i j
    unfold rbGsBlackPass
    split_ifs with hb
    · have hnbr := nbrValues_box u_red hur i j hb.1
      dsimp only at hnbr
      exact patankar_2d_node_box_invariance C_star (u_m i j) c_ext
        (nbrValues G u_red i j).1 (nbrValues G u_red i j).2.1
        (nbrValues G u_red i j).2.2.1 (nbrValues G u_red i j).2.2.2
        dt_sub alpha (gamma i j) (kappa i j)
        hdt halpha (hgamma i j) (hkappa i j)
        (hum i j) hcext hnbr.1 hnbr.2.1 hnbr.2.2.1 hnbr.2.2.2
    · exact hur i j
  · intro i j hnot
    unfold rbGsBlackPass
    split_ifs with hb
    · exact absurd hb.1 hnot
    · exact hbnd i j hnot

/-- **Theorem 4 (`rb_gs_sweep_box_invariance`)**:
Sequential Red-then-Black Gauss-Seidel sweep preserves `[0, C_star]` across the entire
`Fin G × Fin G` grid and preserves Dirichlet boundaries `c_ext`. -/
theorem rb_gs_sweep_box_invariance
    (G : ℕ) (C_star : ℝ)
    (u_m u_curr : Fin G → Fin G → ℝ)
    (c_ext dt_sub alpha : ℝ) (gamma kappa : Fin G → Fin G → ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 < alpha)
    (hgamma : ∀ i j, 0 ≤ gamma i j) (hkappa : ∀ i j, 0 ≤ kappa i j)
    (hcext : 0 ≤ c_ext ∧ c_ext ≤ C_star)
    (hum : ∀ i j, 0 ≤ u_m i j ∧ u_m i j ≤ C_star)
    (huc : ∀ i j, 0 ≤ u_curr i j ∧ u_curr i j ≤ C_star)
    (hbnd : ∀ i j, ¬ isInterior G i j → u_curr i j = c_ext) :
    let u' := rbGsSweep G u_m u_curr c_ext dt_sub alpha gamma kappa
    (∀ i j, 0 ≤ u' i j ∧ u' i j ≤ C_star) ∧
      (∀ i j, ¬ isInterior G i j → u' i j = c_ext) := by
  have hred := rb_gs_red_pass_box_invariance G C_star u_m u_curr c_ext dt_sub alpha gamma kappa
    hdt halpha hgamma hkappa hcext hum huc hbnd
  exact rb_gs_black_pass_box_invariance G C_star u_m
    (rbGsRedPass G u_m u_curr c_ext dt_sub alpha gamma kappa)
    c_ext dt_sub alpha gamma kappa hdt halpha hgamma hkappa hcext hum hred.1 hred.2

lemma rb_gs_sweeps_box_invariance
    (K_rb G : ℕ) (C_star : ℝ)
    (u_m u_curr : Fin G → Fin G → ℝ)
    (c_ext dt_sub alpha : ℝ) (gamma kappa : Fin G → Fin G → ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 < alpha)
    (hgamma : ∀ i j, 0 ≤ gamma i j) (hkappa : ∀ i j, 0 ≤ kappa i j)
    (hcext : 0 ≤ c_ext ∧ c_ext ≤ C_star)
    (hum : ∀ i j, 0 ≤ u_m i j ∧ u_m i j ≤ C_star)
    (huc : ∀ i j, 0 ≤ u_curr i j ∧ u_curr i j ≤ C_star)
    (hbnd : ∀ i j, ¬ isInterior G i j → u_curr i j = c_ext) :
    let u' := rbGsSweeps K_rb G u_m u_curr c_ext dt_sub alpha gamma kappa
    (∀ i j, 0 ≤ u' i j ∧ u' i j ≤ C_star) ∧
      (∀ i j, ¬ isInterior G i j → u' i j = c_ext) := by
  induction K_rb generalizing u_curr with
  | zero =>
      exact ⟨huc, hbnd⟩
  | succ k ih =>
      have hs := rb_gs_sweep_box_invariance G C_star u_m u_curr c_ext dt_sub alpha gamma kappa
        hdt halpha hgamma hkappa hcext hum huc hbnd
      exact ih (rbGsSweep G u_m u_curr c_ext dt_sub alpha gamma kappa) hs.1 hs.2

lemma patankar_substeps_box_invariance
    (M_pde K_rb G : ℕ) (C_star : ℝ)
    (u_curr : Fin G → Fin G → ℝ)
    (c_ext dt_sub alpha : ℝ) (gamma kappa : Fin G → Fin G → ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 < alpha)
    (hgamma : ∀ i j, 0 ≤ gamma i j) (hkappa : ∀ i j, 0 ≤ kappa i j)
    (hcext : 0 ≤ c_ext ∧ c_ext ≤ C_star)
    (huc : ∀ i j, 0 ≤ u_curr i j ∧ u_curr i j ≤ C_star)
    (hbnd : ∀ i j, ¬ isInterior G i j → u_curr i j = c_ext) :
    let u' := patankarSubsteps M_pde K_rb G u_curr c_ext dt_sub alpha gamma kappa
    (∀ i j, 0 ≤ u' i j ∧ u' i j ≤ C_star) ∧
      (∀ i j, ¬ isInterior G i j → u' i j = c_ext) := by
  induction M_pde generalizing u_curr with
  | zero =>
      exact ⟨huc, hbnd⟩
  | succ m ih =>
      have hs := rb_gs_sweeps_box_invariance K_rb G C_star u_curr u_curr c_ext dt_sub alpha
        gamma kappa hdt halpha hgamma hkappa hcext huc huc hbnd
      exact ih (rbGsSweeps K_rb G u_curr u_curr c_ext dt_sub alpha gamma kappa) hs.1 hs.2

/-- **Theorem 5 (`patankar_multistep_box_invariance`)**:
For **all** `M_pde K_rb : ℕ`, `dt_sub > 0`, `alpha > 0`, `gamma ≥ 0`, `kappa ≥ 0`, the full
Patankar-IMEX RB-GS solver preserves `[0, C_star]` globally and Dirichlet boundary `c_ext`. -/
theorem patankar_multistep_box_invariance
    (M_pde K_rb G : ℕ) (C_star : ℝ)
    (u_init : Fin G → Fin G → ℝ)
    (c_ext dt_sub alpha : ℝ) (gamma kappa : Fin G → Fin G → ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 < alpha)
    (hgamma : ∀ i j, 0 ≤ gamma i j) (hkappa : ∀ i j, 0 ≤ kappa i j)
    (hcext : 0 ≤ c_ext ∧ c_ext ≤ C_star)
    (hu0 : ∀ i j, 0 ≤ u_init i j ∧ u_init i j ≤ C_star) :
    let u_out := patankarMultistep M_pde K_rb G u_init c_ext dt_sub alpha gamma kappa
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
    (applyDirichlet G u_init c_ext) c_ext dt_sub alpha gamma kappa
    hdt halpha hgamma hkappa hcext hdir_box hdir_bnd

/-- **Theorem 6 (`patankar_drug_multistep_box_invariance`)**:
For **all** `M_pde K_rb : ℕ` and `lambda_p > 0`, the drug field Patankar-IMEX RB-GS solver
with effective sink `kappa_eff i j := kappa i j + lambda_p` (`pde.py:260-283`) preserves
`[0, P_star]` globally and Dirichlet boundary `p_ext`. -/
theorem patankar_drug_multistep_box_invariance
    (M_pde K_rb G : ℕ) (P_star : ℝ)
    (p_init : Fin G → Fin G → ℝ)
    (p_ext dt_sub alpha lambda_p : ℝ) (gamma kappa : Fin G → Fin G → ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 < alpha) (hlam : 0 < lambda_p)
    (hgamma : ∀ i j, 0 ≤ gamma i j) (hkappa : ∀ i j, 0 ≤ kappa i j)
    (hpext : 0 ≤ p_ext ∧ p_ext ≤ P_star)
    (hp0 : ∀ i j, 0 ≤ p_init i j ∧ p_init i j ≤ P_star) :
    let kappa_eff := fun i j => kappa i j + lambda_p
    let p_out := patankarMultistep M_pde K_rb G p_init p_ext dt_sub alpha gamma kappa_eff
    (∀ i j, 0 ≤ p_out i j ∧ p_out i j ≤ P_star) ∧
      (∀ i j, ¬ isInterior G i j → p_out i j = p_ext) := by
  exact patankar_multistep_box_invariance M_pde K_rb G P_star p_init p_ext dt_sub alpha gamma
    (fun i j => kappa i j + lambda_p) hdt halpha hgamma
    (fun i j => le_trans (hkappa i j) (le_add_of_nonneg_right (le_of_lt hlam))) hpext hp0

end Group2GridRBGS

/-! ## Group 3: M-Matrix Row Dominance, Discrete Maximum Principle & Exact Solve Box Invariance -/

section Group3MMatrixDMP

/-- Z-matrix linear operator `(A u)_x = d_x u_x - ∑_{y ≠ x} a_{x,y} u_y` on `Fin n → ℝ`. -/
def matApply {n : ℕ} (d : Fin n → ℝ) (a : Fin n → Fin n → ℝ) (u : Fin n → ℝ) (x : Fin n) : ℝ :=
  d x * u x - ∑ y ∈ Finset.univ.erase x, a x y * u y

/-- Interior row coordinate `i ∈ {1, ..., G-2}` of flattened interior index `x : Fin ((G-2)*(G-2))`. -/
def row2D (G : ℕ) (x : Fin ((G - 2) * (G - 2))) : ℕ :=
  x.val / (G - 2) + 1

/-- Interior column coordinate `j ∈ {1, ..., G-2}` of flattened interior index `x : Fin ((G-2)*(G-2))`. -/
def col2D (G : ℕ) (x : Fin ((G - 2) * (G - 2))) : ℕ :=
  x.val % (G - 2) + 1

/-- 4-neighbor interior graph adjacency predicate on `Fin ((G - 2) * (G - 2))`. -/
def adj2D (G : ℕ) (x y : Fin ((G - 2) * (G - 2))) : Prop :=
  x ≠ y ∧
    ((row2D G x = row2D G y ∧ (col2D G x = col2D G y + 1 ∨ col2D G y = col2D G x + 1)) ∨
      (col2D G x = col2D G y ∧ (row2D G x = row2D G y + 1 ∨ row2D G y = row2D G x + 1)))

instance (G : ℕ) (x y : Fin ((G - 2) * (G - 2))) : Decidable (adj2D G x y) :=
  inferInstanceAs (Decidable
    (x ≠ y ∧
      ((row2D G x = row2D G y ∧ (col2D G x = col2D G y + 1 ∨ col2D G y = col2D G x + 1)) ∨
        (col2D G x = col2D G y ∧ (row2D G x = row2D G y + 1 ∨ row2D G y = row2D G x + 1)))))

/-- Diagonal entry `1 + dt_sub * (gamma x + kappa x) + 4 * alpha` of the 2D Patankar matrix. -/
def patankarDiag {M : ℕ} (dt_sub alpha : ℝ) (gamma kappa : Fin M → ℝ) (x : Fin M) : ℝ :=
  1 + dt_sub * (gamma x + kappa x) + 4 * alpha

/-- Off-diagonal coupling magnitude `a_{x,y} = alpha` if `adj2D G x y`, else `0`. -/
def patankarOffDiag (G : ℕ) (alpha : ℝ) (x y : Fin ((G - 2) * (G - 2))) : ℝ :=
  if adj2D G x y then alpha else 0

/-- Finset of interior 4-neighbors of `x`. -/
def interiorNbrSet (G : ℕ) (x : Fin ((G - 2) * (G - 2))) :
    Finset (Fin ((G - 2) * (G - 2))) :=
  (Finset.univ.erase x).filter (fun y => adj2D G x y)

/-- Number of interior 4-neighbors of `x` (`∈ {2, 3, 4}` for `G ≥ 3`). -/
def interiorNbrCount (G : ℕ) (x : Fin ((G - 2) * (G - 2))) : ℕ :=
  (interiorNbrSet G x).card

/-- Number of Dirichlet boundary 4-neighbors of `x` (`4 - interiorNbrCount G x`). -/
def boundaryNbrCount (G : ℕ) (x : Fin ((G - 2) * (G - 2))) : ℕ :=
  4 - interiorNbrCount G x

private lemma eq_of_row_col_eq (G : ℕ) (x y : Fin ((G - 2) * (G - 2)))
    (hrow : row2D G x = row2D G y) (hcol : col2D G x = col2D G y) : x = y := by
  unfold row2D at hrow
  unfold col2D at hcol
  have hdiv : x.val / (G - 2) = y.val / (G - 2) := by omega
  have hmod : x.val % (G - 2) = y.val % (G - 2) := by omega
  apply Fin.ext
  calc
    x.val = (G - 2) * (x.val / (G - 2)) + x.val % (G - 2) := (Nat.div_add_mod x.val (G - 2)).symm
    _ = (G - 2) * (y.val / (G - 2)) + y.val % (G - 2) := by rw [hdiv, hmod]
    _ = y.val := Nat.div_add_mod y.val (G - 2)

private def dirMap (G : ℕ) (x y : Fin ((G - 2) * (G - 2))) : Fin 4 :=
  if row2D G x = row2D G y ∧ col2D G y = col2D G x + 1 then 0
  else if row2D G x = row2D G y ∧ col2D G x = col2D G y + 1 then 1
  else if col2D G x = col2D G y ∧ row2D G y = row2D G x + 1 then 2
  else 3

private lemma dirMap_offset (G : ℕ) (x y : Fin ((G - 2) * (G - 2))) (hadj : adj2D G x y) :
    (dirMap G x y = 0 → row2D G y = row2D G x ∧ col2D G y = col2D G x + 1) ∧
    (dirMap G x y = 1 → row2D G y = row2D G x ∧ col2D G y + 1 = col2D G x) ∧
    (dirMap G x y = 2 → row2D G y = row2D G x + 1 ∧ col2D G y = col2D G x) ∧
    (dirMap G x y = 3 → row2D G y + 1 = row2D G x ∧ col2D G y = col2D G x) := by
  unfold adj2D at hadj
  unfold dirMap
  rcases hadj with ⟨_, (⟨hr, hc | hc⟩ | ⟨hc, hr | hr⟩)⟩
  all_goals
    split_ifs <;> refine ⟨?_, ?_, ?_, ?_⟩ <;> intro h <;>
      first | exact absurd h (by decide) | exact ⟨by omega, by omega⟩

/-- **Theorem 7 (`interior_nbr_count_le_four`)**:
Every interior node of a `G × G` grid (`3 ≤ G`) has at most 4 interior neighbors, and the
off-diagonal row sum equals `(interiorNbrCount G x : ℝ) * alpha`. -/
theorem interior_nbr_count_le_four (G : ℕ) (_hG : 3 ≤ G) (alpha : ℝ)
    (x : Fin ((G - 2) * (G - 2))) :
    interiorNbrCount G x ≤ 4 ∧
      ∑ y ∈ Finset.univ.erase x, patankarOffDiag G alpha x y =
        (interiorNbrCount G x : ℝ) * alpha := by
  constructor
  · unfold interiorNbrCount
    have hinj : Set.InjOn (dirMap G x) ↑(interiorNbrSet G x) := by
      intro y₁ hy₁ y₂ hy₂ heq
      rw [Finset.mem_coe, interiorNbrSet, Finset.mem_filter] at hy₁ hy₂
      have h1 := dirMap_offset G x y₁ hy₁.2
      have h2 := dirMap_offset G x y₂ hy₂.2
      match hd : dirMap G x y₁ with
      | ⟨0, _⟩ =>
          have hd2 : dirMap G x y₂ = 0 := heq.symm.trans hd
          obtain ⟨r1, c1⟩ := h1.1 hd
          obtain ⟨r2, c2⟩ := h2.1 hd2
          exact eq_of_row_col_eq G y₁ y₂ (by omega) (by omega)
      | ⟨1, _⟩ =>
          have hd2 : dirMap G x y₂ = 1 := heq.symm.trans hd
          obtain ⟨r1, c1⟩ := h1.2.1 hd
          obtain ⟨r2, c2⟩ := h2.2.1 hd2
          exact eq_of_row_col_eq G y₁ y₂ (by omega) (by omega)
      | ⟨2, _⟩ =>
          have hd2 : dirMap G x y₂ = 2 := heq.symm.trans hd
          obtain ⟨r1, c1⟩ := h1.2.2.1 hd
          obtain ⟨r2, c2⟩ := h2.2.2.1 hd2
          exact eq_of_row_col_eq G y₁ y₂ (by omega) (by omega)
      | ⟨3, _⟩ =>
          have hd2 : dirMap G x y₂ = 3 := heq.symm.trans hd
          obtain ⟨r1, c1⟩ := h1.2.2.2 hd
          obtain ⟨r2, c2⟩ := h2.2.2.2 hd2
          exact eq_of_row_col_eq G y₁ y₂ (by omega) (by omega)
    have hcard := Finset.card_le_card_of_injOn (dirMap G x) (fun _ _ => Finset.mem_univ _) hinj
    simpa using hcard
  · unfold patankarOffDiag interiorNbrCount interiorNbrSet
    rw [← Finset.sum_filter]
    simp [nsmul_eq_mul]

/-- General Patankar stencil diagonal dominance margin lemma (`n_int ≤ 4`). -/
lemma patankar_stencil_margin_ge_one (n_int : ℕ) (hn : n_int ≤ 4)
    (dt_sub alpha gamma kappa : ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 < alpha) (hgamma : 0 ≤ gamma) (hkappa : 0 ≤ kappa) :
    1 ≤ (1 + dt_sub * (gamma + kappa) + 4 * alpha) - (n_int : ℝ) * alpha := by
  have hn_real : (n_int : ℝ) ≤ 4 := by exact_mod_cast hn
  have h1 : 0 ≤ dt_sub * (gamma + kappa) := mul_nonneg (le_of_lt hdt) (add_nonneg hgamma hkappa)
  have h2 : 0 ≤ (4 - (n_int : ℝ)) * alpha := mul_nonneg (by linarith) (le_of_lt halpha)
  linarith

/-- **Theorem 8 (`m_matrix_row_dominance`)**:
Both the general Patankar stencil margin (`≥ 1`) and the concrete 2D interior matrix strict
diagonal dominance on `Fin ((G - 2) * (G - 2))` for `3 ≤ G`. -/
theorem m_matrix_row_dominance (G : ℕ) (hG : 3 ≤ G)
    (dt_sub alpha : ℝ) (gamma kappa : Fin ((G - 2) * (G - 2)) → ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 < alpha)
    (hgamma : ∀ x, 0 ≤ gamma x) (hkappa : ∀ x, 0 ≤ kappa x) :
    (∀ (n_int : ℕ) (g k : ℝ), n_int ≤ 4 → 0 ≤ g → 0 ≤ k →
      1 ≤ (1 + dt_sub * (g + k) + 4 * alpha) - (n_int : ℝ) * alpha) ∧
    (∀ x y, 0 ≤ patankarOffDiag G alpha x y) ∧
    (∀ x, 1 ≤ patankarDiag dt_sub alpha gamma kappa x -
        ∑ y ∈ Finset.univ.erase x, patankarOffDiag G alpha x y ∧
      ∑ y ∈ Finset.univ.erase x, patankarOffDiag G alpha x y <
        patankarDiag dt_sub alpha gamma kappa x) := by
  refine ⟨fun n_int g k hn hg hk =>
    patankar_stencil_margin_ge_one n_int hn dt_sub alpha g k hdt halpha hg hk, ?_, ?_⟩
  · intro x y
    unfold patankarOffDiag
    split_ifs
    · exact le_of_lt halpha
    · exact le_rfl
  · intro x
    obtain ⟨hn4, hsum⟩ := interior_nbr_count_le_four G hG alpha x
    have hmargin : 1 ≤ patankarDiag dt_sub alpha gamma kappa x -
        ∑ y ∈ Finset.univ.erase x, patankarOffDiag G alpha x y := by
      rw [hsum]
      unfold patankarDiag
      exact patankar_stencil_margin_ge_one (interiorNbrCount G x) hn4 dt_sub alpha
        (gamma x) (kappa x) hdt halpha (hgamma x) (hkappa x)
    exact ⟨hmargin, by linarith⟩

/-- **Theorem 9 (`discrete_maximum_principle_lower`)**:
For any strictly diagonally dominant Z-matrix (`a_{x,y} ≥ 0` and `∑_{y ≠ x} a_{x,y} < d_x`)
on a nonempty finite grid `Fin n` (`0 < n`), `(A u)_x ≥ 0` everywhere implies `u_x ≥ 0` everywhere. -/
theorem discrete_maximum_principle_lower {n : ℕ} (hn : 0 < n)
    (d : Fin n → ℝ) (a : Fin n → Fin n → ℝ) (u : Fin n → ℝ)
    (ha : ∀ x y, 0 ≤ a x y)
    (hdom : ∀ x, ∑ y ∈ Finset.univ.erase x, a x y < d x)
    (hAu : ∀ x, 0 ≤ matApply d a u x) :
    ∀ x, 0 ≤ u x := by
  obtain ⟨x₀, _, hx₀_min⟩ :=
    Finset.exists_min_image Finset.univ u ⟨⟨0, hn⟩, Finset.mem_univ _⟩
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
    have hAu_neg : matApply d a u x₀ < 0 := by
      unfold matApply
      linarith
    linarith [hAu x₀]
  intro x
  exact le_trans hx₀_nonneg (hx₀_min x (Finset.mem_univ x))

lemma matApply_sub {n : ℕ} (d : Fin n → ℝ) (a : Fin n → Fin n → ℝ)
    (u v : Fin n → ℝ) (x : Fin n) :
    matApply d a (fun y => u y - v y) x = matApply d a u x - matApply d a v x := by
  unfold matApply
  have hsum :
      ∑ y ∈ Finset.univ.erase x, a x y * (u y - v y) =
        (∑ y ∈ Finset.univ.erase x, a x y * u y) -
          ∑ y ∈ Finset.univ.erase x, a x y * v y := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun y _ => ?_)
    ring
  rw [hsum]
  ring

/-- **Theorem 10 (`discrete_maximum_principle_upper`)**:
Under strict diagonal dominance and `a_{x,y} ≥ 0`, `(A u)_x ≤ (A (C_star · 1))_x` everywhere
implies `u_x ≤ C_star` everywhere. -/
theorem discrete_maximum_principle_upper {n : ℕ} (hn : 0 < n)
    (d : Fin n → ℝ) (a : Fin n → Fin n → ℝ) (u : Fin n → ℝ) (C_star : ℝ)
    (ha : ∀ x y, 0 ≤ a x y)
    (hdom : ∀ x, ∑ y ∈ Finset.univ.erase x, a x y < d x)
    (hAu : ∀ x, matApply d a u x ≤ matApply d a (fun _ => C_star) x) :
    ∀ x, u x ≤ C_star := by
  have hdiff_nonneg : ∀ x, 0 ≤ matApply d a (fun y => C_star - u y) x := by
    intro x
    rw [matApply_sub]
    exact sub_nonneg.mpr (hAu x)
  have hv := discrete_maximum_principle_lower hn d a (fun y => C_star - u y) ha hdom hdiff_nonneg
  intro x
  linarith [hv x]

/-- **Theorem 11 (`patankar_exact_solve_box_invariance`)**:
Exact solution `u` of the interior 2D Patankar linear system `A u = b` (`3 ≤ G`) with
Dirichlet boundary `c_ext ∈ [0, C_star]` and `u_prev ∈ [0, C_star]` satisfies `0 ≤ u x ≤ C_star`. -/
theorem patankar_exact_solve_box_invariance (G : ℕ) (hG : 3 ≤ G) (C_star : ℝ)
    (dt_sub alpha c_ext : ℝ)
    (gamma kappa u_prev u : Fin ((G - 2) * (G - 2)) → ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 < alpha)
    (hgamma : ∀ x, 0 ≤ gamma x) (hkappa : ∀ x, 0 ≤ kappa x)
    (hcext : 0 ≤ c_ext ∧ c_ext ≤ C_star)
    (huprev : ∀ x, 0 ≤ u_prev x ∧ u_prev x ≤ C_star)
    (hsolve : ∀ x,
      matApply (patankarDiag dt_sub alpha gamma kappa) (patankarOffDiag G alpha) u x =
        u_prev x + dt_sub * gamma x * c_ext + (boundaryNbrCount G x : ℝ) * alpha * c_ext) :
    ∀ x, 0 ≤ u x ∧ u x ≤ C_star := by
  have hM : 0 < (G - 2) * (G - 2) := Nat.mul_pos (by omega) (by omega)
  obtain ⟨_, ha, hdom_all⟩ := m_matrix_row_dominance G hG dt_sub alpha gamma kappa hdt halpha hgamma hkappa
  have hdom : ∀ x, ∑ y ∈ Finset.univ.erase x, patankarOffDiag G alpha x y <
      patankarDiag dt_sub alpha gamma kappa x := fun x => (hdom_all x).2
  have hAu_nonneg :
      ∀ x, 0 ≤ matApply (patankarDiag dt_sub alpha gamma kappa) (patankarOffDiag G alpha) u x := by
    intro x
    rw [hsolve x]
    have h1 : 0 ≤ dt_sub * gamma x * c_ext :=
      mul_nonneg (mul_nonneg (le_of_lt hdt) (hgamma x)) hcext.1
    have h2 : 0 ≤ (boundaryNbrCount G x : ℝ) * alpha * c_ext :=
      mul_nonneg (mul_nonneg (Nat.cast_nonneg _) (le_of_lt halpha)) hcext.1
    linarith [(huprev x).1]
  have hAu_upper :
      ∀ x, matApply (patankarDiag dt_sub alpha gamma kappa) (patankarOffDiag G alpha) u x ≤
        matApply (patankarDiag dt_sub alpha gamma kappa) (patankarOffDiag G alpha)
          (fun _ => C_star) x := by
    intro x
    obtain ⟨hn4, hsum⟩ := interior_nbr_count_le_four G hG alpha x
    have hconst :
        matApply (patankarDiag dt_sub alpha gamma kappa) (patankarOffDiag G alpha)
            (fun _ => C_star) x =
          C_star + dt_sub * gamma x * C_star + dt_sub * kappa x * C_star +
            (boundaryNbrCount G x : ℝ) * alpha * C_star := by
      unfold matApply
      have hmul :
          ∑ y ∈ Finset.univ.erase x, patankarOffDiag G alpha x y * C_star =
            (∑ y ∈ Finset.univ.erase x, patankarOffDiag G alpha x y) * C_star := by
        rw [Finset.sum_mul]
      rw [hmul, hsum]
      unfold patankarDiag boundaryNbrCount
      have hcast : ((4 - interiorNbrCount G x : ℕ) : ℝ) = 4 - (interiorNbrCount G x : ℝ) :=
        Nat.cast_sub hn4
      rw [hcast]
      ring
    rw [hsolve x, hconst]
    have hC : 0 ≤ C_star := le_trans hcext.1 hcext.2
    have h1 : dt_sub * gamma x * c_ext ≤ dt_sub * gamma x * C_star :=
      mul_le_mul_of_nonneg_left hcext.2 (mul_nonneg (le_of_lt hdt) (hgamma x))
    have h2 : 0 ≤ dt_sub * kappa x * C_star :=
      mul_nonneg (mul_nonneg (le_of_lt hdt) (hkappa x)) hC
    have h3 : (boundaryNbrCount G x : ℝ) * alpha * c_ext ≤
        (boundaryNbrCount G x : ℝ) * alpha * C_star :=
      mul_le_mul_of_nonneg_left hcext.2 (mul_nonneg (Nat.cast_nonneg _) (le_of_lt halpha))
    linarith [(huprev x).2]
  have hlower := discrete_maximum_principle_lower hM
    (patankarDiag dt_sub alpha gamma kappa) (patankarOffDiag G alpha) u ha hdom hAu_nonneg
  have hupper := discrete_maximum_principle_upper hM
    (patankarDiag dt_sub alpha gamma kappa) (patankarOffDiag G alpha) u C_star ha hdom hAu_upper
  intro x
  exact ⟨hlower x, hupper x⟩

end Group3MMatrixDMP

/-! ## Group 4: 2D Bilinear & 3D Trilinear CIC Properties -/

section Group4CIC

/-- 2D bilinear CIC weights `(a00, a10, a01, a11)` (`pde.py:31-37`). -/
def cicWeights2D (fx fy : ℝ) : ℝ × ℝ × ℝ × ℝ :=
  ((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy)

/-- 3D trilinear CIC weights `(a000, a100, a010, a110, a001, a101, a011, a111)`. -/
def cicWeights3D (fx fy fz : ℝ) : ℝ × ℝ × ℝ × ℝ × ℝ × ℝ × ℝ × ℝ :=
  ((1 - fx) * (1 - fy) * (1 - fz),
   fx * (1 - fy) * (1 - fz),
   (1 - fx) * fy * (1 - fz),
   fx * fy * (1 - fz),
   (1 - fx) * (1 - fy) * fz,
   fx * (1 - fy) * fz,
   (1 - fx) * fy * fz,
   fx * fy * fz)

/-- 2D bilinear CIC gather (`pde.py:46-51`). -/
def cicGather2D (fx fy f00 f10 f01 f11 : ℝ) : ℝ :=
  let (a00, a10, a01, a11) := cicWeights2D fx fy
  a00 * f00 + a10 * f10 + a01 * f01 + a11 * f11

/-- 3D trilinear CIC gather. -/
def cicGather3D (fx fy fz f000 f100 f010 f110 f001 f101 f011 f111 : ℝ) : ℝ :=
  let (a000, a100, a010, a110, a001, a101, a011, a111) := cicWeights3D fx fy fz
  a000 * f000 + a100 * f100 + a010 * f010 + a110 * f110 +
    a001 * f001 + a101 * f101 + a011 * f011 + a111 * f111

/-- 1D linear CIC stencil weight along one axis (`(1 - f)` at `i0`, `f` at `i0 + 1`, else `0`). -/
def axisWeight (G : ℕ) (i0 : Fin G) (f : ℝ) (i : Fin G) : ℝ :=
  if i.val = i0.val then 1 - f
  else if i.val = i0.val + 1 then f
  else 0

/-- 2D bilinear CIC splat depositing `val p / dx^2` across the 4 stencil corners (`pde.py:86-101`). -/
noncomputable def cicSplat2D {N : ℕ} (G : ℕ) (dx : ℝ) (i0 j0 : Fin N → Fin G)
    (fx fy val : Fin N → ℝ) (i j : Fin G) : ℝ :=
  ∑ p : Fin N, (val p / dx ^ 2) * (axisWeight G (i0 p) (fx p) i * axisWeight G (j0 p) (fy p) j)

/-- 3D trilinear CIC splat depositing `val p / dx^3` across the 8 stencil corners. -/
noncomputable def cicSplat3D {N : ℕ} (G : ℕ) (dx : ℝ) (i0 j0 k0 : Fin N → Fin G)
    (fx fy fz val : Fin N → ℝ) (i j k : Fin G) : ℝ :=
  ∑ p : Fin N,
    (val p / dx ^ 3) *
      (axisWeight G (i0 p) (fx p) i * axisWeight G (j0 p) (fy p) j *
        axisWeight G (k0 p) (fz p) k)

/-- **Theorem 12 (`cic_2d_weights_nonneg_and_sum_one`)**:
For `fx, fy ∈ [0, 1]`, all 4 bilinear CIC weights are non-negative and sum to `1`. -/
theorem cic_2d_weights_nonneg_and_sum_one (fx fy : ℝ)
    (hfx : 0 ≤ fx ∧ fx ≤ 1) (hfy : 0 ≤ fy ∧ fy ≤ 1) :
    let (a00, a10, a01, a11) := cicWeights2D fx fy
    0 ≤ a00 ∧ 0 ≤ a10 ∧ 0 ≤ a01 ∧ 0 ≤ a11 ∧ a00 + a10 + a01 + a11 = 1 := by
  unfold cicWeights2D
  dsimp only
  have h1fx : 0 ≤ 1 - fx := sub_nonneg.mpr hfx.2
  have h1fy : 0 ≤ 1 - fy := sub_nonneg.mpr hfy.2
  refine ⟨mul_nonneg h1fx h1fy, mul_nonneg hfx.1 h1fy,
    mul_nonneg h1fx hfy.1, mul_nonneg hfx.1 hfy.1, ?_⟩
  ring

/-- **Theorem 13 (`cic_3d_weights_nonneg_and_sum_one`)**:
For `fx, fy, fz ∈ [0, 1]`, all 8 trilinear CIC weights are non-negative and sum to `1`. -/
theorem cic_3d_weights_nonneg_and_sum_one (fx fy fz : ℝ)
    (hfx : 0 ≤ fx ∧ fx ≤ 1) (hfy : 0 ≤ fy ∧ fy ≤ 1) (hfz : 0 ≤ fz ∧ fz ≤ 1) :
    let (a000, a100, a010, a110, a001, a101, a011, a111) := cicWeights3D fx fy fz
    0 ≤ a000 ∧ 0 ≤ a100 ∧ 0 ≤ a010 ∧ 0 ≤ a110 ∧
      0 ≤ a001 ∧ 0 ≤ a101 ∧ 0 ≤ a011 ∧ 0 ≤ a111 ∧
      a000 + a100 + a010 + a110 + a001 + a101 + a011 + a111 = 1 := by
  unfold cicWeights3D
  dsimp only
  have h1fx : 0 ≤ 1 - fx := sub_nonneg.mpr hfx.2
  have h1fy : 0 ≤ 1 - fy := sub_nonneg.mpr hfy.2
  have h1fz : 0 ≤ 1 - fz := sub_nonneg.mpr hfz.2
  refine ⟨mul_nonneg (mul_nonneg h1fx h1fy) h1fz,
    mul_nonneg (mul_nonneg hfx.1 h1fy) h1fz,
    mul_nonneg (mul_nonneg h1fx hfy.1) h1fz,
    mul_nonneg (mul_nonneg hfx.1 hfy.1) h1fz,
    mul_nonneg (mul_nonneg h1fx h1fy) hfz.1,
    mul_nonneg (mul_nonneg hfx.1 h1fy) hfz.1,
    mul_nonneg (mul_nonneg h1fx hfy.1) hfz.1,
    mul_nonneg (mul_nonneg hfx.1 hfy.1) hfz.1, ?_⟩
  ring

/-- **Theorem 14 (`cic_gather_preserves_box`)**:
2D bilinear CIC gather is a convex combination and preserves `[lo, hi]`. -/
theorem cic_gather_preserves_box (fx fy lo hi f00 f10 f01 f11 : ℝ)
    (hfx : 0 ≤ fx ∧ fx ≤ 1) (hfy : 0 ≤ fy ∧ fy ≤ 1)
    (hf00 : lo ≤ f00 ∧ f00 ≤ hi)
    (hf10 : lo ≤ f10 ∧ f10 ≤ hi)
    (hf01 : lo ≤ f01 ∧ f01 ≤ hi)
    (hf11 : lo ≤ f11 ∧ f11 ≤ hi) :
    lo ≤ cicGather2D fx fy f00 f10 f01 f11 ∧ cicGather2D fx fy f00 f10 f01 f11 ≤ hi := by
  obtain ⟨ha00, ha10, ha01, ha11, hsum⟩ := cic_2d_weights_nonneg_and_sum_one fx fy hfx hfy
  unfold cicGather2D cicWeights2D
  dsimp only at ha00 ha10 ha01 ha11 hsum ⊢
  constructor
  · have hlo :
        (1 - fx) * (1 - fy) * lo + fx * (1 - fy) * lo +
          (1 - fx) * fy * lo + fx * fy * lo ≤
        (1 - fx) * (1 - fy) * f00 + fx * (1 - fy) * f10 +
          (1 - fx) * fy * f01 + fx * fy * f11 := by
      nlinarith [mul_le_mul_of_nonneg_left hf00.1 ha00,
        mul_le_mul_of_nonneg_left hf10.1 ha10,
        mul_le_mul_of_nonneg_left hf01.1 ha01,
        mul_le_mul_of_nonneg_left hf11.1 ha11]
    have hlo_eq :
        (1 - fx) * (1 - fy) * lo + fx * (1 - fy) * lo +
          (1 - fx) * fy * lo + fx * fy * lo = lo := by
      calc
        (1 - fx) * (1 - fy) * lo + fx * (1 - fy) * lo +
            (1 - fx) * fy * lo + fx * fy * lo
          = ((1 - fx) * (1 - fy) + fx * (1 - fy) + (1 - fx) * fy + fx * fy) * lo := by ring
        _ = 1 * lo := by rw [hsum]
        _ = lo := one_mul lo
    linarith
  · have hhi :
        (1 - fx) * (1 - fy) * f00 + fx * (1 - fy) * f10 +
          (1 - fx) * fy * f01 + fx * fy * f11 ≤
        (1 - fx) * (1 - fy) * hi + fx * (1 - fy) * hi +
          (1 - fx) * fy * hi + fx * fy * hi := by
      nlinarith [mul_le_mul_of_nonneg_left hf00.2 ha00,
        mul_le_mul_of_nonneg_left hf10.2 ha10,
        mul_le_mul_of_nonneg_left hf01.2 ha01,
        mul_le_mul_of_nonneg_left hf11.2 ha11]
    have hhi_eq :
        (1 - fx) * (1 - fy) * hi + fx * (1 - fy) * hi +
          (1 - fx) * fy * hi + fx * fy * hi = hi := by
      calc
        (1 - fx) * (1 - fy) * hi + fx * (1 - fy) * hi +
            (1 - fx) * fy * hi + fx * fy * hi
          = ((1 - fx) * (1 - fy) + fx * (1 - fy) + (1 - fx) * fy + fx * fy) * hi := by ring
        _ = 1 * hi := by rw [hsum]
        _ = hi := one_mul hi
    linarith

/-- **Theorem 15 (`cic_gather_3d_preserves_box`)**:
3D trilinear CIC gather is a convex combination and preserves `[lo, hi]`. -/
theorem cic_gather_3d_preserves_box
    (fx fy fz lo hi f000 f100 f010 f110 f001 f101 f011 f111 : ℝ)
    (hfx : 0 ≤ fx ∧ fx ≤ 1) (hfy : 0 ≤ fy ∧ fy ≤ 1) (hfz : 0 ≤ fz ∧ fz ≤ 1)
    (hf000 : lo ≤ f000 ∧ f000 ≤ hi) (hf100 : lo ≤ f100 ∧ f100 ≤ hi)
    (hf010 : lo ≤ f010 ∧ f010 ≤ hi) (hf110 : lo ≤ f110 ∧ f110 ≤ hi)
    (hf001 : lo ≤ f001 ∧ f001 ≤ hi) (hf101 : lo ≤ f101 ∧ f101 ≤ hi)
    (hf011 : lo ≤ f011 ∧ f011 ≤ hi) (hf111 : lo ≤ f111 ∧ f111 ≤ hi) :
    lo ≤ cicGather3D fx fy fz f000 f100 f010 f110 f001 f101 f011 f111 ∧
      cicGather3D fx fy fz f000 f100 f010 f110 f001 f101 f011 f111 ≤ hi := by
  obtain ⟨ha000, ha100, ha010, ha110, ha001, ha101, ha011, ha111, hsum⟩ :=
    cic_3d_weights_nonneg_and_sum_one fx fy fz hfx hfy hfz
  unfold cicGather3D cicWeights3D
  dsimp only at ha000 ha100 ha010 ha110 ha001 ha101 ha011 ha111 hsum ⊢
  constructor
  · have hlo :=
      add_le_add
        (add_le_add
          (add_le_add (mul_le_mul_of_nonneg_left hf000.1 ha000)
            (mul_le_mul_of_nonneg_left hf100.1 ha100))
          (add_le_add (mul_le_mul_of_nonneg_left hf010.1 ha010)
            (mul_le_mul_of_nonneg_left hf110.1 ha110)))
        (add_le_add
          (add_le_add (mul_le_mul_of_nonneg_left hf001.1 ha001)
            (mul_le_mul_of_nonneg_left hf101.1 ha101))
          (add_le_add (mul_le_mul_of_nonneg_left hf011.1 ha011)
            (mul_le_mul_of_nonneg_left hf111.1 ha111)))
    have hlo_eq :
        (1 - fx) * (1 - fy) * (1 - fz) * lo + fx * (1 - fy) * (1 - fz) * lo +
          (1 - fx) * fy * (1 - fz) * lo + fx * fy * (1 - fz) * lo +
          (1 - fx) * (1 - fy) * fz * lo + fx * (1 - fy) * fz * lo +
          (1 - fx) * fy * fz * lo + fx * fy * fz * lo = lo := by
      calc
        (1 - fx) * (1 - fy) * (1 - fz) * lo + fx * (1 - fy) * (1 - fz) * lo +
            (1 - fx) * fy * (1 - fz) * lo + fx * fy * (1 - fz) * lo +
            (1 - fx) * (1 - fy) * fz * lo + fx * (1 - fy) * fz * lo +
            (1 - fx) * fy * fz * lo + fx * fy * fz * lo
          = ((1 - fx) * (1 - fy) * (1 - fz) + fx * (1 - fy) * (1 - fz) +
              (1 - fx) * fy * (1 - fz) + fx * fy * (1 - fz) +
              (1 - fx) * (1 - fy) * fz + fx * (1 - fy) * fz +
              (1 - fx) * fy * fz + fx * fy * fz) * lo := by ring
        _ = 1 * lo := by rw [hsum]
        _ = lo := one_mul lo
    linarith
  · have hhi :=
      add_le_add
        (add_le_add
          (add_le_add (mul_le_mul_of_nonneg_left hf000.2 ha000)
            (mul_le_mul_of_nonneg_left hf100.2 ha100))
          (add_le_add (mul_le_mul_of_nonneg_left hf010.2 ha010)
            (mul_le_mul_of_nonneg_left hf110.2 ha110)))
        (add_le_add
          (add_le_add (mul_le_mul_of_nonneg_left hf001.2 ha001)
            (mul_le_mul_of_nonneg_left hf101.2 ha101))
          (add_le_add (mul_le_mul_of_nonneg_left hf011.2 ha011)
            (mul_le_mul_of_nonneg_left hf111.2 ha111)))
    have hhi_eq :
        (1 - fx) * (1 - fy) * (1 - fz) * hi + fx * (1 - fy) * (1 - fz) * hi +
          (1 - fx) * fy * (1 - fz) * hi + fx * fy * (1 - fz) * hi +
          (1 - fx) * (1 - fy) * fz * hi + fx * (1 - fy) * fz * hi +
          (1 - fx) * fy * fz * hi + fx * fy * fz * hi = hi := by
      calc
        (1 - fx) * (1 - fy) * (1 - fz) * hi + fx * (1 - fy) * (1 - fz) * hi +
            (1 - fx) * fy * (1 - fz) * hi + fx * fy * (1 - fz) * hi +
            (1 - fx) * (1 - fy) * fz * hi + fx * (1 - fy) * fz * hi +
            (1 - fx) * fy * fz * hi + fx * fy * fz * hi
          = ((1 - fx) * (1 - fy) * (1 - fz) + fx * (1 - fy) * (1 - fz) +
              (1 - fx) * fy * (1 - fz) + fx * fy * (1 - fz) +
              (1 - fx) * (1 - fy) * fz + fx * (1 - fy) * fz +
              (1 - fx) * fy * fz + fx * fy * fz) * hi := by ring
        _ = 1 * hi := by rw [hsum]
        _ = hi := one_mul hi
    linarith

private lemma sum_axisWeight_eq_one {G : ℕ} (i0 : Fin G) (hi0 : i0.val + 1 < G) (f : ℝ) :
    ∑ i : Fin G, axisWeight G i0 f i = 1 := by
  let i1 : Fin G := ⟨i0.val + 1, hi0⟩
  have hne01 : i0 ≠ i1 := by
    intro h
    have hv := congrArg Fin.val h
    simp [i1] at hv
  have hsplit : ∀ i : Fin G,
      axisWeight G i0 f i = (if i = i0 then 1 - f else 0) + (if i = i1 then f else 0) := by
    intro i
    unfold axisWeight
    by_cases h0 : i = i0
    · simp only [h0, hne01, ↓reduceIte, add_zero]
    · have h0v : i.val ≠ i0.val := fun h => h0 (Fin.ext h)
      by_cases h1 : i = i1
      · subst h1
        have h1v0 : i1.val ≠ i0.val := by simp [i1]
        simp only [h1v0, hne01.symm, ↓reduceIte, zero_add]
        dsimp only [i1]
        simp only [↓reduceIte]
      · have h1v : i.val ≠ i0.val + 1 := fun h => h1 (Fin.ext h)
        simp only [h0v, h0, h1v, h1, ↓reduceIte, add_zero]
  simp_rw [hsplit, Finset.sum_add_distrib]
  simp

/-- **Theorem 16 (`cic_splat_mass_conservation`)**:
Exact areal mass conservation of 2D bilinear CIC splat (`∑_{i,j} cicSplat2D * dx^2 = ∑_p val_p`). -/
theorem cic_splat_mass_conservation {N : ℕ} (G : ℕ) (dx : ℝ) (hdx : dx ≠ 0)
    (i0 j0 : Fin N → Fin G)
    (hi0 : ∀ p, (i0 p).val + 1 < G) (hj0 : ∀ p, (j0 p).val + 1 < G)
    (fx fy val : Fin N → ℝ) :
    (∑ i : Fin G, ∑ j : Fin G, cicSplat2D G dx i0 j0 fx fy val i j) * dx ^ 2 =
      ∑ p : Fin N, val p := by
  unfold cicSplat2D
  have hswap :
      (∑ i : Fin G, ∑ j : Fin G, ∑ p : Fin N,
        (val p / dx ^ 2) * (axisWeight G (i0 p) (fx p) i * axisWeight G (j0 p) (fy p) j)) =
      ∑ p : Fin N,
        (val p / dx ^ 2) *
          ((∑ i : Fin G, axisWeight G (i0 p) (fx p) i) *
            (∑ j : Fin G, axisWeight G (j0 p) (fy p) j)) := by
    calc
      (∑ i : Fin G, ∑ j : Fin G, ∑ p : Fin N,
          (val p / dx ^ 2) * (axisWeight G (i0 p) (fx p) i * axisWeight G (j0 p) (fy p) j))
        = ∑ i : Fin G, ∑ p : Fin N, ∑ j : Fin G,
            (val p / dx ^ 2) * (axisWeight G (i0 p) (fx p) i * axisWeight G (j0 p) (fy p) j) := by
          refine Finset.sum_congr rfl (fun i _ => Finset.sum_comm)
      _ = ∑ p : Fin N, ∑ i : Fin G, ∑ j : Fin G,
            (val p / dx ^ 2) * (axisWeight G (i0 p) (fx p) i * axisWeight G (j0 p) (fy p) j) :=
          Finset.sum_comm
      _ = ∑ p : Fin N, (val p / dx ^ 2) *
            ((∑ i : Fin G, axisWeight G (i0 p) (fx p) i) *
              (∑ j : Fin G, axisWeight G (j0 p) (fy p) j)) := by
          refine Finset.sum_congr rfl (fun p _ => ?_)
          have h1 : ∀ i : Fin G,
              (∑ j : Fin G, (val p / dx ^ 2) *
                (axisWeight G (i0 p) (fx p) i * axisWeight G (j0 p) (fy p) j)) =
              ((val p / dx ^ 2) * axisWeight G (i0 p) (fx p) i) *
                (∑ j : Fin G, axisWeight G (j0 p) (fy p) j) := by
            intro i
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl (fun j _ => ?_)
            ring
          simp_rw [h1, ← Finset.sum_mul, ← Finset.mul_sum]
          ring
  rw [hswap]
  have hunit : ∀ p : Fin N,
      (val p / dx ^ 2) *
        ((∑ i : Fin G, axisWeight G (i0 p) (fx p) i) *
          (∑ j : Fin G, axisWeight G (j0 p) (fy p) j)) = val p / dx ^ 2 := by
    intro p
    rw [sum_axisWeight_eq_one (i0 p) (hi0 p) (fx p),
      sum_axisWeight_eq_one (j0 p) (hj0 p) (fy p)]
    ring
  simp_rw [hunit, Finset.sum_mul]
  refine Finset.sum_congr rfl (fun p _ => ?_)
  have hdx2 : dx ^ 2 ≠ 0 := pow_ne_zero 2 hdx
  exact div_mul_cancel₀ (val p) hdx2

/-- **Theorem 17 (`cic_splat_3d_mass_conservation`)**:
Exact volumetric mass conservation of 3D trilinear CIC splat
(`∑_{i,j,k} cicSplat3D * dx^3 = ∑_p val_p`). -/
theorem cic_splat_3d_mass_conservation {N : ℕ} (G : ℕ) (dx : ℝ) (hdx : dx ≠ 0)
    (i0 j0 k0 : Fin N → Fin G)
    (hi0 : ∀ p, (i0 p).val + 1 < G)
    (hj0 : ∀ p, (j0 p).val + 1 < G)
    (hk0 : ∀ p, (k0 p).val + 1 < G)
    (fx fy fz val : Fin N → ℝ) :
    (∑ i : Fin G, ∑ j : Fin G, ∑ k : Fin G,
        cicSplat3D G dx i0 j0 k0 fx fy fz val i j k) * dx ^ 3 =
      ∑ p : Fin N, val p := by
  unfold cicSplat3D
  have hswap :
      (∑ i : Fin G, ∑ j : Fin G, ∑ k : Fin G, ∑ p : Fin N,
        (val p / dx ^ 3) *
          (axisWeight G (i0 p) (fx p) i * axisWeight G (j0 p) (fy p) j *
            axisWeight G (k0 p) (fz p) k)) =
      ∑ p : Fin N,
        (val p / dx ^ 3) *
          ((∑ i : Fin G, axisWeight G (i0 p) (fx p) i) *
            (∑ j : Fin G, axisWeight G (j0 p) (fy p) j) *
            (∑ k : Fin G, axisWeight G (k0 p) (fz p) k)) := by
    calc
      (∑ i : Fin G, ∑ j : Fin G, ∑ k : Fin G, ∑ p : Fin N,
          (val p / dx ^ 3) *
            (axisWeight G (i0 p) (fx p) i * axisWeight G (j0 p) (fy p) j *
              axisWeight G (k0 p) (fz p) k))
        = ∑ i : Fin G, ∑ j : Fin G, ∑ p : Fin N, ∑ k : Fin G,
            (val p / dx ^ 3) *
              (axisWeight G (i0 p) (fx p) i * axisWeight G (j0 p) (fy p) j *
                axisWeight G (k0 p) (fz p) k) := by
          refine Finset.sum_congr rfl (fun i _ =>
            Finset.sum_congr rfl (fun j _ => Finset.sum_comm))
      _ = ∑ i : Fin G, ∑ p : Fin N, ∑ j : Fin G, ∑ k : Fin G,
            (val p / dx ^ 3) *
              (axisWeight G (i0 p) (fx p) i * axisWeight G (j0 p) (fy p) j *
                axisWeight G (k0 p) (fz p) k) := by
          refine Finset.sum_congr rfl (fun i _ => Finset.sum_comm)
      _ = ∑ p : Fin N, ∑ i : Fin G, ∑ j : Fin G, ∑ k : Fin G,
            (val p / dx ^ 3) *
              (axisWeight G (i0 p) (fx p) i * axisWeight G (j0 p) (fy p) j *
                axisWeight G (k0 p) (fz p) k) :=
          Finset.sum_comm
      _ = ∑ p : Fin N,
            (val p / dx ^ 3) *
              ((∑ i : Fin G, axisWeight G (i0 p) (fx p) i) *
                (∑ j : Fin G, axisWeight G (j0 p) (fy p) j) *
                (∑ k : Fin G, axisWeight G (k0 p) (fz p) k)) := by
          refine Finset.sum_congr rfl (fun p _ => ?_)
          have h1 : ∀ i j : Fin G,
              (∑ k : Fin G, (val p / dx ^ 3) *
                (axisWeight G (i0 p) (fx p) i * axisWeight G (j0 p) (fy p) j *
                  axisWeight G (k0 p) (fz p) k)) =
              ((val p / dx ^ 3) * (axisWeight G (i0 p) (fx p) i * axisWeight G (j0 p) (fy p) j)) *
                (∑ k : Fin G, axisWeight G (k0 p) (fz p) k) := by
            intro i j
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl (fun k _ => ?_)
            ring
          have h2 : ∀ i : Fin G,
              (∑ j : Fin G, ((val p / dx ^ 3) *
                (axisWeight G (i0 p) (fx p) i * axisWeight G (j0 p) (fy p) j)) *
                  (∑ k : Fin G, axisWeight G (k0 p) (fz p) k)) =
              ((val p / dx ^ 3) * axisWeight G (i0 p) (fx p) i) *
                (∑ j : Fin G, axisWeight G (j0 p) (fy p) j) *
                  (∑ k : Fin G, axisWeight G (k0 p) (fz p) k) := by
            intro i
            rw [← Finset.sum_mul]
            congr 1
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl (fun j _ => ?_)
            ring
          simp_rw [h1, h2, ← Finset.sum_mul, ← Finset.mul_sum]
          ring
  rw [hswap]
  have hunit : ∀ p : Fin N,
      (val p / dx ^ 3) *
        ((∑ i : Fin G, axisWeight G (i0 p) (fx p) i) *
          (∑ j : Fin G, axisWeight G (j0 p) (fy p) j) *
          (∑ k : Fin G, axisWeight G (k0 p) (fz p) k)) = val p / dx ^ 3 := by
    intro p
    rw [sum_axisWeight_eq_one (i0 p) (hi0 p) (fx p),
      sum_axisWeight_eq_one (j0 p) (hj0 p) (fy p),
      sum_axisWeight_eq_one (k0 p) (hk0 p) (fz p)]
    ring
  simp_rw [hunit, Finset.sum_mul]
  refine Finset.sum_congr rfl (fun p _ => ?_)
  have hdx3 : dx ^ 3 ≠ 0 := pow_ne_zero 3 hdx
  exact div_mul_cancel₀ (val p) hdx3

end Group4CIC

/-! ## Group 5: Explicit Euler CFL Breakdown Counterexample -/

section Group5ExplicitEulerCFL

/-- Explicit Euler 2D stencil update (Track 3 Theorem 1.1 Step 3). -/
def explicitEulerUpdate2D (c_ij c_ext s1 s2 s3 s4 dt_sub alpha gamma kappa : ℝ) : ℝ :=
  (1 - 4 * alpha - dt_sub * (gamma + kappa)) * c_ij +
    alpha * (s1 + s2 + s3 + s4) + dt_sub * gamma * c_ext

/-- **Theorem 18 (`explicit_euler_cfl_violation_negative`)**:
Whenever `4 * alpha + dt_sub * (gamma + kappa) > 1` and `c_ij > 0`, Explicit Euler produces
strictly negative concentration (`< 0`) from non-negative inputs `(c_ij, 0, 0, 0, 0, 0)`. -/
theorem explicit_euler_cfl_violation_negative
    (c_ij dt_sub alpha gamma kappa : ℝ)
    (hc : 0 < c_ij)
    (hcfl : 1 < 4 * alpha + dt_sub * (gamma + kappa)) :
    explicitEulerUpdate2D c_ij 0 0 0 0 0 dt_sub alpha gamma kappa < 0 := by
  unfold explicitEulerUpdate2D
  have hcoeff : 1 - 4 * alpha - dt_sub * (gamma + kappa) < 0 := by linarith
  have hprod : (1 - 4 * alpha - dt_sub * (gamma + kappa)) * c_ij < 0 :=
    mul_neg_of_neg_of_pos hcoeff hc
  linarith

/-- **Theorem 19 (`explicit_euler_simconfig_default_negative`)**:
Explicit verification at both `alpha = 1.55` (`155 / 100`) and exact `SimConfig` default
`alpha = (1/40) * (1/16) / (2/63)^2 = 3969 / 2560 > 155 / 100`: for any `gamma ≥ 0`, `kappa ≥ 0`,
and `c_ij > 0`, Explicit Euler violates positivity (`< 0`). -/
theorem explicit_euler_simconfig_default_negative
    (c_ij gamma kappa : ℝ)
    (hc : 0 < c_ij) (hgamma : 0 ≤ gamma) (hkappa : 0 ≤ kappa) :
    ((155 : ℝ) / 100 < ((1 : ℝ) / 40) * ((1 : ℝ) / 16) / ((2 : ℝ) / 63) ^ 2) ∧
      explicitEulerUpdate2D c_ij 0 0 0 0 0 ((1 : ℝ) / 16) ((155 : ℝ) / 100) gamma kappa < 0 ∧
      explicitEulerUpdate2D c_ij 0 0 0 0 0 ((1 : ℝ) / 16)
        (((1 : ℝ) / 40) * ((1 : ℝ) / 16) / ((2 : ℝ) / 63) ^ 2) gamma kappa < 0 := by
  have halpha_lt :
      (155 : ℝ) / 100 < ((1 : ℝ) / 40) * ((1 : ℝ) / 16) / ((2 : ℝ) / 63) ^ 2 := by
    norm_num
  have hdt_gk : 0 ≤ ((1 : ℝ) / 16) * (gamma + kappa) := by positivity
  have hcfl1 : 1 < 4 * ((155 : ℝ) / 100) + ((1 : ℝ) / 16) * (gamma + kappa) := by linarith
  have hcfl2 :
      1 < 4 * (((1 : ℝ) / 40) * ((1 : ℝ) / 16) / ((2 : ℝ) / 63) ^ 2) +
        ((1 : ℝ) / 16) * (gamma + kappa) := by
    linarith
  exact ⟨halpha_lt,
    explicit_euler_cfl_violation_negative c_ij ((1 : ℝ) / 16) ((155 : ℝ) / 100) gamma kappa hc hcfl1,
    explicit_euler_cfl_violation_negative c_ij ((1 : ℝ) / 16)
      (((1 : ℝ) / 40) * ((1 : ℝ) / 16) / ((2 : ℝ) / 63) ^ 2) gamma kappa hc hcfl2⟩

end Group5ExplicitEulerCFL

/-! ## Group 6: Negative `V_max` Breaks Upper-Bound Invariance -/

section Group6NegativeVmax

/-- Patankar-IMEX 2D node update with explicit positive source `s_minus` (`pde.py:229-230`). -/
noncomputable def patankarUpdate2DWithSource
    (c_m c_ext s1 s2 s3 s4 dt_sub alpha gamma kappa s_minus : ℝ) : ℝ :=
  (c_m + dt_sub * (gamma * c_ext + s_minus) + alpha * (s1 + s2 + s3 + s4)) /
    (1 + dt_sub * (gamma + kappa) + 4 * alpha)

/-- Positive-part Michaelis-Menten uptake rate `max V_max 0` (`pde.py:218`). -/
def vPos (V_max : ℝ) : ℝ := max V_max 0

/-- Negative-part unphysical nutrient synthesis rate `max (-V_max) 0` (`pde.py:219`). -/
def vNeg (V_max : ℝ) : ℝ := max (-V_max) 0

/-- Implicit sink coefficient node term (`pde.py:222`). -/
noncomputable def kappaNode (weight w V_max c_cell K_m dx : ℝ) : ℝ :=
  weight * (w * (vPos V_max / (K_m + c_cell))) / dx ^ 2

/-- Clamped explicit source node term (`pde.py:223-227`). -/
noncomputable def sMinusNode (weight w V_max c_cell K_m dx : ℝ) : ℝ :=
  min (weight * (w * (vNeg V_max * c_cell / (K_m + c_cell))) / dx ^ 2) 20

/-- **Theorem 20 (`s_minus_pos_and_kappa_zero_of_neg_vmax`)**:
Whenever `V_max < 0` with `w, c_cell, K_m, weight, dx > 0`, the implicit sink collapses to
`kappaNode = 0` while the explicit source becomes strictly positive (`0 < sMinusNode`). -/
theorem s_minus_pos_and_kappa_zero_of_neg_vmax
    (weight w V_max c_cell K_m dx : ℝ)
    (hV : V_max < 0)
    (hw : 0 < w) (hc : 0 < c_cell) (hK : 0 < K_m) (hwt : 0 < weight) (hdx : 0 < dx) :
    vPos V_max = 0 ∧
      kappaNode weight w V_max c_cell K_m dx = 0 ∧
      0 < sMinusNode weight w V_max c_cell K_m dx := by
  have hvpos : vPos V_max = 0 := by
    unfold vPos
    exact max_eq_right (le_of_lt hV)
  have hkappa : kappaNode weight w V_max c_cell K_m dx = 0 := by
    unfold kappaNode
    rw [hvpos]
    ring
  have hvneg : 0 < vNeg V_max := by
    unfold vNeg
    have hneg : 0 < -V_max := neg_pos.mpr hV
    exact lt_of_lt_of_le hneg (le_max_left _ _)
  have hsminus : 0 < sMinusNode weight w V_max c_cell K_m dx := by
    unfold sMinusNode
    have hKm_c : 0 < K_m + c_cell := add_pos hK hc
    have hdx2 : 0 < dx ^ 2 := sq_pos_of_pos hdx
    have hraw : 0 < weight * (w * (vNeg V_max * c_cell / (K_m + c_cell))) / dx ^ 2 := by
      positivity
    exact lt_min hraw (by norm_num)
  exact ⟨hvpos, hkappa, hsminus⟩

/-- General upper-bound violation criterion: whenever `s_minus > kappa * C_star`, uniform `C_star`
strictly increases past `C_star` in a single Patankar-IMEX update. -/
theorem patankar_source_breaks_upper_bound
    (C_star dt_sub alpha gamma kappa s_minus : ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 ≤ alpha) (hgamma : 0 ≤ gamma) (hkappa : 0 ≤ kappa)
    (hsrc : kappa * C_star < s_minus) :
    C_star < patankarUpdate2DWithSource C_star C_star C_star C_star C_star C_star
      dt_sub alpha gamma kappa s_minus := by
  unfold patankarUpdate2DWithSource
  have hden : 0 < 1 + dt_sub * (gamma + kappa) + 4 * alpha := by
    have h1 : 0 ≤ dt_sub * (gamma + kappa) := mul_nonneg (le_of_lt hdt) (add_nonneg hgamma hkappa)
    linarith
  rw [lt_div_iff₀ hden]
  have hgap : 0 < dt_sub * (s_minus - kappa * C_star) := mul_pos hdt (sub_pos.mpr hsrc)
  linarith

/-- **Theorem 21 (`negative_vmax_breaks_upper_bound`)**:
At `kappa = 0` and `s_minus > 0` (induced by `V_max < 0` via `s_minus_pos_and_kappa_zero_of_neg_vmax`),
starting from uniform `C_star` strictly breaks upper-bound invariance (`C_star < c^new`). -/
theorem negative_vmax_breaks_upper_bound
    (C_star dt_sub alpha gamma s_minus : ℝ)
    (hdt : 0 < dt_sub) (halpha : 0 ≤ alpha) (hgamma : 0 ≤ gamma) (hs : 0 < s_minus) :
    C_star < patankarUpdate2DWithSource C_star C_star C_star C_star C_star C_star
      dt_sub alpha gamma 0 s_minus := by
  exact patankar_source_breaks_upper_bound C_star dt_sub alpha gamma 0 s_minus
    hdt halpha hgamma le_rfl (by simpa using hs)

end Group6NegativeVmax

/-! ## Kernel Axiom Audit (All 21 Required Theorems) -/

#print axioms patankar_2d_node_box_invariance
#print axioms patankar_3d_node_box_invariance
#print axioms patankar_drug_box_invariance
#print axioms rb_gs_sweep_box_invariance
#print axioms patankar_multistep_box_invariance
#print axioms patankar_drug_multistep_box_invariance
#print axioms interior_nbr_count_le_four
#print axioms m_matrix_row_dominance
#print axioms discrete_maximum_principle_lower
#print axioms discrete_maximum_principle_upper
#print axioms patankar_exact_solve_box_invariance
#print axioms cic_2d_weights_nonneg_and_sum_one
#print axioms cic_3d_weights_nonneg_and_sum_one
#print axioms cic_gather_preserves_box
#print axioms cic_gather_3d_preserves_box
#print axioms cic_splat_mass_conservation
#print axioms cic_splat_3d_mass_conservation
#print axioms explicit_euler_cfl_violation_negative
#print axioms explicit_euler_simconfig_default_negative
#print axioms s_minus_pos_and_kappa_zero_of_neg_vmax
#print axioms negative_vmax_breaks_upper_bound

end TANTissue.PDESolver
