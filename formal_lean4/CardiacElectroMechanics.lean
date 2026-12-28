import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Data.Fintype.Basic
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Fin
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
# Module 12: Multi-Scale Cardiac Electro-Mechanics (`TANTissue.CardiacElectroMechanics`)

Formalizes the mathematical foundations of Phase 3b (`research_phase3_cardiac_bocf/`):

1. **Theorem 1 (`rush_larsen_gate_unit_interval_invariance`)**:
   Unconditional single-step and multi-step `[0, 1]` unit-interval invariance and exact
   exponential contraction `|g^{n+1} - g_inf| = exp(-dt/tau) |g^n - g_inf| < |g^n - g_inf|`
   for Rush-Larsen gating integration across all `dt > 0, tau > 0`.
2. **Theorem 2 (`explicit_euler_gate_breaks_unit_interval`)**:
   Explicit counterexamples showing explicit Euler gating exits `[0, 1]` whenever `dt > tau > 0`
   (e.g. `g = 1, g_inf = 0, dt = 2 * tau -> g^{n+1} = -1 < 0`).
3. **Theorem 3 (`symmetric_csr_laplacian_conservation_and_dissipation`)**:
   Exact discrete charge/current conservation `sum_i (L u)_i = 0`, exact Dirichlet energy
   identity `sum_i u_i (L u)_i = -(1/2) sum_{i,j} W_{ij} (u_i - u_j)^2`, and non-positive
   dissipation `<= 0` for any finite symmetric nonnegative myofibril graph Laplacian.
4. **Theorem 4 (`anisotropic_conduction_velocity_sqrt_ratio`)**:
   Exact conduction velocity ratio `CV_par / CV_perp = sqrt(D_par / D_perp)`, strict
   anisotropy `> 1` for `D_par > D_perp`, and exact `2x` ratio for ventricular `4 : 1`
   diffusivity (`D_par = 0.0016`, `D_perp = 0.0004`).
5. **Theorem 5 (`cardiac_16brick_l2_residency_and_traffic_reduction`)**:
   Exact arithmetic accounting for `N = 1,000,000` cardiac cells
   (`208 B/cell = 192 B CSR + 16 B 4V`), proving untiled `208 MB` overflows A100 (`40 MB`) and
   RTX 4090 (`72 MB`) L2 caches, `16`-brick `13 MB/brick` fits strictly inside both L2 caches,
   and `16`-brick burst tiling achieves an exact `2,000x` DRAM traffic reduction
   (`8,320,000 MB / 4,160 MB = 2,000`).
6. **Theorem 6 (`cardiac_tan_cell_exact_params_709`)**:
   Exact parameter accounting (`6 + 68 + 24 + 415 + 196 = 709 <= 750 < 2000`) matching
   `CardiacTANCell`, FP32 footprint `2,836 B < 3,072 B < 131,072 B` (`< 2.2%` of 128 KB SMEM),
   and strict `O(1)`-in-`W` invariance across all window lengths `W`.
-/

namespace TANTissue.CardiacElectroMechanics

open scoped BigOperators

/-! ## Section 1: 4V BOCF Rush-Larsen Gating vs. Explicit Euler Instability -/

section RushLarsenGating

/-- Exact Rush-Larsen exponential gating update
`g^{n+1} = g_inf + (g - g_inf) * exp(-(dt / tau))`. -/
noncomputable def rushLarsenStep (g g_inf dt tau : ℝ) : ℝ :=
  g_inf + (g - g_inf) * Real.exp (-(dt / tau))

/-- Multi-step Rush-Larsen trajectory on `ℕ` with time-varying `(g_inf n, dt n, tau n)`. -/
noncomputable def rushLarsenTraj (g0 : ℝ) (g_inf dt tau : ℕ → ℝ) : ℕ → ℝ
  | 0 => g0
  | n + 1 => rushLarsenStep (rushLarsenTraj g0 g_inf dt tau n) (g_inf n) (dt n) (tau n)

/-- Explicit Euler gating update `g + (dt / tau) * (g_inf - g)`. -/
noncomputable def explicitEulerGateStep (g g_inf dt tau : ℝ) : ℝ :=
  g + (dt / tau) * (g_inf - g)

private lemma rushLarsenStep_convex (g g_inf dt tau : ℝ) :
    rushLarsenStep g g_inf dt tau =
      (1 - Real.exp (-(dt / tau))) * g_inf + Real.exp (-(dt / tau)) * g := by
  unfold rushLarsenStep
  ring

/-- **Theorem 1 (`rush_larsen_gate_unit_interval_invariance`)**:
1. Single-step unconditional `[0, 1]` invariance for all
   `dt > 0, tau > 0, g ∈ [0, 1], g_inf ∈ [0, 1]`.
2. Multi-step `[0, 1]` trajectory invariance for all `n : ℕ` under time-varying
   `(g_inf n, dt n, tau n)`.
3. Exact exponential contraction identity `|g^{n+1} - g_inf| = exp(-(dt / tau)) * |g - g_inf|`
   and strict contraction `< |g - g_inf|` whenever `g ≠ g_inf`. -/
theorem rush_larsen_gate_unit_interval_invariance :
    (∀ (g g_inf dt tau : ℝ),
      0 < dt → 0 < tau →
      0 ≤ g → g ≤ 1 →
      0 ≤ g_inf → g_inf ≤ 1 →
      0 ≤ rushLarsenStep g g_inf dt tau ∧ rushLarsenStep g g_inf dt tau ≤ 1) ∧
    (∀ (g0 : ℝ) (g_inf dt tau : ℕ → ℝ),
      0 ≤ g0 → g0 ≤ 1 →
      (∀ n : ℕ, 0 < dt n) →
      (∀ n : ℕ, 0 < tau n) →
      (∀ n : ℕ, 0 ≤ g_inf n ∧ g_inf n ≤ 1) →
      ∀ n : ℕ, 0 ≤ rushLarsenTraj g0 g_inf dt tau n ∧
        rushLarsenTraj g0 g_inf dt tau n ≤ 1) ∧
    (∀ (g g_inf dt tau : ℝ),
      0 < dt → 0 < tau →
      |rushLarsenStep g g_inf dt tau - g_inf| = Real.exp (-(dt / tau)) * |g - g_inf| ∧
      (g ≠ g_inf → |rushLarsenStep g g_inf dt tau - g_inf| < |g - g_inf|)) := by
  have hsingle : ∀ (g g_inf dt tau : ℝ),
      0 < dt → 0 < tau →
      0 ≤ g → g ≤ 1 →
      0 ≤ g_inf → g_inf ≤ 1 →
      0 ≤ rushLarsenStep g g_inf dt tau ∧ rushLarsenStep g g_inf dt tau ≤ 1 := by
    intro g g_inf dt tau hdt htau hg0 hg1 hinf0 hinf1
    set r : ℝ := Real.exp (-(dt / tau))
    have hneg : -(dt / tau) < 0 := neg_lt_zero.mpr (div_pos hdt htau)
    have hr_pos : 0 < r := Real.exp_pos (-(dt / tau))
    have hr_lt1 : r < 1 := Real.exp_lt_one_iff.mpr hneg
    have h1r_nonneg : 0 ≤ 1 - r := by linarith
    rw [rushLarsenStep_convex]
    constructor
    · exact add_nonneg (mul_nonneg h1r_nonneg hinf0) (mul_nonneg hr_pos.le hg0)
    · calc
        (1 - r) * g_inf + r * g ≤ (1 - r) * 1 + r * 1 := by
          gcongr
        _ = 1 := by ring
  refine ⟨hsingle, ?_, ?_⟩
  · intro g0 g_inf dt tau hg0 hg1 hdt htau hinf n
    induction n with
    | zero => exact ⟨hg0, hg1⟩
    | succ n ih =>
        exact hsingle (rushLarsenTraj g0 g_inf dt tau n) (g_inf n) (dt n) (tau n)
          (hdt n) (htau n) ih.1 ih.2 (hinf n).1 (hinf n).2
  · intro g g_inf dt tau hdt htau
    set r : ℝ := Real.exp (-(dt / tau))
    have hneg : -(dt / tau) < 0 := neg_lt_zero.mpr (div_pos hdt htau)
    have hr_pos : 0 < r := Real.exp_pos (-(dt / tau))
    have hr_lt1 : r < 1 := Real.exp_lt_one_iff.mpr hneg
    have hdiff : rushLarsenStep g g_inf dt tau - g_inf = r * (g - g_inf) := by
      unfold rushLarsenStep
      change g_inf + (g - g_inf) * r - g_inf = r * (g - g_inf)
      ring
    have habs : |rushLarsenStep g g_inf dt tau - g_inf| = r * |g - g_inf| := by
      rw [hdiff, abs_mul, abs_of_pos hr_pos]
    refine ⟨habs, ?_⟩
    intro hne
    have hdist_pos : 0 < |g - g_inf| := abs_pos.mpr (sub_ne_zero.mpr hne)
    rw [habs]
    calc
      r * |g - g_inf| < 1 * |g - g_inf| := mul_lt_mul_of_pos_right hr_lt1 hdist_pos
      _ = |g - g_inf| := one_mul _

/-- **Theorem 2 (`explicit_euler_gate_breaks_unit_interval`)**:
1. For all `0 < tau < dt`, explicit Euler gating exits `[0, 1]` below (`< 0` at `g = 1, g_inf = 0`)
   and above (`> 1` at `g = 0, g_inf = 1`).
2. Concrete symbolic witness `dt = 2 * tau` yields
   `explicitEulerGateStep 1 0 (2 * tau) tau = -1 < 0`.
3. Concrete numerical witness `(dt = 2, tau = 1)` gives `-1 < 0` and `2 > 1`. -/
theorem explicit_euler_gate_breaks_unit_interval :
    (∀ (dt tau : ℝ), 0 < tau → tau < dt →
      explicitEulerGateStep 1 0 dt tau < 0 ∧
      1 < explicitEulerGateStep 0 1 dt tau) ∧
    (∀ (tau : ℝ), 0 < tau →
      explicitEulerGateStep 1 0 (2 * tau) tau = -1 ∧
      (-1 : ℝ) < 0) ∧
    (explicitEulerGateStep 1 0 2 1 = -1 ∧
      (-1 : ℝ) < 0 ∧
      explicitEulerGateStep 0 1 2 1 = 2 ∧
      (1 : ℝ) < 2) := by
  refine ⟨?_, ?_, ?_⟩
  · intro dt tau htau hlt
    have hratio : 1 < dt / tau := (one_lt_div htau).mpr hlt
    unfold explicitEulerGateStep
    constructor <;> linarith
  · intro tau htau
    refine ⟨?_, by norm_num⟩
    unfold explicitEulerGateStep
    field_simp [htau.ne']
    ring
  · unfold explicitEulerGateStep
    norm_num

end RushLarsenGating

/-! ## Section 2: Anisotropic CSR Myofibril Graph Laplacian -/

section AnisotropicCSRLaplacian

/-- Discrete myofibril graph Laplacian action `(L u)_i = ∑ j : Fin N, W i j * (u j - u i)`. -/
def csrLaplacianApply {N : ℕ} (W : Fin N → Fin N → ℝ) (u : Fin N → ℝ) (i : Fin N) : ℝ :=
  ∑ j : Fin N, W i j * (u j - u i)

/-- **Theorem 3 (`symmetric_csr_laplacian_conservation_and_dissipation`)**:
For any finite `N : ℕ`, symmetric nonnegative coupling weights `W : Fin N → Fin N → ℝ`
(`W i j = W j i` and `0 ≤ W i j`), and any nodal voltage vector `u : Fin N → ℝ`:
1. Exact discrete charge/current conservation: `∑ i, csrLaplacianApply W u i = 0`.
2. Exact Dirichlet energy identity:
   `∑ i, u i * csrLaplacianApply W u i = -(1 / 2 : ℝ) * ∑ i, ∑ j, W i j * (u i - u j) ^ 2`.
3. Non-positive dissipation: `∑ i, u i * csrLaplacianApply W u i ≤ 0`. -/
theorem symmetric_csr_laplacian_conservation_and_dissipation :
    ∀ (N : ℕ) (W : Fin N → Fin N → ℝ) (u : Fin N → ℝ),
      (∀ i j : Fin N, W i j = W j i) →
      (∀ i j : Fin N, 0 ≤ W i j) →
      (∑ i : Fin N, csrLaplacianApply W u i = 0) ∧
      (∑ i : Fin N, u i * csrLaplacianApply W u i =
        -(1 / 2 : ℝ) * ∑ i : Fin N, ∑ j : Fin N, W i j * (u i - u j) ^ 2) ∧
      (∑ i : Fin N, u i * csrLaplacianApply W u i ≤ 0) := by
  intro N W u hW_symm hW_nonneg
  have hcons : ∑ i : Fin N, csrLaplacianApply W u i = 0 := by
    unfold csrLaplacianApply
    have hsplit :
        (∑ i : Fin N, ∑ j : Fin N, W i j * (u j - u i)) =
          (∑ i : Fin N, ∑ j : Fin N, W i j * u j) -
            (∑ i : Fin N, ∑ j : Fin N, W i j * u i) := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl (fun j _ => ?_)
      ring
    have hswap :
        (∑ i : Fin N, ∑ j : Fin N, W i j * u j) =
          ∑ i : Fin N, ∑ j : Fin N, W i j * u i := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => ?_))
      rw [hW_symm j i]
    rw [hsplit, hswap, sub_self]
  have hS1_eq :
      (∑ i : Fin N, u i * csrLaplacianApply W u i) =
        ∑ i : Fin N, ∑ j : Fin N, W i j * u i * (u j - u i) := by
    refine Finset.sum_congr rfl (fun i _ => ?_)
    unfold csrLaplacianApply
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun j _ => ?_)
    ring
  have hS1_swap :
      (∑ i : Fin N, ∑ j : Fin N, W i j * u i * (u j - u i)) =
        ∑ i : Fin N, ∑ j : Fin N, W i j * u j * (u i - u j) := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => ?_))
    rw [hW_symm j i]
  have hdouble :
      2 * (∑ i : Fin N, u i * csrLaplacianApply W u i) =
        -(∑ i : Fin N, ∑ j : Fin N, W i j * (u i - u j) ^ 2) := by
    have hsum_add :
        (∑ i : Fin N, ∑ j : Fin N, W i j * u i * (u j - u i)) +
          (∑ i : Fin N, ∑ j : Fin N, W i j * u j * (u i - u j)) =
          -(∑ i : Fin N, ∑ j : Fin N, W i j * (u i - u j) ^ 2) := by
      rw [← Finset.sum_add_distrib, ← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [← Finset.sum_add_distrib, ← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl (fun j _ => ?_)
      ring
    calc
      2 * (∑ i : Fin N, u i * csrLaplacianApply W u i)
          = (∑ i : Fin N, ∑ j : Fin N, W i j * u i * (u j - u i)) +
              (∑ i : Fin N, ∑ j : Fin N, W i j * u i * (u j - u i)) := by
            rw [hS1_eq]; ring
      _ = (∑ i : Fin N, ∑ j : Fin N, W i j * u i * (u j - u i)) +
            (∑ i : Fin N, ∑ j : Fin N, W i j * u j * (u i - u j)) := by
            nth_rw 2 [hS1_swap]
      _ = -(∑ i : Fin N, ∑ j : Fin N, W i j * (u i - u j) ^ 2) := hsum_add
  have hdirichlet :
      ∑ i : Fin N, u i * csrLaplacianApply W u i =
        -(1 / 2 : ℝ) * ∑ i : Fin N, ∑ j : Fin N, W i j * (u i - u j) ^ 2 := by
    linarith
  have hdiss_nonneg : 0 ≤ ∑ i : Fin N, ∑ j : Fin N, W i j * (u i - u j) ^ 2 := by
    refine Finset.sum_nonneg (fun i _ => Finset.sum_nonneg (fun j _ => ?_))
    exact mul_nonneg (hW_nonneg i j) (sq_nonneg _)
  have hdiss_nonpos : ∑ i : Fin N, u i * csrLaplacianApply W u i ≤ 0 := by
    rw [hdirichlet]
    nlinarith
  exact ⟨hcons, hdirichlet, hdiss_nonpos⟩

end AnisotropicCSRLaplacian

/-! ## Section 3: Anisotropic Conduction Velocity Ratio -/

section AnisotropicConductionVelocity

/-- Cable conduction velocity `CV(c0, D) = c0 * sqrt(D)`. -/
noncomputable def cableCV (c0 D : ℝ) : ℝ :=
  c0 * Real.sqrt D

/-- **Theorem 4 (`anisotropic_conduction_velocity_sqrt_ratio`)**:
1. Exact continuum/cable ratio `CV_par / CV_perp = sqrt(D_par / D_perp)` for
   all `c0, D_par, D_perp > 0`.
2. Strict anisotropy `CV_par / CV_perp > 1` whenever `D_perp < D_par`.
3. Exact `2x` ratio whenever `D_par = 4 * D_perp`, including the concrete ventricular fiber
   conductivities `D_par = 0.0016 = 16 / 10000` and `D_perp = 0.0004 = 4 / 10000`. -/
theorem anisotropic_conduction_velocity_sqrt_ratio :
    (∀ (c0 D_par D_perp : ℝ),
      0 < c0 → 0 < D_par → 0 < D_perp →
      cableCV c0 D_par / cableCV c0 D_perp = Real.sqrt (D_par / D_perp)) ∧
    (∀ (c0 D_par D_perp : ℝ),
      0 < c0 → 0 < D_par → 0 < D_perp → D_perp < D_par →
      1 < cableCV c0 D_par / cableCV c0 D_perp) ∧
    (∀ (c0 D_par D_perp : ℝ),
      0 < c0 → 0 < D_par → 0 < D_perp → D_par = 4 * D_perp →
      cableCV c0 D_par / cableCV c0 D_perp = 2) ∧
    (∀ (c0 : ℝ), 0 < c0 →
      cableCV c0 (16 / 10000 : ℝ) / cableCV c0 (4 / 10000 : ℝ) = 2) := by
  have hratio : ∀ (c0 D_par D_perp : ℝ),
      0 < c0 → 0 < D_par → 0 < D_perp →
      cableCV c0 D_par / cableCV c0 D_perp = Real.sqrt (D_par / D_perp) := by
    intro c0 D_par D_perp hc0 hpar _hperp
    unfold cableCV
    rw [mul_div_mul_left _ _ hc0.ne', Real.sqrt_div hpar.le]
  have hstrict : ∀ (c0 D_par D_perp : ℝ),
      0 < c0 → 0 < D_par → 0 < D_perp → D_perp < D_par →
      1 < cableCV c0 D_par / cableCV c0 D_perp := by
    intro c0 D_par D_perp hc0 hpar hperp hlt
    rw [hratio c0 D_par D_perp hc0 hpar hperp]
    have hgt1 : (1 : ℝ) < D_par / D_perp := (one_lt_div hperp).mpr hlt
    calc
      (1 : ℝ) = Real.sqrt 1 := Real.sqrt_one.symm
      _ < Real.sqrt (D_par / D_perp) := Real.sqrt_lt_sqrt (by norm_num) hgt1
  have hfour : ∀ (c0 D_par D_perp : ℝ),
      0 < c0 → 0 < D_par → 0 < D_perp → D_par = 4 * D_perp →
      cableCV c0 D_par / cableCV c0 D_perp = 2 := by
    intro c0 D_par D_perp hc0 hpar hperp heq
    rw [hratio c0 D_par D_perp hc0 hpar hperp]
    have hdiv : D_par / D_perp = (2 : ℝ) ^ 2 := by
      rw [heq]
      field_simp [hperp.ne']
      norm_num
    rw [hdiv, Real.sqrt_sq (by norm_num)]
  refine ⟨hratio, hstrict, hfour, ?_⟩
  intro c0 hc0
  exact hfour c0 (16 / 10000 : ℝ) (4 / 10000 : ℝ) hc0 (by norm_num) (by norm_num) (by norm_num)

end AnisotropicConductionVelocity

/-! ## Section 4: 16-Brick L2 Residency & 2,000x DRAM Traffic Reduction (`N = 1,000,000`) -/

section L2BrickTiling

/-- Number of cardiac tissue cells (`N = 1,000,000`). -/
def cardiacNCells : ℕ := 1_000_000

/-- 3D anisotropic CSR stencil neighbor count (`24`). -/
def cardiacCSRNeighbors3D : ℕ := 24

/-- CSR structural storage per cell (`24 * (4 + 4) = 192` bytes). -/
def cardiacCSRBytesPerCell : ℕ := cardiacCSRNeighbors3D * (4 + 4)

/-- 4-variable BOCF FP32 state `(u, v, w, s)` per cell (`16` bytes). -/
def cardiacState4VBytesPerCell : ℕ := 16

/-- Active EP working set bytes per cell (`192 + 16 = 208` bytes). -/
def cardiacBytesPerCell : ℕ := cardiacCSRBytesPerCell + cardiacState4VBytesPerCell

/-- Number of spatial L2-resident bricks (`16`). -/
def cardiacNBricks : ℕ := 16

/-- Cells per spatial brick (`1,000,000 / 16 = 62,500`). -/
def cardiacCellsPerBrick : ℕ := cardiacNCells / cardiacNBricks

/-- NVIDIA A100 L2 cache capacity (`40 MB = 40,000,000` bytes). -/
def a100L2Bytes : ℕ := 40_000_000

/-- NVIDIA RTX 4090 L2 cache capacity (`72 MB = 72,000,000` bytes). -/
def rtx4090L2Bytes : ℕ := 72_000_000

/-- Fast EP burst substeps per macro step (`2,000 ms / 0.05 ms = 40,000`). -/
def cardiacBurstSubsteps : ℕ := 40_000

/-- Number of L2-tiled brick reloads over the `2,000 ms` burst (`20`, every `2,000` substeps). -/
def cardiacBrickReloads : ℕ := 20

/-- **Theorem 5 (`cardiac_16brick_l2_residency_and_traffic_reduction`)**:
Exact arithmetic formalization matching `compute_cardiac_l2_brick_accounting()`:
1. Per-cell active working set is `208 B` (`192 B` CSR + `16 B` 4V FP32) and total working set
   for `N = 1,000,000` cells is `208,000,000 B` (`208 MB`).
2. Untiled `208 MB` overflows both A100 (`40 MB`) and RTX 4090 (`72 MB`) L2 caches.
3. Partitioning into `16` bricks of `62,500` cells gives `13,000,000 B/brick` (`13 MB`),
   strictly below both A100 L2 (`40 MB`) and RTX 4090 L2 (`72 MB`).
4. Over `40,000` burst substeps (`2000 ms / 0.05 ms`), untiled DRAM traffic
   (`8,320,000 MB = 8,320 GB`) vs. 16-brick tiled burst traffic (`4,160 MB = 4.16 GB`, `20` reloads)
   yields an exact `2,000x` DRAM traffic reduction. -/
theorem cardiac_16brick_l2_residency_and_traffic_reduction :
    (cardiacCSRBytesPerCell = 192 ∧
      cardiacCSRBytesPerCell + cardiacState4VBytesPerCell = 208 ∧
      cardiacBytesPerCell = 208 ∧
      cardiacNCells * cardiacBytesPerCell = 208_000_000) ∧
    (a100L2Bytes < cardiacNCells * cardiacBytesPerCell ∧
      rtx4090L2Bytes < cardiacNCells * cardiacBytesPerCell) ∧
    (cardiacNCells = cardiacNBricks * 62_500 ∧
      cardiacCellsPerBrick = 62_500 ∧
      cardiacCellsPerBrick * cardiacBytesPerCell = 13_000_000 ∧
      cardiacCellsPerBrick * cardiacBytesPerCell < a100L2Bytes ∧
      cardiacCellsPerBrick * cardiacBytesPerCell < rtx4090L2Bytes) ∧
    ((2000 : ℝ) / (5 / 100 : ℝ) = (cardiacBurstSubsteps : ℝ) ∧
      cardiacBurstSubsteps * cardiacBytesPerCell = 8_320_000 ∧
      cardiacBrickReloads * cardiacBytesPerCell = 4_160) ∧
    ((cardiacBurstSubsteps * cardiacBytesPerCell) / (cardiacBrickReloads * cardiacBytesPerCell) =
        2_000 ∧
      cardiacBurstSubsteps * cardiacBytesPerCell =
        2_000 * (cardiacBrickReloads * cardiacBytesPerCell) ∧
      cardiacBurstSubsteps / cardiacBrickReloads = 2_000 ∧
      ((8320 : ℝ) / (416 / 100 : ℝ) = 2000)) := by
  norm_num [cardiacNCells, cardiacCSRNeighbors3D, cardiacCSRBytesPerCell,
    cardiacState4VBytesPerCell, cardiacBytesPerCell, cardiacNBricks, cardiacCellsPerBrick,
    a100L2Bytes, rtx4090L2Bytes, cardiacBurstSubsteps, cardiacBrickReloads]

end L2BrickTiling

/-! ## Section 5: `CardiacTANCell` Exact 709-Parameter Budget & `< 2.2%` SMEM Residency -/

section CardiacTANParamBudget

/-- Stage 1 rectified surprise gate parameters (`eps_raw`: `d_u = 6`). -/
def cardiacStage1SurpriseParams : ℕ := 6

/-- Stage 2 P1-A 2-head 1D metric band-pass temporal attention parameters
(`q_projs`: `24`, `k_projs`: `14`, `v_projs`: `28`, `gamma_raw`: `2`, total `68`). -/
def cardiacStage2AttnParams : ℕ :=
  2 * ((5 + 6) * 1 + 1) + 2 * (6 * 1 + 1) + 2 * (6 * 2 + 2) + 2

/-- Stage 3 bias-free surprise modulation parameters (`W_s`: `6 * 4 = 24`). -/
def cardiacStage3ModParams : ℕ := 6 * 4

/-- Stage 4 dissipative latent ODE parameters (`state_mlp`: `320 + 85`, `alpha_z_raw`: `5`,
`lambda_raw`: `5`, total `415`). -/
def cardiacStage4OdeParams : ℕ := (19 * 16 + 16) + (16 * 5 + 5) + (5 + 5)

/-- Stage 5 physics-locked conductance & remodeling readout head parameters
(`readout_mlp`: `11 * 12 + 12 = 144`, `12 * 4 + 4 = 52`, total `196`). -/
def cardiacStage5ReadoutParams : ℕ := ((5 + 6) * 12 + 12) + (12 * 4 + 4)

/-- Total trainable parameters of `CardiacTANCell`, strictly `O(1)` in window size `W`. -/
def cardiacParamCount (_W : ℕ) : ℕ :=
  cardiacStage1SurpriseParams + cardiacStage2AttnParams + cardiacStage3ModParams +
    cardiacStage4OdeParams + cardiacStage5ReadoutParams

/-- General architectural parameter count formula for `CardiacTANCell`,
matching `research_phase3_cardiac_bocf/cardiac_tan_model.py`. -/
def cardiacParamCountGeneral (d_u d_z d_out n_heads d_v h_state h_ro _W : ℕ) : ℕ :=
  let d_c := n_heads * d_v
  let d_e := d_u + 2 * d_c + d_z
  d_u +
    (n_heads * ((d_z + d_u) * 1 + 1) + n_heads * (d_u * 1 + 1) +
      n_heads * (d_u * d_v + d_v) + n_heads) +
    (d_u * d_c) +
    ((d_e * h_state + h_state) + (h_state * d_z + d_z) + 2 * d_z) +
    (((d_z + d_u) * h_ro + h_ro) + (h_ro * d_out + d_out))

/-- 128 KB GPU shared memory byte budget (`128 * 1024 = 131,072`). -/
def smem128KBBytes : ℕ := 128 * 1024

/-- **Theorem 6 (`cardiac_tan_cell_exact_params_709`)**:
Exact parameter verification for `CardiacTANCell` (`6 + 68 + 24 + 415 + 196 = 709 ≤ 750 < 2000`),
`2,836` FP32 bytes (`< 3,072 B < 131,072 B`, strictly `< 2.2%` of 128 KB GPU SMEM),
and strict `O(1)` independence of history window length `W`. -/
theorem cardiac_tan_cell_exact_params_709 :
    cardiacStage1SurpriseParams = 6 ∧
    cardiacStage2AttnParams = 68 ∧
    cardiacStage3ModParams = 24 ∧
    cardiacStage4OdeParams = 415 ∧
    cardiacStage5ReadoutParams = 196 ∧
    cardiacStage1SurpriseParams + cardiacStage2AttnParams + cardiacStage3ModParams +
      cardiacStage4OdeParams + cardiacStage5ReadoutParams = 709 ∧
    (709 ≤ 750 ∧ 750 < 2000) ∧
    (∀ W : ℕ, cardiacParamCount W = 709 ∧
      cardiacParamCountGeneral 6 5 4 2 2 16 12 W = 709) ∧
    (∀ W₁ W₂ : ℕ, cardiacParamCount W₁ = cardiacParamCount W₂) ∧
    (4 * cardiacParamCount 5 = 2836 ∧
      2836 < 3072 ∧
      3072 < smem128KBBytes ∧
      2836 * 1000 < 22 * smem128KBBytes) := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, ?_, by norm_num, ?_, ?_, ?_⟩
  · norm_num [cardiacStage1SurpriseParams, cardiacStage2AttnParams, cardiacStage3ModParams,
      cardiacStage4OdeParams, cardiacStage5ReadoutParams]
  · intro W
    constructor
    · norm_num [cardiacParamCount, cardiacStage1SurpriseParams, cardiacStage2AttnParams,
        cardiacStage3ModParams, cardiacStage4OdeParams, cardiacStage5ReadoutParams]
    · norm_num [cardiacParamCountGeneral]
  · intro W₁ W₂
    rfl
  · norm_num [cardiacParamCount, cardiacStage1SurpriseParams, cardiacStage2AttnParams,
      cardiacStage3ModParams, cardiacStage4OdeParams, cardiacStage5ReadoutParams, smem128KBBytes]

end CardiacTANParamBudget

/-! ## Axiom Audit (`#print axioms` for all 6 required flagship theorems) -/

#print axioms rush_larsen_gate_unit_interval_invariance
#print axioms explicit_euler_gate_breaks_unit_interval
#print axioms symmetric_csr_laplacian_conservation_and_dissipation
#print axioms anisotropic_conduction_velocity_sqrt_ratio
#print axioms cardiac_16brick_l2_residency_and_traffic_reduction
#print axioms cardiac_tan_cell_exact_params_709

end TANTissue.CardiacElectroMechanics
