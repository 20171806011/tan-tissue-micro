import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Data.Fintype.Basic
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
# Module 4: Dynamical Stability, Spectral Thresholds & Mass Conservation (`TANTissue.DynamicsStability`)

Formalizes the dynamical stability and invariance guarantees of the `tan-tissue-micro`
multicellular tissue model (Track 3 Theorems 1.2 & 1.3 and `soft_sim.py` / `mechanics.py` /
`models.py` / `config.py`):

1. **Three-Regime Discrete Lyapunov Theorem for Explicit-Euler Latent ODE**:
   - `latent_phase1_monotone_contraction` (`0 < dt * lam ≤ 1`)
   - `latent_phase2_inflated_contraction` (`1 < dt * lam < 2`)
   - `latent_phase3_divergence_counterexample` (`dt * lam = 2` linear & `dt * lam > 2` exponential)
   - `unconstrained_latent_linear_drift` (`lam = 0` secular drift)
2. **Exact Exponential Euler Unconditional Stability**:
   - `exp_euler_unconditional_invariance_and_contraction` (`∀ dt > 0, lam > 0`)
3. **Soft-Core Pairwise Mechanical Force Boundedness**:
   - `softcore_force_globally_bounded` (and `SimConfig` default specialization)
4. **Overdamped Mechanics Thresholds & Confluent Hexagonal `Z = 6` Spectrum**:
   - `two_body_repulsion_thresholds`
   - `hex_z6_m_point_eigenvalue_and_threshold`
5. **Biomass, Debris & Mitosis Invariances**:
   - `biomass_debris_unit_interval`
   - `mitosis_exact_mass_conservation`
   - `mitosis_preserves_latent_bound`
-/

namespace TANTissue.DynamicsStability

/-! ### 1. Exact `SimConfig` Constants -/

noncomputable def dt_default : ℝ := 1 / 4
noncomputable def r_eq_default : ℝ := 7 / 200
noncomputable def r_cut_default : ℝ := 11 / 200
noncomputable def k_rep_default : ℝ := 4 / 5
noncomputable def k_adh_default : ℝ := 1 / 25
noncomputable def mu_mech_default : ℝ := 1 / 4
def M_mech_default : ℕ := 5
noncomputable def w_div_default : ℝ := 17 / 20
noncomputable def eta_deb_default : ℝ := 17 / 20
noncomputable def lambda_clr_default : ℝ := 1 / 50

/-! ### 2. Core Dynamical Definitions -/

noncomputable def latentEulerStep (dt lam alpha z phi : ℝ) : ℝ :=
  (1 - dt * lam) * z + dt * alpha * phi

noncomputable def latentEulerTraj (dt lam alpha z0 : ℝ) (phi : ℕ → ℝ) : ℕ → ℝ
  | 0 => z0
  | n + 1 => latentEulerStep dt lam alpha (latentEulerTraj dt lam alpha z0 phi n) (phi n)

noncomputable def lyapunovExcess (R z : ℝ) : ℝ := max (|z| - R) 0

noncomputable def inflatedRadius (dt lam alpha : ℝ) : ℝ := (dt * alpha) / (2 - dt * lam)

noncomputable def phiAlt (delta : ℝ) (n : ℕ) : ℝ := (-1 : ℝ) ^ (n + 1) * delta

noncomputable def latentExpEulerStep (dt lam alpha z phi : ℝ) : ℝ :=
  Real.exp (-lam * dt) * z + ((1 - Real.exp (-lam * dt)) / lam) * alpha * phi

noncomputable def latentExpEulerTraj (dt lam alpha z0 : ℝ) (phi : ℕ → ℝ) : ℕ → ℝ
  | 0 => z0
  | n + 1 => latentExpEulerStep dt lam alpha (latentExpEulerTraj dt lam alpha z0 phi n) (phi n)

noncomputable def softcoreScalarForce (r_eq r_cut k_rep k_adh r : ℝ) : ℝ :=
  if r < r_eq then k_rep * (1 - r / r_eq)
  else if r < r_cut then -(k_adh / ((1 / 2 : ℝ) * (r_cut - r_eq)) ^ 2) * (r - r_eq) * (r_cut - r)
  else 0

noncomputable def twoBodyAmp (dt r_eq mu k_rep : ℝ) : ℝ :=
  1 - (2 * dt * mu * k_rep) / r_eq

noncomputable def twoBodyStep (dt r_eq mu k_rep r : ℝ) : ℝ :=
  r + 2 * dt * mu * k_rep * (1 - r / r_eq)

noncomputable def dt_mono_pair (r_eq mu k_rep : ℝ) : ℝ := r_eq / (2 * mu * k_rep)
noncomputable def dt_stab_pair (r_eq mu k_rep : ℝ) : ℝ := r_eq / (mu * k_rep)

noncomputable def hexBond (a : Fin 6) : ℝ × ℝ :=
  (Real.cos ((a : ℝ) * Real.pi / 3), Real.sin ((a : ℝ) * Real.pi / 3))

def vecComp (v : ℝ × ℝ) : Fin 2 → ℝ
  | ⟨0, _⟩ => v.1
  | ⟨1, _⟩ => v.2

noncomputable def kappaSp (r_eq mu k_rep : ℝ) : ℝ := mu * k_rep / r_eq

noncomputable def hexDynamicalMatrix (kappa_sp r_eq : ℝ) (q : ℝ × ℝ) (i j : Fin 2) : ℝ :=
  kappa_sp * ∑ a : Fin 6,
    (1 - Real.cos (r_eq * (q.1 * (hexBond a).1 + q.2 * (hexBond a).2))) *
      (vecComp (hexBond a) i * vecComp (hexBond a) j)

noncomputable def mPointQStar (r_eq : ℝ) : ℝ × ℝ :=
  (0, 2 * Real.pi / (Real.sqrt 3 * r_eq))

noncomputable def dt_stab_hex (r_eq mu k_rep : ℝ) : ℝ := r_eq / (3 * mu * k_rep)
noncomputable def dt_mono_hex (r_eq mu k_rep : ℝ) : ℝ := r_eq / (6 * mu * k_rep)

noncomputable def clamp01 (x : ℝ) : ℝ := max 0 (min x 1)

noncomputable def biomassPre (dt r_prol r_death w : ℝ) : ℝ :=
  clamp01 (w + dt * (r_prol - r_death) * w)

noncomputable def debrisNext (dt eta_deb lambda_clr r_death w d : ℝ) : ℝ :=
  clamp01 (d + dt * (eta_deb * r_death * w - lambda_clr * d))

noncomputable def mitosisWPost {N k : ℕ} (w_pre : Fin N → ℝ) (p v : Fin k → Fin N)
    (i : Fin N) : ℝ :=
  open Classical in
  if _hp_ex : ∃ j : Fin k, p j = i then w_pre i / 2
  else if hv_ex : ∃ j : Fin k, v j = i then w_pre (p (Classical.choose hv_ex)) / 2
  else w_pre i

noncomputable def mitosisDPost {N k : ℕ} (d_pre : Fin N → ℝ) (v : Fin k → Fin N)
    (i : Fin N) : ℝ :=
  open Classical in
  if ∃ j : Fin k, v j = i then 0 else d_pre i

noncomputable def mitosisZPost {N k dz : ℕ} (z_pre : Fin N → Fin dz → ℝ) (p v : Fin k → Fin N)
    (i : Fin N) : Fin dz → ℝ :=
  open Classical in
  if hv_ex : ∃ j : Fin k, v j = i then z_pre (p (Classical.choose hv_ex)) else z_pre i

/-! ### 3. Helper Lemmas -/

private lemma lyapunovExcess_nonneg (R z : ℝ) : 0 ≤ lyapunovExcess R z :=
  le_max_right _ _

private lemma abs_le_add_lyapunovExcess (R z : ℝ) : |z| ≤ R + lyapunovExcess R z := by
  unfold lyapunovExcess
  have h : |z| - R ≤ max (|z| - R) 0 := le_max_left _ _
  linarith

private lemma add_lyapunovExcess_eq_max (R z : ℝ) : R + lyapunovExcess R z = max |z| R := by
  unfold lyapunovExcess
  rcases le_total |z| R with h | h
  · have h1 : |z| - R ≤ 0 := by linarith
    rw [max_eq_right h1, max_eq_right h]
    ring
  · have h1 : 0 ≤ |z| - R := by linarith
    rw [max_eq_left h1, max_eq_left h]
    ring

private lemma lyapunovExcess_eq_zero_of_le {R z : ℝ} (h : |z| ≤ R) : lyapunovExcess R z = 0 := by
  unfold lyapunovExcess
  exact max_eq_right (by linarith)

private lemma clamp01_bounds (x : ℝ) : 0 ≤ clamp01 x ∧ clamp01 x ≤ 1 := by
  unfold clamp01
  constructor
  · exact le_max_left _ _
  · exact max_le (by norm_num) (min_le_right _ _)

/-! ### 4. Required Theorem 1: `latent_phase1_monotone_contraction` -/

theorem latent_phase1_monotone_contraction
    (dt lam alpha z0 : ℝ) (phi : ℕ → ℝ)
    (hdt : 0 < dt) (hlam : 0 < lam) (halpha : 0 ≤ alpha)
    (hstep : dt * lam ≤ 1) (hphi : ∀ n, |phi n| ≤ 1) :
    let Bz := alpha / lam
    let z := latentEulerTraj dt lam alpha z0 phi
    (∀ n, lyapunovExcess Bz (z (n + 1)) ≤ (1 - dt * lam) * lyapunovExcess Bz (z n)) ∧
    (∀ n, lyapunovExcess Bz (z n) ≤ (1 - dt * lam) ^ n * lyapunovExcess Bz z0) ∧
    (∀ n, |z n| ≤ max |z0| Bz) ∧
    (|z0| ≤ Bz → ∀ n, |z n| ≤ Bz) := by
  intro Bz z
  have h1c_nonneg : 0 ≤ 1 - dt * lam := by linarith
  have h1c_le_one : 1 - dt * lam ≤ 1 := by
    have hprod : 0 ≤ dt * lam := mul_nonneg hdt.le hlam.le
    linarith
  have hBz_nonneg : 0 ≤ Bz := div_nonneg halpha hlam.le
  have h_step_contr : ∀ n, lyapunovExcess Bz (z (n + 1)) ≤ (1 - dt * lam) * lyapunovExcess Bz (z n) := by
    intro n
    have hz_def : z (n + 1) = (1 - dt * lam) * z n + dt * alpha * phi n := rfl
    have h_tri : |z (n + 1)| ≤ (1 - dt * lam) * |z n| + dt * alpha := by
      rw [hz_def]
      have h1 : |(1 - dt * lam) * z n + dt * alpha * phi n| ≤
          |(1 - dt * lam) * z n| + |dt * alpha * phi n| := abs_add_le _ _
      have h2 : |(1 - dt * lam) * z n| = (1 - dt * lam) * |z n| := by
        rw [abs_mul, abs_of_nonneg h1c_nonneg]
      have h3 : |dt * alpha * phi n| ≤ dt * alpha := by
        rw [abs_mul, abs_of_nonneg (mul_nonneg hdt.le halpha)]
        calc
          dt * alpha * |phi n| ≤ dt * alpha * 1 := by
            gcongr
            exact hphi n
          _ = dt * alpha := by ring
      linarith
    have h_eq : dt * alpha = (dt * lam) * Bz := by
      dsimp [Bz]
      field_simp [hlam.ne']
    have h_sub : |z (n + 1)| - Bz ≤ (1 - dt * lam) * (|z n| - Bz) := by
      linarith [h_tri, h_eq]
    have h_le_exc : |z (n + 1)| - Bz ≤ (1 - dt * lam) * lyapunovExcess Bz (z n) := by
      have h_exc : |z n| - Bz ≤ lyapunovExcess Bz (z n) := le_max_left _ _
      calc
        |z (n + 1)| - Bz ≤ (1 - dt * lam) * (|z n| - Bz) := h_sub
        _ ≤ (1 - dt * lam) * lyapunovExcess Bz (z n) := mul_le_mul_of_nonneg_left h_exc h1c_nonneg
    unfold lyapunovExcess
    exact max_le h_le_exc (mul_nonneg h1c_nonneg (lyapunovExcess_nonneg Bz (z n)))
  have h_geom : ∀ n, lyapunovExcess Bz (z n) ≤ (1 - dt * lam) ^ n * lyapunovExcess Bz z0 := by
    intro n
    induction n with
    | zero =>
      simp [z, latentEulerTraj]
    | succ n ih =>
      calc
        lyapunovExcess Bz (z (n + 1)) ≤ (1 - dt * lam) * lyapunovExcess Bz (z n) := h_step_contr n
        _ ≤ (1 - dt * lam) * ((1 - dt * lam) ^ n * lyapunovExcess Bz z0) :=
          mul_le_mul_of_nonneg_left ih h1c_nonneg
        _ = (1 - dt * lam) ^ (n + 1) * lyapunovExcess Bz z0 := by ring
  have h_bound : ∀ n, |z n| ≤ max |z0| Bz := by
    intro n
    have hpow_le : (1 - dt * lam) ^ n ≤ 1 := pow_le_one₀ h1c_nonneg h1c_le_one
    have h1 : |z n| ≤ Bz + lyapunovExcess Bz (z n) := abs_le_add_lyapunovExcess Bz (z n)
    have h2 : lyapunovExcess Bz (z n) ≤ lyapunovExcess Bz z0 := by
      calc
        lyapunovExcess Bz (z n) ≤ (1 - dt * lam) ^ n * lyapunovExcess Bz z0 := h_geom n
        _ ≤ 1 * lyapunovExcess Bz z0 :=
          mul_le_mul_of_nonneg_right hpow_le (lyapunovExcess_nonneg Bz z0)
        _ = lyapunovExcess Bz z0 := one_mul _
    have h3 : Bz + lyapunovExcess Bz z0 = max |z0| Bz := add_lyapunovExcess_eq_max Bz z0
    linarith
  have h_inv : |z0| ≤ Bz → ∀ n, |z n| ≤ Bz := by
    intro hz0 n
    have hV0 : lyapunovExcess Bz z0 = 0 := lyapunovExcess_eq_zero_of_le hz0
    have hVn : lyapunovExcess Bz (z n) ≤ 0 := by
      have := h_geom n
      rw [hV0, mul_zero] at this
      exact this
    have h1 : |z n| ≤ Bz + lyapunovExcess Bz (z n) := abs_le_add_lyapunovExcess Bz (z n)
    linarith
  exact ⟨h_step_contr, h_geom, h_bound, h_inv⟩

/-! ### 5. Required Theorem 2: `latent_phase2_inflated_contraction` -/

theorem latent_phase2_inflated_contraction
    (dt lam alpha z0 : ℝ) (phi : ℕ → ℝ)
    (hdt : 0 < dt) (hlam : 0 < lam) (halpha : 0 < alpha)
    (hstep1 : 1 < dt * lam) (hstep2 : dt * lam < 2) (hphi : ∀ n, |phi n| ≤ 1) :
    let Bz := alpha / lam
    let R := inflatedRadius dt lam alpha
    let mu := dt * lam - 1
    let z := latentEulerTraj dt lam alpha z0 phi
    (0 < mu ∧ mu < 1) ∧
    (Bz < R) ∧
    (∀ n, lyapunovExcess R (z (n + 1)) ≤ mu * lyapunovExcess R (z n)) ∧
    (∀ n, |z n| ≤ max |z0| R) ∧
    (|z0| ≤ R → ∀ n, |z n| ≤ R) := by
  intro Bz R mu z
  have hmu_pos : 0 < mu := by dsimp [mu]; linarith
  have hmu_lt1 : mu < 1 := by dsimp [mu]; linarith
  have hdenom_pos : 0 < 2 - dt * lam := by linarith
  have hBz_lt_R : Bz < R := by
    dsimp [Bz, R, inflatedRadius]
    rw [div_lt_div_iff₀ hlam hdenom_pos]
    nlinarith
  have h_step_contr : ∀ n, lyapunovExcess R (z (n + 1)) ≤ mu * lyapunovExcess R (z n) := by
    intro n
    have hz_def : z (n + 1) = (1 - dt * lam) * z n + dt * alpha * phi n := rfl
    have h_abs_coeff : |1 - dt * lam| = mu := by
      have hneg : 1 - dt * lam ≤ 0 := by linarith
      rw [abs_of_nonpos hneg]
      dsimp [mu]; ring
    have h_tri : |z (n + 1)| ≤ mu * |z n| + dt * alpha := by
      rw [hz_def]
      have h1 : |(1 - dt * lam) * z n + dt * alpha * phi n| ≤
          |(1 - dt * lam) * z n| + |dt * alpha * phi n| := abs_add_le _ _
      have h2 : |(1 - dt * lam) * z n| = mu * |z n| := by
        rw [abs_mul, h_abs_coeff]
      have h3 : |dt * alpha * phi n| ≤ dt * alpha := by
        rw [abs_mul, abs_of_nonneg (mul_nonneg hdt.le halpha.le)]
        calc
          dt * alpha * |phi n| ≤ dt * alpha * 1 := by
            gcongr
            exact hphi n
          _ = dt * alpha := by ring
      linarith
    have hR_eq : mu * R + dt * alpha = R := by
      dsimp [mu, R, inflatedRadius]
      field_simp [hdenom_pos.ne']
      ring
    have h_sub : |z (n + 1)| - R ≤ mu * (|z n| - R) := by
      linarith [h_tri, hR_eq]
    have h_le_exc : |z (n + 1)| - R ≤ mu * lyapunovExcess R (z n) := by
      calc
        |z (n + 1)| - R ≤ mu * (|z n| - R) := h_sub
        _ ≤ mu * lyapunovExcess R (z n) :=
          mul_le_mul_of_nonneg_left (le_max_left _ _) hmu_pos.le
    unfold lyapunovExcess
    exact max_le h_le_exc (mul_nonneg hmu_pos.le (lyapunovExcess_nonneg R (z n)))
  have h_geom : ∀ n, lyapunovExcess R (z n) ≤ mu ^ n * lyapunovExcess R z0 := by
    intro n
    induction n with
    | zero => simp [z, latentEulerTraj]
    | succ n ih =>
      calc
        lyapunovExcess R (z (n + 1)) ≤ mu * lyapunovExcess R (z n) := h_step_contr n
        _ ≤ mu * (mu ^ n * lyapunovExcess R z0) :=
          mul_le_mul_of_nonneg_left ih hmu_pos.le
        _ = mu ^ (n + 1) * lyapunovExcess R z0 := by ring
  have h_bound : ∀ n, |z n| ≤ max |z0| R := by
    intro n
    have hpow_le : mu ^ n ≤ 1 := pow_le_one₀ hmu_pos.le hmu_lt1.le
    have h1 : |z n| ≤ R + lyapunovExcess R (z n) := abs_le_add_lyapunovExcess R (z n)
    have h2 : lyapunovExcess R (z n) ≤ lyapunovExcess R z0 := by
      calc
        lyapunovExcess R (z n) ≤ mu ^ n * lyapunovExcess R z0 := h_geom n
        _ ≤ 1 * lyapunovExcess R z0 :=
          mul_le_mul_of_nonneg_right hpow_le (lyapunovExcess_nonneg R z0)
        _ = lyapunovExcess R z0 := one_mul _
    have h3 : R + lyapunovExcess R z0 = max |z0| R := add_lyapunovExcess_eq_max R z0
    linarith
  have h_inv : |z0| ≤ R → ∀ n, |z n| ≤ R := by
    intro hz0 n
    have hV0 : lyapunovExcess R z0 = 0 := lyapunovExcess_eq_zero_of_le hz0
    have hVn : lyapunovExcess R (z n) ≤ 0 := by
      have := h_geom n
      rw [hV0, mul_zero] at this
      exact this
    have h1 : |z n| ≤ R + lyapunovExcess R (z n) := abs_le_add_lyapunovExcess R (z n)
    linarith
  exact ⟨⟨hmu_pos, hmu_lt1⟩, hBz_lt_R, h_step_contr, h_bound, h_inv⟩

/-! ### 6. Required Theorem 3: `latent_phase3_divergence_counterexample` -/

lemma phiAlt_abs_le_one (delta : ℝ) (hdelta0 : 0 < delta) (hdelta1 : delta ≤ 1) (n : ℕ) :
    |phiAlt delta n| ≤ 1 := by
  unfold phiAlt
  rw [abs_mul, abs_pow, abs_neg, abs_one, one_pow, one_mul, abs_of_pos hdelta0]
  exact hdelta1

private noncomputable def altAmp (z0 mu step : ℝ) : ℕ → ℝ
  | 0 => z0
  | n + 1 => mu * altAmp z0 mu step n + step

private lemma latentEulerTraj_alt_sign
    (dt lam alpha z0 delta : ℝ) (hmu : 1 ≤ dt * lam - 1)
    (hz0 : 0 ≤ z0) (hdt : 0 < dt) (halpha : 0 ≤ alpha) (hdelta : 0 < delta) :
    let mu := dt * lam - 1
    let step := dt * alpha * delta
    ∀ n, latentEulerTraj dt lam alpha z0 (phiAlt delta) n = (-1 : ℝ) ^ n * altAmp z0 mu step n ∧
      0 ≤ altAmp z0 mu step n := by
  intro mu step n
  induction n with
  | zero =>
    simp [latentEulerTraj, altAmp, hz0]
  | succ n ih =>
    rcases ih with ⟨ih_eq, ih_nonneg⟩
    have ha_succ : altAmp z0 mu step (n + 1) = mu * altAmp z0 mu step n + step := rfl
    have ha_nonneg : 0 ≤ altAmp z0 mu step (n + 1) := by
      rw [ha_succ]
      have h1 : 0 ≤ mu * altAmp z0 mu step n := mul_nonneg (by linarith) ih_nonneg
      have h2 : 0 ≤ step := mul_nonneg (mul_nonneg hdt.le halpha) hdelta.le
      linarith
    have hz_succ : latentEulerTraj dt lam alpha z0 (phiAlt delta) (n + 1) =
        (-1 : ℝ) ^ (n + 1) * altAmp z0 mu step (n + 1) := by
      change latentEulerStep dt lam alpha
          (latentEulerTraj dt lam alpha z0 (phiAlt delta) n) (phiAlt delta n) =
        (-1 : ℝ) ^ (n + 1) * altAmp z0 mu step (n + 1)
      rw [ih_eq, ha_succ]
      unfold latentEulerStep phiAlt
      have hcoeff : 1 - dt * lam = -mu := by dsimp [mu]; ring
      rw [hcoeff, pow_succ]
      dsimp [step]
      ring
    exact ⟨hz_succ, ha_nonneg⟩

private lemma one_add_nat_mul_le_pow {r : ℝ} (hr : 1 ≤ r) (n : ℕ) :
    1 + (n : ℝ) * (r - 1) ≤ r ^ n := by
  induction n with
  | zero => simp
  | succ n ih =>
    have hr0 : 0 ≤ r := by linarith
    have hmul : r * (1 + (n : ℝ) * (r - 1)) ≤ r * r ^ n := mul_le_mul_of_nonneg_left ih hr0
    have hexp : r * (1 + (n : ℝ) * (r - 1)) =
        1 + ((n : ℝ) + 1) * (r - 1) + (n : ℝ) * (r - 1) ^ 2 := by ring
    have hsq : 0 ≤ (n : ℝ) * (r - 1) ^ 2 := mul_nonneg (Nat.cast_nonneg n) (sq_nonneg _)
    have hcast : ((n + 1 : ℕ) : ℝ) = (n : ℝ) + 1 := by push_cast; ring
    rw [hcast, pow_succ']
    linarith

theorem latent_phase3_divergence_counterexample :
    (∀ (dt lam alpha z0 delta : ℝ),
      0 < dt → 0 < alpha → 0 ≤ z0 → 0 < delta → delta ≤ 1 → dt * lam = 2 →
      let z := latentEulerTraj dt lam alpha z0 (phiAlt delta)
      (∀ n, |phiAlt delta n| ≤ 1) ∧
      (∀ n, |z n| = z0 + (n : ℝ) * (dt * alpha * delta)) ∧
      (∀ M : ℝ, ∃ n : ℕ, M < |z n|)) ∧
    (∀ (dt lam alpha z0 delta : ℝ),
      0 < dt → 0 ≤ alpha → 0 < z0 → 0 < delta → delta ≤ 1 → 2 < dt * lam →
      let mu := dt * lam - 1
      let z := latentEulerTraj dt lam alpha z0 (phiAlt delta)
      (∀ n, |phiAlt delta n| ≤ 1) ∧
      (1 < mu) ∧
      (∀ n, mu ^ n * z0 ≤ |z n|) ∧
      (∀ M : ℝ, ∃ n : ℕ, M < |z n|)) := by
  constructor
  · intro dt lam alpha z0 delta hdt halpha hz0 hdelta0 hdelta1 hprod z
    have hmu1 : dt * lam - 1 = 1 := by linarith
    have h_rec := latentEulerTraj_alt_sign dt lam alpha z0 delta (by linarith) hz0 hdt halpha.le hdelta0
    have ha_eq : ∀ n, altAmp z0 (dt * lam - 1) (dt * alpha * delta) n =
        z0 + (n : ℝ) * (dt * alpha * delta) := by
      intro n
      induction n with
      | zero => simp [altAmp]
      | succ n ih =>
        change (dt * lam - 1) * altAmp z0 (dt * lam - 1) (dt * alpha * delta) n +
            dt * alpha * delta = z0 + ((n + 1 : ℕ) : ℝ) * (dt * alpha * delta)
        rw [ih, hmu1]
        push_cast
        ring
    have h_lin : ∀ n, |z n| = z0 + (n : ℝ) * (dt * alpha * delta) := by
      intro n
      rcases h_rec n with ⟨hz_eq, ha_nonneg⟩
      dsimp [z]
      rw [hz_eq, abs_mul, abs_pow, abs_neg, abs_one, one_pow, one_mul,
        abs_of_nonneg ha_nonneg, ha_eq n]
    have h_unbdd : ∀ M : ℝ, ∃ n : ℕ, M < |z n| := by
      intro M
      have hstep_pos : 0 < dt * alpha * delta := mul_pos (mul_pos hdt halpha) hdelta0
      obtain ⟨n, hn⟩ := exists_nat_gt ((M - z0) / (dt * alpha * delta))
      refine ⟨n, ?_⟩
      rw [h_lin n]
      have hmul : M - z0 < (n : ℝ) * (dt * alpha * delta) := (div_lt_iff₀ hstep_pos).mp hn
      linarith
    exact ⟨phiAlt_abs_le_one delta hdelta0 hdelta1, h_lin, h_unbdd⟩
  · intro dt lam alpha z0 delta hdt halpha hz0 hdelta0 hdelta1 hprod mu z
    have hmu_gt1 : 1 < mu := by dsimp [mu]; linarith
    have h_rec := latentEulerTraj_alt_sign dt lam alpha z0 delta hmu_gt1.le hz0.le hdt halpha hdelta0
    have ha_lb : ∀ n, mu ^ n * z0 ≤ altAmp z0 mu (dt * alpha * delta) n := by
      intro n
      induction n with
      | zero => simp [altAmp]
      | succ n ih =>
        change mu ^ (n + 1) * z0 ≤
          mu * altAmp z0 mu (dt * alpha * delta) n + dt * alpha * delta
        have h1 : mu * (mu ^ n * z0) ≤ mu * altAmp z0 mu (dt * alpha * delta) n :=
          mul_le_mul_of_nonneg_left ih (by linarith)
        have h2 : 0 ≤ dt * alpha * delta := mul_nonneg (mul_nonneg hdt.le halpha) hdelta0.le
        have h3 : mu ^ (n + 1) * z0 = mu * (mu ^ n * z0) := by ring
        linarith
    have h_exp : ∀ n, mu ^ n * z0 ≤ |z n| := by
      intro n
      rcases h_rec n with ⟨hz_eq, ha_nonneg⟩
      dsimp [z]
      rw [hz_eq, abs_mul, abs_pow, abs_neg, abs_one, one_pow, one_mul, abs_of_nonneg ha_nonneg]
      exact ha_lb n
    have h_unbdd : ∀ M : ℝ, ∃ n : ℕ, M < |z n| := by
      intro M
      have hdiff_pos : 0 < (mu - 1) * z0 := mul_pos (by linarith) hz0
      obtain ⟨n, hn⟩ := exists_nat_gt ((M - z0) / ((mu - 1) * z0))
      refine ⟨n, ?_⟩
      have h1 : M - z0 < (n : ℝ) * ((mu - 1) * z0) := (div_lt_iff₀ hdiff_pos).mp hn
      have h2 : 1 + (n : ℝ) * (mu - 1) ≤ mu ^ n := one_add_nat_mul_le_pow hmu_gt1.le n
      have h3 : (1 + (n : ℝ) * (mu - 1)) * z0 ≤ mu ^ n * z0 :=
        mul_le_mul_of_nonneg_right h2 hz0.le
      have h4 : (1 + (n : ℝ) * (mu - 1)) * z0 = z0 + (n : ℝ) * ((mu - 1) * z0) := by ring
      have h5 : mu ^ n * z0 ≤ |z n| := h_exp n
      linarith
    exact ⟨phiAlt_abs_le_one delta hdelta0 hdelta1, hmu_gt1, h_exp, h_unbdd⟩

/-! ### 7. Required Theorem 4: `unconstrained_latent_linear_drift` -/

theorem unconstrained_latent_linear_drift
    (dt z0 c0 : ℝ) (d : ℕ → ℝ)
    (hdt : 0 < dt) (hc0 : 0 < c0) (hd : ∀ n : ℕ, c0 ≤ d n) :
    let z := latentEulerTraj dt 0 1 z0 d
    (∀ n : ℕ, z0 + (n : ℝ) * (dt * c0) ≤ z n) ∧
    ((∀ n : ℕ, d n = c0) → ∀ n : ℕ, z n = z0 + (n : ℝ) * (dt * c0)) ∧
    (∀ M : ℝ, ∃ n : ℕ, M < |z n|) := by
  intro z
  have h_lb : ∀ n : ℕ, z0 + (n : ℝ) * (dt * c0) ≤ z n := by
    intro n
    induction n with
    | zero => simp [z, latentEulerTraj]
    | succ n ih =>
      have hstep : z (n + 1) = z n + dt * d n := by
        change latentEulerStep dt 0 1 (z n) (d n) = z n + dt * d n
        unfold latentEulerStep
        ring
      have hdrift : dt * c0 ≤ dt * d n := mul_le_mul_of_nonneg_left (hd n) hdt.le
      push_cast
      linarith
  have h_eq : (∀ n : ℕ, d n = c0) → ∀ n : ℕ, z n = z0 + (n : ℝ) * (dt * c0) := by
    intro hd_eq n
    induction n with
    | zero => simp [z, latentEulerTraj]
    | succ n ih =>
      have hstep : z (n + 1) = z n + dt * d n := by
        change latentEulerStep dt 0 1 (z n) (d n) = z n + dt * d n
        unfold latentEulerStep
        ring
      rw [hstep, ih, hd_eq n]
      push_cast
      ring
  have h_unbdd : ∀ M : ℝ, ∃ n : ℕ, M < |z n| := by
    intro M
    have hstep_pos : 0 < dt * c0 := mul_pos hdt hc0
    obtain ⟨n, hn⟩ := exists_nat_gt ((M - z0) / (dt * c0))
    refine ⟨n, ?_⟩
    have hmul : M - z0 < (n : ℝ) * (dt * c0) := (div_lt_iff₀ hstep_pos).mp hn
    have hzn : z0 + (n : ℝ) * (dt * c0) ≤ z n := h_lb n
    have habs : z n ≤ |z n| := le_abs_self _
    linarith
  exact ⟨h_lb, h_eq, h_unbdd⟩

/-! ### 8. Required Theorem 5: `exp_euler_unconditional_invariance_and_contraction` -/

theorem exp_euler_unconditional_invariance_and_contraction
    (dt lam alpha z0 : ℝ) (phi : ℕ → ℝ)
    (hdt : 0 < dt) (hlam : 0 < lam) (halpha : 0 ≤ alpha) (hphi : ∀ n, |phi n| ≤ 1) :
    let r := Real.exp (-lam * dt)
    let Bz := alpha / lam
    let z := latentExpEulerTraj dt lam alpha z0 phi
    (0 < r ∧ r < 1) ∧
    (∀ n, lyapunovExcess Bz (z (n + 1)) ≤ r * lyapunovExcess Bz (z n)) ∧
    (∀ n, lyapunovExcess Bz (z n) ≤ r ^ n * lyapunovExcess Bz z0) ∧
    (∀ n, |z n| ≤ max |z0| Bz) ∧
    (|z0| ≤ Bz → ∀ n, |z n| ≤ Bz) := by
  intro r Bz z
  have hr_pos : 0 < r := Real.exp_pos (-lam * dt)
  have hr_lt1 : r < 1 := Real.exp_lt_one_iff.mpr (by nlinarith)
  have h1r_nonneg : 0 ≤ 1 - r := by linarith
  have hBz_nonneg : 0 ≤ Bz := div_nonneg halpha hlam.le
  have h_step_contr : ∀ n, lyapunovExcess Bz (z (n + 1)) ≤ r * lyapunovExcess Bz (z n) := by
    intro n
    have hz_def : z (n + 1) = r * z n + ((1 - r) / lam) * alpha * phi n := rfl
    have hcoeff_eq : ((1 - r) / lam) * alpha = (1 - r) * Bz := by
      dsimp [Bz]
      field_simp [hlam.ne']
    have hcoeff_nonneg : 0 ≤ (1 - r) * Bz := mul_nonneg h1r_nonneg hBz_nonneg
    have h_tri : |z (n + 1)| ≤ r * |z n| + (1 - r) * Bz := by
      rw [hz_def, hcoeff_eq]
      have h1 : |r * z n + (1 - r) * Bz * phi n| ≤ |r * z n| + |(1 - r) * Bz * phi n| :=
        abs_add_le _ _
      have h2 : |r * z n| = r * |z n| := by rw [abs_mul, abs_of_pos hr_pos]
      have h3 : |(1 - r) * Bz * phi n| ≤ (1 - r) * Bz := by
        rw [abs_mul, abs_of_nonneg hcoeff_nonneg]
        calc
          (1 - r) * Bz * |phi n| ≤ (1 - r) * Bz * 1 := by
            gcongr
            exact hphi n
          _ = (1 - r) * Bz := by ring
      linarith
    have h_sub : |z (n + 1)| - Bz ≤ r * (|z n| - Bz) := by linarith
    have h_le_exc : |z (n + 1)| - Bz ≤ r * lyapunovExcess Bz (z n) := by
      calc
        |z (n + 1)| - Bz ≤ r * (|z n| - Bz) := h_sub
        _ ≤ r * lyapunovExcess Bz (z n) := mul_le_mul_of_nonneg_left (le_max_left _ _) hr_pos.le
    unfold lyapunovExcess
    exact max_le h_le_exc (mul_nonneg hr_pos.le (lyapunovExcess_nonneg Bz (z n)))
  have h_geom : ∀ n, lyapunovExcess Bz (z n) ≤ r ^ n * lyapunovExcess Bz z0 := by
    intro n
    induction n with
    | zero => simp [z, latentExpEulerTraj]
    | succ n ih =>
      calc
        lyapunovExcess Bz (z (n + 1)) ≤ r * lyapunovExcess Bz (z n) := h_step_contr n
        _ ≤ r * (r ^ n * lyapunovExcess Bz z0) := mul_le_mul_of_nonneg_left ih hr_pos.le
        _ = r ^ (n + 1) * lyapunovExcess Bz z0 := by ring
  have h_bound : ∀ n, |z n| ≤ max |z0| Bz := by
    intro n
    have hpow_le : r ^ n ≤ 1 := pow_le_one₀ hr_pos.le hr_lt1.le
    have h1 : |z n| ≤ Bz + lyapunovExcess Bz (z n) := abs_le_add_lyapunovExcess Bz (z n)
    have h2 : lyapunovExcess Bz (z n) ≤ lyapunovExcess Bz z0 := by
      calc
        lyapunovExcess Bz (z n) ≤ r ^ n * lyapunovExcess Bz z0 := h_geom n
        _ ≤ 1 * lyapunovExcess Bz z0 :=
          mul_le_mul_of_nonneg_right hpow_le (lyapunovExcess_nonneg Bz z0)
        _ = lyapunovExcess Bz z0 := one_mul _
    have h3 : Bz + lyapunovExcess Bz z0 = max |z0| Bz := add_lyapunovExcess_eq_max Bz z0
    linarith
  have h_inv : |z0| ≤ Bz → ∀ n, |z n| ≤ Bz := by
    intro hz0 n
    have hV0 : lyapunovExcess Bz z0 = 0 := lyapunovExcess_eq_zero_of_le hz0
    have hVn : lyapunovExcess Bz (z n) ≤ 0 := by
      have := h_geom n
      rw [hV0, mul_zero] at this
      exact this
    have h1 : |z n| ≤ Bz + lyapunovExcess Bz (z n) := abs_le_add_lyapunovExcess Bz (z n)
    linarith
  exact ⟨⟨hr_pos, hr_lt1⟩, h_step_contr, h_geom, h_bound, h_inv⟩

/-! ### 9. Required Theorem 6: `softcore_force_globally_bounded` -/

theorem softcore_force_globally_bounded
    (r_eq r_cut k_rep k_adh r : ℝ)
    (hreq : 0 < r_eq) (hcut : r_eq < r_cut)
    (hkrep : 0 ≤ k_rep) (hkadh : 0 ≤ k_adh) (hr : 0 < r) :
    |softcoreScalarForce r_eq r_cut k_rep k_adh r| ≤ max k_rep k_adh := by
  unfold softcoreScalarForce
  split_ifs with h1 h2
  · have hfrac_pos : 0 < r / r_eq := div_pos hr hreq
    have hfrac_lt1 : r / r_eq < 1 := (div_lt_one hreq).mpr h1
    have hval_nonneg : 0 ≤ k_rep * (1 - r / r_eq) := mul_nonneg hkrep (by linarith)
    rw [abs_of_nonneg hval_nonneg]
    calc
      k_rep * (1 - r / r_eq) ≤ k_rep * 1 := mul_le_mul_of_nonneg_left (by linarith) hkrep
      _ = k_rep := mul_one k_rep
      _ ≤ max k_rep k_adh := le_max_left _ _
  · have hreq_le : r_eq ≤ r := le_of_not_gt h1
    set H : ℝ := ((1 / 2 : ℝ) * (r_cut - r_eq)) ^ 2
    have hhalf_pos : 0 < (1 / 2 : ℝ) * (r_cut - r_eq) := by linarith
    have hH_pos : 0 < H := sq_pos_of_pos hhalf_pos
    have hprod_nonneg : 0 ≤ (r - r_eq) * (r_cut - r) :=
      mul_nonneg (by linarith) (by linarith)
    have hprod_le_H : (r - r_eq) * (r_cut - r) ≤ H := by
      have hid : H - (r - r_eq) * (r_cut - r) = (r - (r_eq + r_cut) / 2) ^ 2 := by
        dsimp [H]; ring
      have hsq : 0 ≤ (r - (r_eq + r_cut) / 2) ^ 2 := sq_nonneg _
      linarith
    have hratio_nonneg : 0 ≤ (k_adh / H) * (r - r_eq) * (r_cut - r) := by
      have : (k_adh / H) * (r - r_eq) * (r_cut - r) =
          (k_adh / H) * ((r - r_eq) * (r_cut - r)) := by ring
      rw [this]
      exact mul_nonneg (div_nonneg hkadh hH_pos.le) hprod_nonneg
    have hneg_eq : -(k_adh / H) * (r - r_eq) * (r_cut - r) =
        -((k_adh / H) * (r - r_eq) * (r_cut - r)) := by ring
    rw [hneg_eq, abs_neg, abs_of_nonneg hratio_nonneg]
    calc
      (k_adh / H) * (r - r_eq) * (r_cut - r) =
          (k_adh / H) * ((r - r_eq) * (r_cut - r)) := by ring
      _ ≤ (k_adh / H) * H := mul_le_mul_of_nonneg_left hprod_le_H (div_nonneg hkadh hH_pos.le)
      _ = k_adh := by field_simp [hH_pos.ne']
      _ ≤ max k_rep k_adh := le_max_right _ _
  · rw [abs_zero]
    exact le_trans hkrep (le_max_left _ _)

theorem softcore_force_default_bounded (r : ℝ) (hr : 0 < r) :
    |softcoreScalarForce r_eq_default r_cut_default k_rep_default k_adh_default r| ≤ 4 / 5 := by
  have h := softcore_force_globally_bounded r_eq_default r_cut_default k_rep_default k_adh_default r
    (by norm_num [r_eq_default]) (by norm_num [r_eq_default, r_cut_default])
    (by norm_num [k_rep_default]) (by norm_num [k_adh_default]) hr
  have hmax : max k_rep_default k_adh_default = 4 / 5 := by
    norm_num [k_rep_default, k_adh_default]
  linarith

/-! ### 10. Required Theorem 7: `two_body_repulsion_thresholds` -/

theorem two_body_repulsion_thresholds :
    (∀ dt r_eq mu k_rep r : ℝ, 0 < r_eq →
      twoBodyStep dt r_eq mu k_rep r - r_eq = twoBodyAmp dt r_eq mu k_rep * (r - r_eq)) ∧
    (∀ dt r_eq mu k_rep : ℝ, 0 < r_eq → 0 < mu → 0 < k_rep → 0 < dt →
      ((0 ≤ twoBodyAmp dt r_eq mu k_rep ∧ twoBodyAmp dt r_eq mu k_rep < 1) ↔
        dt ≤ dt_mono_pair r_eq mu k_rep) ∧
      (|twoBodyAmp dt r_eq mu k_rep| ≤ 1 ↔ dt ≤ dt_stab_pair r_eq mu k_rep) ∧
      (|twoBodyAmp dt r_eq mu k_rep| < 1 ↔ dt < dt_stab_pair r_eq mu k_rep)) ∧
    (dt_mono_pair r_eq_default mu_mech_default k_rep_default = 7 / 80 ∧
     dt_stab_pair r_eq_default mu_mech_default k_rep_default = 7 / 40 ∧
     (7 / 40 : ℝ) < dt_default ∧
     |twoBodyAmp dt_default r_eq_default mu_mech_default k_rep_default| = 13 / 7 ∧
     1 < |twoBodyAmp dt_default r_eq_default mu_mech_default k_rep_default|) := by
  refine ⟨?_, ?_, ?_⟩
  · intro dt r_eq mu k_rep r hreq
    unfold twoBodyStep twoBodyAmp
    field_simp [hreq.ne']
    ring
  · intro dt r_eq mu k_rep hreq hmu hkrep hdt
    have h2mk : 0 < 2 * mu * k_rep := by positivity
    have hmk : 0 < mu * k_rep := by positivity
    have hpos_term : 0 < (2 * dt * mu * k_rep) / r_eq := by positivity
    refine ⟨?_, ?_, ?_⟩
    · unfold twoBodyAmp dt_mono_pair
      constructor
      · intro ⟨h0, _⟩
        have h1 : (2 * dt * mu * k_rep) / r_eq ≤ 1 := by linarith
        have h2 : 2 * dt * mu * k_rep ≤ r_eq := (div_le_one hreq).mp h1
        exact (le_div_iff₀ h2mk).mpr (by linarith)
      · intro hdt_le
        have h1 : dt * (2 * mu * k_rep) ≤ r_eq := (le_div_iff₀ h2mk).mp hdt_le
        have h2 : (2 * dt * mu * k_rep) / r_eq ≤ 1 := (div_le_one hreq).mpr (by linarith)
        exact ⟨by linarith, by linarith⟩
    · unfold twoBodyAmp dt_stab_pair
      rw [abs_le]
      constructor
      · intro ⟨h0, _⟩
        have h1 : (2 * dt * mu * k_rep) / r_eq ≤ 2 := by linarith
        have h2 : 2 * dt * mu * k_rep ≤ 2 * r_eq := (div_le_iff₀ hreq).mp h1
        exact (le_div_iff₀ hmk).mpr (by linarith)
      · intro hdt_le
        have h1 : dt * (mu * k_rep) ≤ r_eq := (le_div_iff₀ hmk).mp hdt_le
        have h2 : (2 * dt * mu * k_rep) / r_eq ≤ 2 := (div_le_iff₀ hreq).mpr (by linarith)
        exact ⟨by linarith, by linarith⟩
    · unfold twoBodyAmp dt_stab_pair
      rw [abs_lt]
      constructor
      · intro ⟨h0, _⟩
        have h1 : (2 * dt * mu * k_rep) / r_eq < 2 := by linarith
        have h2 : 2 * dt * mu * k_rep < 2 * r_eq := (div_lt_iff₀ hreq).mp h1
        exact (lt_div_iff₀ hmk).mpr (by linarith)
      · intro hdt_lt
        have h1 : dt * (mu * k_rep) < r_eq := (lt_div_iff₀ hmk).mp hdt_lt
        have h2 : (2 * dt * mu * k_rep) / r_eq < 2 := (div_lt_iff₀ hreq).mpr (by linarith)
        exact ⟨by linarith, by linarith⟩
  · unfold dt_mono_pair dt_stab_pair twoBodyAmp
      dt_default r_eq_default mu_mech_default k_rep_default
    norm_num

/-! ### 11. Required Theorem 8: `hex_z6_m_point_eigenvalue_and_threshold` -/

private lemma hexBond_vals :
    hexBond 0 = (1, 0) ∧
    hexBond 1 = (1 / 2, Real.sqrt 3 / 2) ∧
    hexBond 2 = (-1 / 2, Real.sqrt 3 / 2) ∧
    hexBond 3 = (-1, 0) ∧
    hexBond 4 = (-1 / 2, -Real.sqrt 3 / 2) ∧
    hexBond 5 = (1 / 2, -Real.sqrt 3 / 2) := by
  have hcos_pi3 : Real.cos (Real.pi / 3) = 1 / 2 := Real.cos_pi_div_three
  have hsin_pi3 : Real.sin (Real.pi / 3) = Real.sqrt 3 / 2 := Real.sin_pi_div_three
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold hexBond; simp
  · unfold hexBond; simp [hcos_pi3, hsin_pi3]
  · unfold hexBond
    have harg : (((2 : Fin 6) : ℕ) : ℝ) * Real.pi / 3 = Real.pi - Real.pi / 3 := by
      norm_num; ring
    apply Prod.ext
    · change Real.cos ((((2 : Fin 6) : ℕ) : ℝ) * Real.pi / 3) = -1 / 2
      rw [harg, Real.cos_pi_sub, hcos_pi3]; ring
    · change Real.sin ((((2 : Fin 6) : ℕ) : ℝ) * Real.pi / 3) = Real.sqrt 3 / 2
      rw [harg, Real.sin_pi_sub, hsin_pi3]
  · unfold hexBond
    have harg : (((3 : Fin 6) : ℕ) : ℝ) * Real.pi / 3 = Real.pi := by norm_num
    apply Prod.ext
    · change Real.cos ((((3 : Fin 6) : ℕ) : ℝ) * Real.pi / 3) = -1
      rw [harg, Real.cos_pi]
    · change Real.sin ((((3 : Fin 6) : ℕ) : ℝ) * Real.pi / 3) = 0
      rw [harg, Real.sin_pi]
  · unfold hexBond
    have harg : (((4 : Fin 6) : ℕ) : ℝ) * Real.pi / 3 = Real.pi / 3 + Real.pi := by
      norm_num; ring
    apply Prod.ext
    · change Real.cos ((((4 : Fin 6) : ℕ) : ℝ) * Real.pi / 3) = -1 / 2
      rw [harg, Real.cos_add_pi, hcos_pi3]; ring
    · change Real.sin ((((4 : Fin 6) : ℕ) : ℝ) * Real.pi / 3) = -Real.sqrt 3 / 2
      rw [harg, Real.sin_add_pi, hsin_pi3]; ring
  · unfold hexBond
    have harg : (((5 : Fin 6) : ℕ) : ℝ) * Real.pi / 3 = 2 * Real.pi - Real.pi / 3 := by
      norm_num; ring
    apply Prod.ext
    · change Real.cos ((((5 : Fin 6) : ℕ) : ℝ) * Real.pi / 3) = 1 / 2
      rw [harg, Real.cos_two_pi_sub, hcos_pi3]
    · change Real.sin ((((5 : Fin 6) : ℕ) : ℝ) * Real.pi / 3) = -Real.sqrt 3 / 2
      rw [harg, Real.sin_two_pi_sub, hsin_pi3]; ring

theorem hex_z6_m_point_eigenvalue_and_threshold :
    (∀ (r_eq mu k_rep : ℝ), 0 < r_eq → 0 < mu → 0 < k_rep →
      let kappa := kappaSp r_eq mu k_rep
      let qStar := mPointQStar r_eq
      hexDynamicalMatrix kappa r_eq qStar 0 0 = 2 * kappa ∧
      hexDynamicalMatrix kappa r_eq qStar 0 1 = 0 ∧
      hexDynamicalMatrix kappa r_eq qStar 1 0 = 0 ∧
      hexDynamicalMatrix kappa r_eq qStar 1 1 = 6 * kappa) ∧
    (∀ (r_eq mu k_rep : ℝ) (q v : ℝ × ℝ),
      0 < r_eq → 0 < mu → 0 < k_rep → v.1 ^ 2 + v.2 ^ 2 = 1 →
      let kappa := kappaSp r_eq mu k_rep
      0 ≤ ∑ i : Fin 2, ∑ j : Fin 2,
          vecComp v i * hexDynamicalMatrix kappa r_eq q i j * vecComp v j ∧
      ∑ i : Fin 2, ∑ j : Fin 2,
          vecComp v i * hexDynamicalMatrix kappa r_eq q i j * vecComp v j ≤ 6 * kappa) ∧
    (dt_stab_hex r_eq_default mu_mech_default k_rep_default = 7 / 120 ∧
     dt_mono_hex r_eq_default mu_mech_default k_rep_default = 7 / 240 ∧
     let dt_mech := dt_default / (M_mech_default : ℝ)
     let kappa_def := kappaSp r_eq_default mu_mech_default k_rep_default
     dt_mech < 7 / 120 ∧
     |1 - dt_mech * (2 * kappa_def)| = 3 / 7 ∧
     |1 - dt_mech * (2 * kappa_def)| < 1 ∧
     |1 - dt_mech * (6 * kappa_def)| = 5 / 7 ∧
     |1 - dt_mech * (6 * kappa_def)| < 1 ∧
     |1 - dt_default * (6 * kappa_def)| = 53 / 7 ∧
     1 < |1 - dt_default * (6 * kappa_def)|) := by
  have hsqrt3_pos : 0 < Real.sqrt 3 := Real.sqrt_pos.mpr (by norm_num)
  have hsqrt3_sq : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  rcases hexBond_vals with ⟨hb0, hb1, hb2, hb3, hb4, hb5⟩
  refine ⟨?_, ?_, ?_⟩
  · intro r_eq mu k_rep hreq _ _ kappa qStar
    have harg_pos : r_eq * (2 * Real.pi / (Real.sqrt 3 * r_eq) * (Real.sqrt 3 / 2)) = Real.pi := by
      field_simp [hreq.ne', hsqrt3_pos.ne']
    have harg_neg : r_eq * (2 * Real.pi / (Real.sqrt 3 * r_eq) * (-Real.sqrt 3 / 2)) = -Real.pi := by
      field_simp [hreq.ne', hsqrt3_pos.ne']
    have hcos_neg_pi : Real.cos (-Real.pi) = -1 := by rw [Real.cos_neg, Real.cos_pi]
    have hsum_00 :
        hexDynamicalMatrix kappa r_eq qStar 0 0 = 2 * kappa := by
      dsimp [qStar]
      unfold hexDynamicalMatrix mPointQStar
      rw [Fin.sum_univ_six, hb0, hb1, hb2, hb3, hb4, hb5]
      simp only [vecComp, mul_zero, zero_mul, add_zero, zero_add,
        harg_pos, harg_neg, hcos_neg_pi, Real.cos_zero, Real.cos_pi]
      ring
    have hsum_01 :
        hexDynamicalMatrix kappa r_eq qStar 0 1 = 0 := by
      dsimp [qStar]
      unfold hexDynamicalMatrix mPointQStar
      rw [Fin.sum_univ_six, hb0, hb1, hb2, hb3, hb4, hb5]
      simp only [vecComp, mul_zero, zero_mul, add_zero, zero_add,
        harg_pos, harg_neg, hcos_neg_pi, Real.cos_zero, Real.cos_pi]
      ring
    have hsum_10 :
        hexDynamicalMatrix kappa r_eq qStar 1 0 = 0 := by
      dsimp [qStar]
      unfold hexDynamicalMatrix mPointQStar
      rw [Fin.sum_univ_six, hb0, hb1, hb2, hb3, hb4, hb5]
      simp only [vecComp, mul_zero, zero_mul, add_zero, zero_add,
        harg_pos, harg_neg, hcos_neg_pi, Real.cos_zero, Real.cos_pi]
      ring
    have hsum_11 :
        hexDynamicalMatrix kappa r_eq qStar 1 1 = 6 * kappa := by
      dsimp [qStar]
      unfold hexDynamicalMatrix mPointQStar
      rw [Fin.sum_univ_six, hb0, hb1, hb2, hb3, hb4, hb5]
      simp only [vecComp, mul_zero, zero_mul, add_zero, zero_add,
        harg_pos, harg_neg, hcos_neg_pi, Real.cos_zero, Real.cos_pi]
      ring_nf
      rw [hsqrt3_sq]
      ring
    exact ⟨hsum_00, hsum_01, hsum_10, hsum_11⟩
  · intro r_eq mu k_rep q v hreq hmu hkrep hv_unit kappa
    have hkappa_pos : 0 < kappa := by dsimp [kappa, kappaSp]; positivity
    have hquad_rewrite :
        ∑ i : Fin 2, ∑ j : Fin 2,
          vecComp v i * hexDynamicalMatrix kappa r_eq q i j * vecComp v j =
        kappa * ∑ a : Fin 6,
          (1 - Real.cos (r_eq * (q.1 * (hexBond a).1 + q.2 * (hexBond a).2))) *
            (v.1 * (hexBond a).1 + v.2 * (hexBond a).2) ^ 2 := by
      unfold hexDynamicalMatrix
      simp only [Fin.sum_univ_two, vecComp, Fin.sum_univ_six]
      ring
    rw [hquad_rewrite]
    have hterm_nonneg : ∀ a : Fin 6,
        0 ≤ (1 - Real.cos (r_eq * (q.1 * (hexBond a).1 + q.2 * (hexBond a).2))) *
          (v.1 * (hexBond a).1 + v.2 * (hexBond a).2) ^ 2 := by
      intro a
      have hcos_le : Real.cos (r_eq * (q.1 * (hexBond a).1 + q.2 * (hexBond a).2)) ≤ 1 :=
        Real.cos_le_one _
      exact mul_nonneg (by linarith) (sq_nonneg _)
    have hterm_le : ∀ a : Fin 6,
        (1 - Real.cos (r_eq * (q.1 * (hexBond a).1 + q.2 * (hexBond a).2))) *
          (v.1 * (hexBond a).1 + v.2 * (hexBond a).2) ^ 2 ≤
        2 * (v.1 * (hexBond a).1 + v.2 * (hexBond a).2) ^ 2 := by
      intro a
      have hcos_ge : -1 ≤ Real.cos (r_eq * (q.1 * (hexBond a).1 + q.2 * (hexBond a).2)) :=
        Real.neg_one_le_cos _
      exact mul_le_mul_of_nonneg_right (by linarith) (sq_nonneg _)
    have hsum_proj :
        ∑ a : Fin 6, (v.1 * (hexBond a).1 + v.2 * (hexBond a).2) ^ 2 = 3 := by
      rw [Fin.sum_univ_six, hb0, hb1, hb2, hb3, hb4, hb5]
      dsimp
      have halg :
          (v.1 * 1 + v.2 * 0) ^ 2 +
          (v.1 * (1 / 2) + v.2 * (Real.sqrt 3 / 2)) ^ 2 +
          (v.1 * (-1 / 2) + v.2 * (Real.sqrt 3 / 2)) ^ 2 +
          (v.1 * (-1) + v.2 * 0) ^ 2 +
          (v.1 * (-1 / 2) + v.2 * (-Real.sqrt 3 / 2)) ^ 2 +
          (v.1 * (1 / 2) + v.2 * (-Real.sqrt 3 / 2)) ^ 2 =
          3 * v.1 ^ 2 + Real.sqrt 3 ^ 2 * v.2 ^ 2 := by ring
      rw [halg, hsqrt3_sq]
      linarith
    constructor
    · exact mul_nonneg hkappa_pos.le (Finset.sum_nonneg (fun a _ => hterm_nonneg a))
    · have hsum_le :
          ∑ a : Fin 6,
            (1 - Real.cos (r_eq * (q.1 * (hexBond a).1 + q.2 * (hexBond a).2))) *
              (v.1 * (hexBond a).1 + v.2 * (hexBond a).2) ^ 2 ≤
          2 * ∑ a : Fin 6, (v.1 * (hexBond a).1 + v.2 * (hexBond a).2) ^ 2 := by
        rw [Finset.mul_sum]
        exact Finset.sum_le_sum (fun a _ => hterm_le a)
      rw [hsum_proj] at hsum_le
      nlinarith
  · unfold dt_stab_hex dt_mono_hex kappaSp
      r_eq_default mu_mech_default k_rep_default dt_default M_mech_default
    norm_num

/-! ### 12. Required Theorem 9: `biomass_debris_unit_interval` -/

theorem biomass_debris_unit_interval
    (dt r_prol r_death eta_deb lambda_clr w d : ℝ) :
    (0 ≤ biomassPre dt r_prol r_death w ∧ biomassPre dt r_prol r_death w ≤ 1) ∧
    (0 ≤ debrisNext dt eta_deb lambda_clr r_death w d ∧
      debrisNext dt eta_deb lambda_clr r_death w d ≤ 1) ∧
    (0 ≤ clamp01 (biomassPre dt r_prol r_death w + debrisNext dt eta_deb lambda_clr r_death w d) ∧
      clamp01 (biomassPre dt r_prol r_death w + debrisNext dt eta_deb lambda_clr r_death w d) ≤ 1) := by
  exact ⟨clamp01_bounds _, clamp01_bounds _, clamp01_bounds _⟩

/-! ### 13. Required Theorem 10: `mitosis_exact_mass_conservation` -/

lemma mitosisWPost_parent {N k : ℕ} (w_pre : Fin N → ℝ) (p v : Fin k → Fin N) (j : Fin k) :
    mitosisWPost w_pre p v (p j) = w_pre (p j) / 2 := by
  classical
  unfold mitosisWPost
  split_ifs with hp_ex _hv_ex
  · rfl
  · exact absurd ⟨j, rfl⟩ hp_ex
  · exact absurd ⟨j, rfl⟩ hp_ex

lemma mitosisWPost_vacant {N k : ℕ} (w_pre : Fin N → ℝ) (p v : Fin k → Fin N)
    (hv : Function.Injective v) (hpv : ∀ i j, p i ≠ v j) (j : Fin k) :
    mitosisWPost w_pre p v (v j) = w_pre (p j) / 2 := by
  classical
  unfold mitosisWPost
  split_ifs with hp_ex hv_ex
  · obtain ⟨i, hi⟩ := hp_ex
    exact absurd hi (hpv i j)
  · rw [hv (Classical.choose_spec hv_ex)]
  · exact absurd ⟨j, rfl⟩ hv_ex

lemma mitosisWPost_other {N k : ℕ} (w_pre : Fin N → ℝ) (p v : Fin k → Fin N)
    {i : Fin N} (hp_no : ∀ j, p j ≠ i) (hv_no : ∀ j, v j ≠ i) :
    mitosisWPost w_pre p v i = w_pre i := by
  classical
  unfold mitosisWPost
  split_ifs with hp_ex hv_ex
  · obtain ⟨j, hj⟩ := hp_ex
    exact absurd hj (hp_no j)
  · obtain ⟨j, hj⟩ := hv_ex
    exact absurd hj (hv_no j)
  · rfl

lemma mitosisDPost_vacant {N k : ℕ} (d_pre : Fin N → ℝ) (v : Fin k → Fin N) (j : Fin k) :
    mitosisDPost d_pre v (v j) = 0 := by
  classical
  unfold mitosisDPost
  split_ifs with hv_ex
  · rfl
  · exact absurd ⟨j, rfl⟩ hv_ex

theorem mitosis_exact_mass_conservation
    (N k : ℕ) (w_pre d_pre : Fin N → ℝ) (p v : Fin k → Fin N)
    (hp : Function.Injective p) (hv : Function.Injective v)
    (hpv : ∀ i j, p i ≠ v j) (hvac : ∀ j, w_pre (v j) = 0 ∧ d_pre (v j) = 0) :
    let w_post := mitosisWPost w_pre p v
    let d_post := mitosisDPost d_pre v
    (∀ j, w_post (p j) = w_pre (p j) / 2 ∧ w_post (v j) = w_pre (p j) / 2 ∧ d_post (v j) = 0) ∧
    (∀ i, w_pre i / 2 + w_pre i / 2 = w_pre i) ∧
    ((∀ i, 0 ≤ w_pre i ∧ w_pre i ≤ 1) → ∀ i, 0 ≤ w_post i ∧ w_post i ≤ 1) ∧
    (∑ i : Fin N, w_post i = ∑ i : Fin N, w_pre i) ∧
    (∑ i : Fin N, d_post i = ∑ i : Fin N, d_pre i) ∧
    (∑ i : Fin N, (w_post i + d_post i) = ∑ i : Fin N, (w_pre i + d_pre i)) := by
  classical
  intro w_post d_post
  have hrules : ∀ j, w_post (p j) = w_pre (p j) / 2 ∧
      w_post (v j) = w_pre (p j) / 2 ∧ d_post (v j) = 0 := by
    intro j
    exact ⟨mitosisWPost_parent w_pre p v j,
      mitosisWPost_vacant w_pre p v hv hpv j,
      mitosisDPost_vacant d_pre v j⟩
  have hhalf : ∀ i, w_pre i / 2 + w_pre i / 2 = w_pre i := fun i => by ring
  have hbox : (∀ i, 0 ≤ w_pre i ∧ w_pre i ≤ 1) → ∀ i, 0 ≤ w_post i ∧ w_post i ≤ 1 := by
    intro hw i
    dsimp [w_post, mitosisWPost]
    split_ifs with h1 h2
    · obtain ⟨hi0, hi1⟩ := hw i
      constructor <;> linarith
    · obtain ⟨hp0, hp1⟩ := hw (p (Classical.choose h2))
      constructor <;> linarith
    · exact hw i
  have hw_point : ∀ i : Fin N,
      w_post i = w_pre i +
        (∑ j : Fin k, if v j = i then w_pre (p j) / 2 else 0) -
        (∑ j : Fin k, if p j = i then w_pre (p j) / 2 else 0) := by
    intro i
    dsimp [w_post, mitosisWPost]
    split_ifs with hp_ex hv_ex
    · obtain ⟨j0, hj0⟩ := hp_ex
      have hv_zero : (∑ j : Fin k, if v j = i then w_pre (p j) / 2 else 0) = 0 := by
        apply Finset.sum_eq_zero
        intro j _
        split_ifs with hvj
        · exact absurd (hj0.trans hvj.symm) (hpv j0 j)
        · rfl
      have hp_val : (∑ j : Fin k, if p j = i then w_pre (p j) / 2 else 0) = w_pre i / 2 := by
        rw [Finset.sum_eq_single j0]
        · split_ifs
          · rw [hj0]
        · intro j _ hne
          split_ifs with hpi
          · exact absurd (hp (hpi.trans hj0.symm)) hne
          · rfl
        · intro hmem
          exact absurd (Finset.mem_univ j0) hmem
      rw [hv_zero, hp_val]
      ring
    · have hp_zero : (∑ j : Fin k, if p j = i then w_pre (p j) / 2 else 0) = 0 := by
        apply Finset.sum_eq_zero
        intro j _
        split_ifs with hpj
        · exact absurd ⟨j, hpj⟩ hp_ex
        · rfl
      set j0 := Classical.choose hv_ex
      have hj0 : v j0 = i := Classical.choose_spec hv_ex
      have hw_i0 : w_pre i = 0 := by
        rw [← hj0]
        exact (hvac j0).1
      have hv_val : (∑ j : Fin k, if v j = i then w_pre (p j) / 2 else 0) = w_pre (p j0) / 2 := by
        rw [Finset.sum_eq_single j0]
        · split_ifs
          · rfl
        · intro j _ hne
          split_ifs with hvi
          · exact absurd (hv (hvi.trans hj0.symm)) hne
          · rfl
        · intro hmem
          exact absurd (Finset.mem_univ j0) hmem
      rw [hv_val, hp_zero, hw_i0]
      ring
    · have hp_zero : (∑ j : Fin k, if p j = i then w_pre (p j) / 2 else 0) = 0 := by
        apply Finset.sum_eq_zero
        intro j _
        split_ifs with hpj
        · exact absurd ⟨j, hpj⟩ hp_ex
        · rfl
      have hv_zero : (∑ j : Fin k, if v j = i then w_pre (p j) / 2 else 0) = 0 := by
        apply Finset.sum_eq_zero
        intro j _
        split_ifs with hvj
        · exact absurd ⟨j, hvj⟩ hv_ex
        · rfl
      rw [hv_zero, hp_zero]
      ring
  have hw_sum : ∑ i : Fin N, w_post i = ∑ i : Fin N, w_pre i := by
    have hrewrite :
        ∑ i : Fin N, w_post i =
          ∑ i : Fin N, (w_pre i +
            (∑ j : Fin k, if v j = i then w_pre (p j) / 2 else 0) -
            (∑ j : Fin k, if p j = i then w_pre (p j) / 2 else 0)) :=
      Finset.sum_congr rfl (fun i _ => hw_point i)
    rw [hrewrite, Finset.sum_sub_distrib, Finset.sum_add_distrib]
    have hv_swap :
        ∑ i : Fin N, ∑ j : Fin k, (if v j = i then w_pre (p j) / 2 else 0) =
          ∑ j : Fin k, w_pre (p j) / 2 := by
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro j _
      simp
    have hp_swap :
        ∑ i : Fin N, ∑ j : Fin k, (if p j = i then w_pre (p j) / 2 else 0) =
          ∑ j : Fin k, w_pre (p j) / 2 := by
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro j _
      simp
    rw [hv_swap, hp_swap]
    ring
  have hd_point : ∀ i : Fin N, d_post i = d_pre i := by
    intro i
    dsimp [d_post, mitosisDPost]
    split_ifs with hv_ex
    · obtain ⟨j, hj⟩ := hv_ex
      rw [← hj]
      exact (hvac j).2.symm
    · rfl
  have hd_sum : ∑ i : Fin N, d_post i = ∑ i : Fin N, d_pre i :=
    Finset.sum_congr rfl (fun i _ => hd_point i)
  have htot_sum : ∑ i : Fin N, (w_post i + d_post i) = ∑ i : Fin N, (w_pre i + d_pre i) := by
    rw [Finset.sum_add_distrib, Finset.sum_add_distrib, hw_sum, hd_sum]
  exact ⟨hrules, hhalf, hbox, hw_sum, hd_sum, htot_sum⟩

/-! ### 14. Required Theorem 11: `mitosis_preserves_latent_bound` -/

theorem mitosis_preserves_latent_bound
    (N k dz : ℕ) (B : ℝ) (z_pre : Fin N → Fin dz → ℝ) (p v : Fin k → Fin N)
    (hv : Function.Injective v) (hpv : ∀ i j, p i ≠ v j)
    (hb : ∀ i c, |z_pre i c| ≤ B) :
    let z_post := mitosisZPost z_pre p v
    (∀ j, z_post (v j) = z_pre (p j)) ∧
    (∀ i, (∀ j, v j ≠ i) → z_post i = z_pre i) ∧
    (∀ i c, |z_post i c| ≤ B) := by
  classical
  let _ := hpv
  intro z_post
  have h_vac : ∀ j, z_post (v j) = z_pre (p j) := by
    intro j
    dsimp [z_post, mitosisZPost]
    split_ifs with hv_ex
    · rw [hv (Classical.choose_spec hv_ex)]
    · exact absurd ⟨j, rfl⟩ hv_ex
  have h_oth : ∀ i, (∀ j, v j ≠ i) → z_post i = z_pre i := by
    intro i hi
    dsimp [z_post, mitosisZPost]
    split_ifs with hv_ex
    · obtain ⟨j, hj⟩ := hv_ex
      exact absurd hj (hi j)
    · rfl
  have h_bnd : ∀ i c, |z_post i c| ≤ B := by
    intro i c
    dsimp [z_post, mitosisZPost]
    split_ifs with hv_ex
    · exact hb (p (Classical.choose hv_ex)) c
    · exact hb i c
  exact ⟨h_vac, h_oth, h_bnd⟩

#print axioms latent_phase1_monotone_contraction
#print axioms latent_phase2_inflated_contraction
#print axioms latent_phase3_divergence_counterexample
#print axioms unconstrained_latent_linear_drift
#print axioms exp_euler_unconditional_invariance_and_contraction
#print axioms softcore_force_globally_bounded
#print axioms softcore_force_default_bounded
#print axioms two_body_repulsion_thresholds
#print axioms hex_z6_m_point_eigenvalue_and_threshold
#print axioms biomass_debris_unit_interval
#print axioms mitosis_exact_mass_conservation
#print axioms mitosis_preserves_latent_bound

end TANTissue.DynamicsStability
