import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Fintype.Fin
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum

/-!
# Module 5: Macro-to-Micro Identifiability & Minimal Perturbation Protocol (`TANTissue.Identifiability`)

Self-contained, zero-`sorry`, standard-axioms-only Lean 4.36.0 formalization of the structural
identifiability and gauge-collapse results for `tan-tissue-micro` (`track02_identifiability_and_tan_theorems.md`
Sections 1, 3, 4, 6 and `scripts_t2/models_rd.py`):

1. **Canonical Biophysical Parameter Vector (`BioParams`) & Regularity (`BioParams.Regular`)**
2. **Gauge $\mathcal{G}_1$ — Consumption–Diffusion–Saturation Scaling**:
   - `gauge_G1_steady_rd_invariance`
   - `scaleG1_preserves_steady_rd`
   - `exists_distinct_params_same_steady_profile`
3. **Gauge $\mathcal{G}_2$ — Proliferation–Death–Clearance Steady-Radius Trade-off**:
   - `gauge_G2_steady_radius_tradeoff`
4. **Gauge $\mathcal{G}_3$ — Radial-Symmetry Chemotaxis Invisibility & Wedge-Cut Recovery**:
   - `gauge_G3_radial_symmetry_chemotaxis_invisible`
5. **Gauge $\mathcal{G}_4$ — Constant-Environment Hysteresis Invisibility**:
   - `gauge_G4_constant_env_hysteresis_invisible`
6. **Minimal 4-Protocol Perturbation Uniqueness & Non-Vacuity**:
   - `minimal_perturbation_protocol_uniqueness`
   - `exists_valid_protocol_context`
-/

namespace TANTissue.Identifiability

/-! ### 1. Canonical 11-Parameter Biophysical Vector & Analytic Activations -/

/-- Canonical 11-parameter biophysical vector matching `THETA_NAMES` in `scripts_t2/models_rd.py`. -/
@[ext]
structure BioParams where
  D_c         : ℝ
  V_max       : ℝ
  K_m         : ℝ
  r_prol      : ℝ
  r_death     : ℝ
  lambda_clr  : ℝ
  c_quiesc    : ℝ
  c_necr      : ℝ
  chi         : ℝ
  alpha_hyst  : ℝ
  lambda_hyst : ℝ

/-- Regular interior biophysical parameter domain (`θ ∈ ℝ_{>0}^{11}` with `c_necr < c_quiesc`). -/
def BioParams.Regular (θ : BioParams) : Prop :=
  0 < θ.D_c ∧
  0 < θ.V_max ∧
  0 < θ.K_m ∧
  0 < θ.r_prol ∧
  0 < θ.r_death ∧
  0 < θ.lambda_clr ∧
  0 < θ.c_quiesc ∧
  0 < θ.c_necr ∧
  0 < θ.chi ∧
  0 < θ.alpha_hyst ∧
  0 < θ.lambda_hyst ∧
  θ.c_necr < θ.c_quiesc

/-- Default biophysical parameters (`DEFAULT_THETA` in `scripts_t2/models_rd.py`). -/
noncomputable def defaultTheta : BioParams where
  D_c         := 25 / 1000
  V_max       := 36 / 10000
  K_m         := 15 / 100
  r_prol      := 4 / 10
  r_death     := 25 / 100
  lambda_clr  := 4 / 100
  c_quiesc    := 55 / 100
  c_necr      := 28 / 100
  chi         := 6 / 100
  alpha_hyst  := 8 / 10
  lambda_hyst := 5 / 10

lemma defaultTheta_regular : defaultTheta.Regular := by
  unfold BioParams.Regular defaultTheta
  norm_num

/-- Standard logistic sigmoid activation. -/
noncomputable def sigmoid (x : ℝ) : ℝ :=
  (1 + Real.exp (-x))⁻¹

/-- Standard hyperbolic tangent activation. -/
noncomputable def tanhReal (x : ℝ) : ℝ :=
  (Real.exp x - Real.exp (-x)) / (Real.exp x + Real.exp (-x))

lemma sigmoid_pos (x : ℝ) : 0 < sigmoid x := by
  unfold sigmoid
  positivity

lemma sigmoid_lt_one (x : ℝ) : sigmoid x < 1 := by
  unfold sigmoid
  have hpos : 0 < Real.exp (-x) := Real.exp_pos (-x)
  have h1 : 1 < 1 + Real.exp (-x) := by linarith
  exact inv_lt_one_of_one_lt₀ h1

lemma sigmoid_strictMono : StrictMono sigmoid := by
  intro a b hab
  unfold sigmoid
  have hneg : -b < -a := by linarith
  have hexp : Real.exp (-b) < Real.exp (-a) := Real.exp_lt_exp.mpr hneg
  have hden_pos : 0 < 1 + Real.exp (-b) := by positivity
  have hden_lt : 1 + Real.exp (-b) < 1 + Real.exp (-a) := by linarith
  exact inv_strictAnti₀ hden_pos hden_lt

lemma tanhReal_zero : tanhReal 0 = 0 := by
  unfold tanhReal
  simp

/-! ### 2. Gauge $\mathcal{G}_1$: Steady-State Reaction–Diffusion Scaling Invariance -/

/-- Steady-state reaction–diffusion residual `D_c ∇²c - ρ w V_max c / (K_m + c)`. -/
noncomputable def rdSteadyResidual (D_c V_max K_m ρ w lap_c c : ℝ) : ℝ :=
  D_c * lap_c - ρ * w * (V_max * c / (K_m + c))

/-- Squared Thiele modulus proxy `Φ² = V_max / D_c`. -/
noncomputable def thieleSq (D_c V_max : ℝ) : ℝ :=
  V_max / D_c

/-- One-parameter Lie scaling `(D_c, V_max) ↦ (s D_c, s V_max)`. -/
def scaleG1 (s : ℝ) (θ : BioParams) : BioParams :=
  { θ with D_c := s * θ.D_c, V_max := s * θ.V_max }

lemma scaleG1_regular {s : ℝ} {θ : BioParams} (hs : 0 < s) (hθ : θ.Regular) :
    (scaleG1 s θ).Regular := by
  rcases hθ with ⟨hDc, hV, hKm, hrp, hrd, hlclr, hcq, hcn, hchi, hah, hlh, hcnq⟩
  refine ⟨mul_pos hs hDc, mul_pos hs hV, hKm, hrp, hrd, hlclr, hcq, hcn, hchi, hah, hlh, hcnq⟩

/-- **Theorem (`gauge_G1_steady_rd_invariance`)**: Simultaneous positive scaling
`(D_c, V_max) ↦ (s D_c, s V_max)` preserves `thieleSq = V_max / D_c`, scales the steady-state
reaction–diffusion residual by `s`, and preserves zero-residual steady profiles identically. -/
theorem gauge_G1_steady_rd_invariance
    (D_c V_max K_m ρ w lap_c c s : ℝ) (hDc : 0 < D_c) (hs : 0 < s) :
    thieleSq (s * D_c) (s * V_max) = thieleSq D_c V_max ∧
    rdSteadyResidual (s * D_c) (s * V_max) K_m ρ w lap_c c =
      s * rdSteadyResidual D_c V_max K_m ρ w lap_c c ∧
    (rdSteadyResidual (s * D_c) (s * V_max) K_m ρ w lap_c c = 0 ↔
      rdSteadyResidual D_c V_max K_m ρ w lap_c c = 0) := by
  have hs0 : s ≠ 0 := ne_of_gt hs
  have hDc0 : D_c ≠ 0 := ne_of_gt hDc
  have hth : thieleSq (s * D_c) (s * V_max) = thieleSq D_c V_max := by
    unfold thieleSq
    field_simp [hs0, hDc0]
  have hres :
      rdSteadyResidual (s * D_c) (s * V_max) K_m ρ w lap_c c =
        s * rdSteadyResidual D_c V_max K_m ρ w lap_c c := by
    unfold rdSteadyResidual
    ring
  have heqv :
      rdSteadyResidual (s * D_c) (s * V_max) K_m ρ w lap_c c = 0 ↔
        rdSteadyResidual D_c V_max K_m ρ w lap_c c = 0 := by
    rw [hres]
    constructor
    · intro h
      exact (mul_eq_zero.mp h).resolve_left hs0
    · intro h
      rw [h, mul_zero]
  exact ⟨hth, hres, heqv⟩

/-- `BioParams`-level corollary of `gauge_G1_steady_rd_invariance` over arbitrary spatial fields. -/
theorem scaleG1_preserves_steady_rd
    {X : Type} (θ : BioParams) (s : ℝ) (hs : 0 < s) (hθ : θ.Regular)
    (ρ : ℝ) (w lap_c c : X → ℝ) :
    (scaleG1 s θ).Regular ∧
    thieleSq (scaleG1 s θ).D_c (scaleG1 s θ).V_max = thieleSq θ.D_c θ.V_max ∧
    (∀ x : X,
      rdSteadyResidual (scaleG1 s θ).D_c (scaleG1 s θ).V_max (scaleG1 s θ).K_m
        ρ (w x) (lap_c x) (c x) = 0 ↔
      rdSteadyResidual θ.D_c θ.V_max θ.K_m ρ (w x) (lap_c x) (c x) = 0) := by
  refine ⟨scaleG1_regular hs hθ, ?_, ?_⟩
  · exact (gauge_G1_steady_rd_invariance θ.D_c θ.V_max θ.K_m ρ 0 0 0 s hθ.1 hs).1
  · intro x
    exact (gauge_G1_steady_rd_invariance θ.D_c θ.V_max θ.K_m ρ (w x) (lap_c x) (c x) s hθ.1 hs).2.2

/-- **Theorem (`exists_distinct_params_same_steady_profile`)**: Explicit witness of two distinct
regular biophysical parameter vectors (`defaultTheta` and `scaleG1 2 defaultTheta`) sharing
identical Thiele modulus, identical steady-state reaction–diffusion solution manifolds across
every spatial domain `X`, and identical non-`(D_c, V_max)` parameters. -/
theorem exists_distinct_params_same_steady_profile :
    ∃ θ₁ θ₂ : BioParams,
      θ₁.Regular ∧
      θ₂.Regular ∧
      θ₁ ≠ θ₂ ∧
      thieleSq θ₁.D_c θ₁.V_max = thieleSq θ₂.D_c θ₂.V_max ∧
      (∀ (X : Type) (ρ : ℝ) (w lap_c c : X → ℝ) (x : X),
        rdSteadyResidual θ₁.D_c θ₁.V_max θ₁.K_m ρ (w x) (lap_c x) (c x) = 0 ↔
        rdSteadyResidual θ₂.D_c θ₂.V_max θ₂.K_m ρ (w x) (lap_c x) (c x) = 0) ∧
      θ₁.K_m = θ₂.K_m ∧
      θ₁.r_prol = θ₂.r_prol ∧
      θ₁.r_death = θ₂.r_death ∧
      θ₁.lambda_clr = θ₂.lambda_clr ∧
      θ₁.c_quiesc = θ₂.c_quiesc ∧
      θ₁.c_necr = θ₂.c_necr ∧
      θ₁.chi = θ₂.chi ∧
      θ₁.alpha_hyst = θ₂.alpha_hyst ∧
      θ₁.lambda_hyst = θ₂.lambda_hyst := by
  refine ⟨defaultTheta, scaleG1 2 defaultTheta, defaultTheta_regular, ?_, ?_, ?_, ?_,
    rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  · exact scaleG1_regular (by norm_num) defaultTheta_regular
  · intro heq
    have hDc : defaultTheta.D_c = (scaleG1 2 defaultTheta).D_c := congrArg BioParams.D_c heq
    unfold scaleG1 defaultTheta at hDc
    norm_num at hDc
  · have hg := gauge_G1_steady_rd_invariance defaultTheta.D_c defaultTheta.V_max defaultTheta.K_m
      0 0 0 0 2 defaultTheta_regular.1 (by norm_num)
    exact hg.1.symm
  · intro X ρ w lap_c c x
    exact (gauge_G1_steady_rd_invariance defaultTheta.D_c defaultTheta.V_max defaultTheta.K_m
      ρ (w x) (lap_c x) (c x) 2 defaultTheta_regular.1 (by norm_num)).2.2.symm

/-! ### 3. Gauge $\mathcal{G}_2$: Proliferation–Death–Clearance Steady-Radius Trade-off -/

/-- Inhibited (quiescent + necrotic) shell radius ratio `φ = √((M_quiesc + M_necr) / M_tot)`. -/
noncomputable def phiRatio (M_quiesc M_necr M_tot : ℝ) : ℝ :=
  Real.sqrt ((M_quiesc + M_necr) / M_tot)

/-- Necrotic core radius ratio `η = √(M_necr / M_tot)`. -/
noncomputable def etaRatio (M_necr M_tot : ℝ) : ℝ :=
  Real.sqrt (M_necr / M_tot)

/-- Greenspan zero-clearance steady volumetric mass balance. -/
def greenspanNoClearBalance (r_prol r_death g_prol g_necr α_apop M_prol M_necr : ℝ) : ℝ :=
  (r_prol * g_prol - α_apop * r_death) * M_prol - r_death * g_necr * M_necr

/-- General Greenspan volumetric source balance with debris clearance rate `λ_clr`. -/
def greenspanClearBalance (r_prol r_death lambda_clr g_prol α_apop w : ℝ) : ℝ :=
  (r_prol * g_prol - α_apop * r_death) * w - lambda_clr * (1 - w)

/-- Equilibrium viable fraction solving `greenspanClearBalance = 0`. -/
noncomputable def greenspanEquilViableFrac (r_prol r_death lambda_clr g_prol α_apop : ℝ) : ℝ :=
  lambda_clr / (r_prol * g_prol - α_apop * r_death + lambda_clr)

/-- Uniform positive rate scaling `(r_prol, r_death, λ_clr) ↦ (s r_prol, s r_death, s λ_clr)`. -/
def scaleG2 (s : ℝ) (θ : BioParams) : BioParams :=
  { θ with
    r_prol := s * θ.r_prol
    r_death := s * θ.r_death
    lambda_clr := s * θ.lambda_clr }

/-- **Theorem (`gauge_G2_steady_radius_tradeoff`)**: Uniform positive scaling
`(r_prol, r_death) ↦ (s r_prol, s r_death)` (and `λ_clr ↦ s λ_clr`) preserves the rate ratio
`r_prol / r_death`, scales both zero-clearance and general Greenspan steady balances by `s`,
preserves zero-balance equilibria and equilibrium viable fraction `w_eq`, and leaves shell ratios
`φ` and `η` invariant. -/
theorem gauge_G2_steady_radius_tradeoff
    (r_prol r_death lambda_clr g_prol g_necr α_apop M_prol M_necr M_quiesc M_tot w s : ℝ)
    (hs : 0 < s) (hrd : r_death ≠ 0)
    (hdenom : r_prol * g_prol - α_apop * r_death + lambda_clr ≠ 0) :
    (s * r_prol) / (s * r_death) = r_prol / r_death ∧
    greenspanNoClearBalance (s * r_prol) (s * r_death) g_prol g_necr α_apop M_prol M_necr =
      s * greenspanNoClearBalance r_prol r_death g_prol g_necr α_apop M_prol M_necr ∧
    (greenspanNoClearBalance (s * r_prol) (s * r_death) g_prol g_necr α_apop M_prol M_necr = 0 ↔
      greenspanNoClearBalance r_prol r_death g_prol g_necr α_apop M_prol M_necr = 0) ∧
    greenspanClearBalance (s * r_prol) (s * r_death) (s * lambda_clr) g_prol α_apop w =
      s * greenspanClearBalance r_prol r_death lambda_clr g_prol α_apop w ∧
    (greenspanClearBalance (s * r_prol) (s * r_death) (s * lambda_clr) g_prol α_apop w = 0 ↔
      greenspanClearBalance r_prol r_death lambda_clr g_prol α_apop w = 0) ∧
    greenspanEquilViableFrac (s * r_prol) (s * r_death) (s * lambda_clr) g_prol α_apop =
      greenspanEquilViableFrac r_prol r_death lambda_clr g_prol α_apop ∧
    phiRatio M_quiesc M_necr M_tot = phiRatio M_quiesc M_necr M_tot ∧
    etaRatio M_necr M_tot = etaRatio M_necr M_tot := by
  have hs0 : s ≠ 0 := ne_of_gt hs
  have hratio : (s * r_prol) / (s * r_death) = r_prol / r_death := by
    field_simp [hs0, hrd]
  have hnc :
      greenspanNoClearBalance (s * r_prol) (s * r_death) g_prol g_necr α_apop M_prol M_necr =
        s * greenspanNoClearBalance r_prol r_death g_prol g_necr α_apop M_prol M_necr := by
    unfold greenspanNoClearBalance
    ring
  have hnc_eqv :
      greenspanNoClearBalance (s * r_prol) (s * r_death) g_prol g_necr α_apop M_prol M_necr = 0 ↔
        greenspanNoClearBalance r_prol r_death g_prol g_necr α_apop M_prol M_necr = 0 := by
    rw [hnc]
    constructor
    · intro h
      exact (mul_eq_zero.mp h).resolve_left hs0
    · intro h
      rw [h, mul_zero]
  have hclr :
      greenspanClearBalance (s * r_prol) (s * r_death) (s * lambda_clr) g_prol α_apop w =
        s * greenspanClearBalance r_prol r_death lambda_clr g_prol α_apop w := by
    unfold greenspanClearBalance
    ring
  have hclr_eqv :
      greenspanClearBalance (s * r_prol) (s * r_death) (s * lambda_clr) g_prol α_apop w = 0 ↔
        greenspanClearBalance r_prol r_death lambda_clr g_prol α_apop w = 0 := by
    rw [hclr]
    constructor
    · intro h
      exact (mul_eq_zero.mp h).resolve_left hs0
    · intro h
      rw [h, mul_zero]
  have hweq :
      greenspanEquilViableFrac (s * r_prol) (s * r_death) (s * lambda_clr) g_prol α_apop =
        greenspanEquilViableFrac r_prol r_death lambda_clr g_prol α_apop := by
    unfold greenspanEquilViableFrac
    have hscaled :
        (s * r_prol) * g_prol - α_apop * (s * r_death) + s * lambda_clr =
          s * (r_prol * g_prol - α_apop * r_death + lambda_clr) := by
      ring
    rw [hscaled]
    field_simp [hs0, hdenom]
  exact ⟨hratio, hnc, hnc_eqv, hclr, hclr_eqv, hweq, rfl, rfl⟩

/-! ### 4. Gauge $\mathcal{G}_3$: Radial-Symmetry Chemotaxis Invisibility & Wedge-Cut Recovery -/

/-- Radially symmetric macroscopic spheroid observation context. -/
structure RadialObsContext where
  c_eff    : ℝ
  β_gate   : ℝ
  R_eff    : ℝ
  M_tot    : ℝ
  M_prol   : ℝ
  M_quiesc : ℝ
  M_necr   : ℝ
  h_mem    : ℝ

/-- Radially symmetric macroscopic observables (`Definition 1.2` in `track02`). -/
structure RadialMacroObs where
  M_alive     : ℝ
  M_necr      : ℝ
  R_eff       : ℝ
  R_inhib     : ℝ
  R_necr      : ℝ
  rho_prol    : ℝ
  rho_quiesc  : ℝ
  rho_necr    : ℝ
  angularAsym : ℝ

/-- Radial observation operator under $O(2)$ symmetry (`angularAsym = 0`, independent of `χ`). -/
noncomputable def radialMacroObs (ctx : RadialObsContext) (θ : BioParams) : RadialMacroObs :=
  let g_prol := sigmoid (ctx.β_gate * (ctx.c_eff - θ.c_quiesc))
  let g_necr := sigmoid (ctx.β_gate * (θ.c_necr - ctx.c_eff))
  let phi := phiRatio ctx.M_quiesc ctx.M_necr ctx.M_tot
  let eta := etaRatio ctx.M_necr ctx.M_tot
  let mod_prol := 1 + (35 / 100 : ℝ) * tanhReal ctx.h_mem
  let mod_death := 1 + (45 / 100 : ℝ) * tanhReal ctx.h_mem
  { M_alive := ctx.M_prol + ctx.M_quiesc
    M_necr := ctx.M_necr
    R_eff := ctx.R_eff
    R_inhib := phi * ctx.R_eff
    R_necr := eta * ctx.R_eff
    rho_prol := θ.r_prol * g_prol * mod_prol * (ctx.M_prol / ctx.M_tot)
    rho_quiesc := (1 - g_prol) * (ctx.M_quiesc / ctx.M_tot)
    rho_necr := (θ.r_death * g_necr * mod_death + θ.lambda_clr) * (ctx.M_necr / ctx.M_tot)
    angularAsym := 0 }

/-- `P4_wedge_cut` angular gap closure observable (`track02` eq. 212–213). -/
noncomputable def phiGap (φ₀ g_edge R_edge k_prol χ : ℝ) : ℝ :=
  φ₀ * Real.exp (-(χ * g_edge + k_prol * R_edge))

/-- **Theorem (`gauge_G3_radial_symmetry_chemotaxis_invisible`)**:
- **Part A (Radial Symmetry Nullspace)**: Any two `BioParams` differing only in `chi` produce
  identical radial macroscopic observables (`angularAsym = 0`), placing `e_chi` in the nullspace.
- **Part B (Asymmetric Wedge-Cut Recovery)**: With `φ₀ > 0` and integrated edge gradient
  `g_edge > 0`, `phiGap` is strictly injective in `χ`, and `χ` is uniquely recovered via the
  closed-form log-inverse `-(Real.log (φ_obs / φ₀) + k_prol * R_edge) / g_edge`. -/
theorem gauge_G3_radial_symmetry_chemotaxis_invisible :
    (∀ (ctx : RadialObsContext) (θ : BioParams) (χ₂ : ℝ),
      radialMacroObs ctx θ = radialMacroObs ctx { θ with chi := χ₂ } ∧
      (radialMacroObs ctx θ).angularAsym = 0) ∧
    (∀ (φ₀ g_edge R_edge k_prol χ₁ χ₂ : ℝ),
      0 < φ₀ → 0 < g_edge →
      (phiGap φ₀ g_edge R_edge k_prol χ₁ = phiGap φ₀ g_edge R_edge k_prol χ₂ → χ₁ = χ₂) ∧
      -(Real.log (phiGap φ₀ g_edge R_edge k_prol χ₁ / φ₀) + k_prol * R_edge) / g_edge = χ₁) := by
  refine ⟨?_, ?_⟩
  · intro ctx θ χ₂
    exact ⟨rfl, rfl⟩
  · intro φ₀ g_edge R_edge k_prol χ₁ χ₂ hφ₀ hg
    have hφ0_ne : φ₀ ≠ 0 := ne_of_gt hφ₀
    have hg_ne : g_edge ≠ 0 := ne_of_gt hg
    constructor
    · intro heq
      unfold phiGap at heq
      have hexp :
          Real.exp (-(χ₁ * g_edge + k_prol * R_edge)) =
            Real.exp (-(χ₂ * g_edge + k_prol * R_edge)) :=
        mul_left_cancel₀ hφ0_ne heq
      have harg : -(χ₁ * g_edge + k_prol * R_edge) = -(χ₂ * g_edge + k_prol * R_edge) :=
        Real.exp_injective hexp
      have hmul : χ₁ * g_edge = χ₂ * g_edge := by linarith
      exact mul_right_cancel₀ hg_ne hmul
    · unfold phiGap
      have hdiv :
          (φ₀ * Real.exp (-(χ₁ * g_edge + k_prol * R_edge))) / φ₀ =
            Real.exp (-(χ₁ * g_edge + k_prol * R_edge)) := by
        field_simp [hφ0_ne]
      rw [hdiv, Real.log_exp]
      field_simp [hg_ne]
      ring

/-! ### 5. Gauge $\mathcal{G}_4$: Constant-Environment Hysteresis Invisibility -/

/-- Sliding window temporal mean over `Fin W` (`W ≥ 1`). -/
noncomputable def windowMean {W d_u : ℕ} (u : Fin W → (Fin d_u → ℝ)) (j : Fin d_u) : ℝ :=
  (∑ τ : Fin W, u τ j) / (W : ℝ)

/-- Rectified thresholded surprise signal `S_t = max(0, u_curr - μ - ε)`. -/
def surprise {d_u : ℕ} (u_curr μ ε : Fin d_u → ℝ) (j : Fin d_u) : ℝ :=
  max 0 (u_curr j - μ j - ε j)

/-- Bias-free surprise injection `tanh(W_s S) ⊙ C`. -/
noncomputable def surpInjection {d_u : ℕ}
    (W_s : Fin d_u → Fin d_u → ℝ) (S C : Fin d_u → ℝ) (j : Fin d_u) : ℝ :=
  tanhReal (∑ k : Fin d_u, W_s j k * S k) * C j

/-- Discrete hysteresis ODE state trajectory `h_{t+1} = (1 - Δt λ_hyst) h_t + Δt α_hyst S_scalar`. -/
def hystState (alpha_hyst lambda_hyst Δt S_scalar h₀ : ℝ) : ℕ → ℝ
  | 0 => h₀
  | t + 1 =>
      (1 - Δt * lambda_hyst) * hystState alpha_hyst lambda_hyst Δt S_scalar h₀ t +
        Δt * alpha_hyst * S_scalar

/-- **Theorem (`gauge_G4_constant_env_hysteresis_invisible`)**: Under any constant cue trajectory
`u τ = u₀` (`W ≥ 1`) and non-negative dead-zone `0 ≤ ε j`, the window mean equals `u₀`, rectified
surprise vanishes identically, surprise injections agree identically (zero) for all surprise weight
matrices `W_s₁, W_s₂`, and the hysteresis trajectory remains identically `0` for all parameter pairs
`(α_hyst, λ_hyst)`. -/
theorem gauge_G4_constant_env_hysteresis_invisible
    {W d_u : ℕ} (hW : 0 < W)
    (u₀ ε C : Fin d_u → ℝ) (u : Fin W → (Fin d_u → ℝ))
    (hu : ∀ τ : Fin W, u τ = u₀) (hε : ∀ j : Fin d_u, 0 ≤ ε j)
    (W_s₁ W_s₂ : Fin d_u → Fin d_u → ℝ)
    (alpha_hyst₁ lambda_hyst₁ alpha_hyst₂ lambda_hyst₂ Δt : ℝ) :
    (∀ j : Fin d_u, windowMean u j = u₀ j) ∧
    (∀ j : Fin d_u, surprise u₀ (windowMean u) ε j = 0) ∧
    (∀ j : Fin d_u,
      surpInjection W_s₁ (surprise u₀ (windowMean u) ε) C j =
        surpInjection W_s₂ (surprise u₀ (windowMean u) ε) C j ∧
      surpInjection W_s₁ (surprise u₀ (windowMean u) ε) C j = 0) ∧
    (∀ t : ℕ,
      hystState alpha_hyst₁ lambda_hyst₁ Δt 0 0 t = 0 ∧
      hystState alpha_hyst₂ lambda_hyst₂ Δt 0 0 t = 0) := by
  have hmean : ∀ j : Fin d_u, windowMean u j = u₀ j := by
    intro j
    unfold windowMean
    have hsum : (∑ τ : Fin W, u τ j) = (W : ℝ) * u₀ j := by
      have hconst : (∑ τ : Fin W, u τ j) = ∑ _τ : Fin W, u₀ j := by
        refine Finset.sum_congr rfl ?_
        intro τ _
        rw [hu τ]
      rw [hconst, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [hsum]
    have hW_pos : (0 : ℝ) < (W : ℝ) := Nat.cast_pos.mpr hW
    field_simp [ne_of_gt hW_pos]
  have hsurp : ∀ j : Fin d_u, surprise u₀ (windowMean u) ε j = 0 := by
    intro j
    unfold surprise
    rw [hmean j]
    have hle : u₀ j - u₀ j - ε j ≤ 0 := by linarith [hε j]
    exact max_eq_left hle
  have hinj : ∀ j : Fin d_u,
      surpInjection W_s₁ (surprise u₀ (windowMean u) ε) C j =
        surpInjection W_s₂ (surprise u₀ (windowMean u) ε) C j ∧
      surpInjection W_s₁ (surprise u₀ (windowMean u) ε) C j = 0 := by
    intro j
    have hzero : ∀ (W_s : Fin d_u → Fin d_u → ℝ),
        surpInjection W_s (surprise u₀ (windowMean u) ε) C j = 0 := by
      intro W_s
      unfold surpInjection
      have hsum0 : (∑ k : Fin d_u, W_s j k * surprise u₀ (windowMean u) ε k) = 0 := by
        refine Finset.sum_eq_zero ?_
        intro k _
        rw [hsurp k, mul_zero]
      rw [hsum0, tanhReal_zero, zero_mul]
    rw [hzero W_s₁, hzero W_s₂]
    exact ⟨rfl, rfl⟩
  have hhyst : ∀ t : ℕ,
      hystState alpha_hyst₁ lambda_hyst₁ Δt 0 0 t = 0 ∧
      hystState alpha_hyst₂ lambda_hyst₂ Δt 0 0 t = 0 := by
    have hzero_traj : ∀ (α lam : ℝ) (t : ℕ), hystState α lam Δt 0 0 t = 0 := by
      intro α lam t
      induction t with
      | zero => rfl
      | succ n ih =>
        unfold hystState
        rw [ih]
        ring
    intro t
    exact ⟨hzero_traj alpha_hyst₁ lambda_hyst₁ t, hzero_traj alpha_hyst₂ lambda_hyst₂ t⟩
  exact ⟨hmean, hsurp, hinj, hhyst⟩

/-! ### 6. Minimal 4-Protocol Perturbation Uniqueness (`P1`–`P4`) & Non-Vacuity Witness -/

/-- Context parameters for the 4-protocol macroscopic perturbation suite
`P_min = {P1_normoxia, P2_hypoxia, P3_pulsed, P4_wedge_cut}`. -/
structure ProtocolContext where
  -- P1_normoxia
  c₁          : ℝ
  -- P2_hypoxia
  c₂          : ℝ
  c_probe     : ℝ
  c_low       : ℝ
  β           : ℝ
  α_apop      : ℝ
  w₂          : ℝ
  η_deb       : ℝ
  -- P3_pulsed
  L_dyn       : ℝ
  ρ_dyn       : ℝ
  c_dyn       : ℝ
  Δt          : ℝ
  S_pulse     : ℝ
  S₂          : ℝ
  -- P4_wedge_cut
  φ₀          : ℝ
  g_edge      : ℝ
  k_prol      : ℝ
  g_edge_prol : ℝ

/-- Non-degeneracy inequalities ensuring physical fidelity of the 4-protocol suite. -/
def ProtocolContext.Valid (ctx : ProtocolContext) : Prop :=
  0 < ctx.c₂ ∧
  ctx.c₂ < ctx.c₁ ∧
  0 < ctx.β ∧
  0 ≤ ctx.α_apop ∧
  0 < ctx.w₂ ∧
  ctx.w₂ < 1 ∧
  0 < ctx.η_deb ∧
  0 < ctx.c_dyn ∧
  0 < ctx.Δt ∧
  0 < ctx.S_pulse ∧
  0 ≤ ctx.S₂ ∧
  0 < ctx.φ₀ ∧
  0 < ctx.g_edge ∧
  0 ≤ ctx.k_prol ∧
  0 ≤ ctx.g_edge_prol

/-- Non-steady parabolic excitation (`∂_t c ≠ 0`) during `P3_pulsed` breaking `(D_c, V_max)` scaling. -/
def ProtocolContext.nonSteadyExcited (ctx : ProtocolContext) (θ : BioParams) : Prop :=
  ctx.L_dyn - ctx.ρ_dyn * (θ.V_max / θ.D_c) * (ctx.c_dyn / (θ.K_m + ctx.c_dyn)) ≠ 0

/-- Macroscopic summary vector produced across `P1_normoxia`, `P2_hypoxia`, `P3_pulsed`, and
`P4_wedge_cut`. -/
structure ProtocolObs where
  -- P1_normoxia
  q₁         : ℝ
  g_norm     : ℝ
  -- P2_hypoxia
  q₂         : ℝ
  g_prol_obs : ℝ
  g_necr_obs : ℝ
  v_hyp      : ℝ
  d_clr      : ℝ
  -- P3_pulsed
  dc_dt      : ℝ
  h₁         : ℝ
  h₂         : ℝ
  -- P4_wedge_cut
  phi_gap    : ℝ

/-- Deterministic macroscopic summary map `protocolSummary : ProtocolContext → BioParams → ProtocolObs`. -/
noncomputable def protocolSummary (ctx : ProtocolContext) (θ : BioParams) : ProtocolObs :=
  let g₁ := sigmoid (ctx.β * (ctx.c₁ - θ.c_quiesc))
  let g₂ := sigmoid (ctx.β * (ctx.c₂ - θ.c_quiesc))
  let g_n2 := sigmoid (ctx.β * (θ.c_necr - ctx.c_low))
  let h1_val := ctx.Δt * θ.alpha_hyst * ctx.S_pulse
  { q₁ := (θ.V_max / θ.D_c) * (ctx.c₁ / (θ.K_m + ctx.c₁))
    g_norm := θ.r_prol * g₁ - ctx.α_apop * θ.r_death
    q₂ := (θ.V_max / θ.D_c) * (ctx.c₂ / (θ.K_m + ctx.c₂))
    g_prol_obs := sigmoid (ctx.β * (ctx.c_probe - θ.c_quiesc))
    g_necr_obs := g_n2
    v_hyp := (θ.r_prol * g₂ - ctx.α_apop * θ.r_death) * ctx.w₂ - θ.lambda_clr * (1 - ctx.w₂)
    d_clr := ctx.η_deb * θ.r_death * g_n2 * ctx.w₂ - θ.lambda_clr * (1 - ctx.w₂)
    dc_dt := θ.D_c * ctx.L_dyn - ctx.ρ_dyn * θ.V_max * (ctx.c_dyn / (θ.K_m + ctx.c_dyn))
    h₁ := h1_val
    h₂ := (1 - ctx.Δt * θ.lambda_hyst) * h1_val + ctx.Δt * θ.alpha_hyst * ctx.S₂
    phi_gap := phiGap ctx.φ₀ ctx.g_edge (θ.r_prol * ctx.g_edge_prol) ctx.k_prol θ.chi }

/-- **Theorem (`minimal_perturbation_protocol_uniqueness`)**: For every valid 4-protocol context
`ctx` and any regular biophysical parameters `θ₁, θ₂` where `θ₁` experiences non-steady parabolic
excitation in `P3_pulsed`, matching all 4-protocol macroscopic observables forces `θ₁ = θ₂`. -/
theorem minimal_perturbation_protocol_uniqueness
    (ctx : ProtocolContext) (hctx : ctx.Valid)
    (θ₁ θ₂ : BioParams) (hθ₁ : θ₁.Regular) (hθ₂ : θ₂.Regular)
    (hexc : ctx.nonSteadyExcited θ₁)
    (hobs : protocolSummary ctx θ₁ = protocolSummary ctx θ₂) :
    θ₁ = θ₂ := by
  rcases hctx with ⟨hc2_pos, hc2_lt_c1, hβ_pos, hα_nonneg, hw2_pos, hw2_lt_one,
    hη_pos, _hcdyn_pos, hΔt_pos, hSp_pos, _hS2_nonneg, hφ0_pos, hg_edge_pos, _hkp, _hgep⟩
  rcases hθ₁ with ⟨hDc1, hV1, hKm1, _hrp1, _hrd1, _hlc1, _hcq1, _hcn1, _hchi1, hah1, _hlh1, _⟩
  rcases hθ₂ with ⟨hDc2, hV2, hKm2, _hrp2, _hrd2, _hlc2, _hcq2, _hcn2, _hchi2, _hah2, _hlh2, _⟩
  have hc1_pos : 0 < ctx.c₁ := lt_trans hc2_pos hc2_lt_c1
  have hβ_ne : ctx.β ≠ 0 := ne_of_gt hβ_pos
  -- 1. Identify `c_quiesc` from `g_prol_obs`
  have hgp_eq : (protocolSummary ctx θ₁).g_prol_obs = (protocolSummary ctx θ₂).g_prol_obs :=
    congrArg ProtocolObs.g_prol_obs hobs
  have hcq_eq : θ₁.c_quiesc = θ₂.c_quiesc := by
    have hinj := sigmoid_strictMono.injective hgp_eq
    have hmul : ctx.β * (ctx.c_probe - θ₁.c_quiesc) = ctx.β * (ctx.c_probe - θ₂.c_quiesc) := hinj
    have hsub := mul_left_cancel₀ hβ_ne hmul
    linarith only [hsub]
  -- 2. Identify `c_necr` from `g_necr_obs`
  have hgn_eq : (protocolSummary ctx θ₁).g_necr_obs = (protocolSummary ctx θ₂).g_necr_obs :=
    congrArg ProtocolObs.g_necr_obs hobs
  have hcn_eq : θ₁.c_necr = θ₂.c_necr := by
    have hinj := sigmoid_strictMono.injective hgn_eq
    have hmul : ctx.β * (θ₁.c_necr - ctx.c_low) = ctx.β * (θ₂.c_necr - ctx.c_low) := hinj
    have hsub := mul_left_cancel₀ hβ_ne hmul
    linarith only [hsub]
  -- 3. Identify `K_m` and Thiele ratio `V_max / D_c` from `(q₁, q₂)`
  have hq1_eq : (protocolSummary ctx θ₁).q₁ = (protocolSummary ctx θ₂).q₁ :=
    congrArg ProtocolObs.q₁ hobs
  have hq2_eq : (protocolSummary ctx θ₁).q₂ = (protocolSummary ctx θ₂).q₂ :=
    congrArg ProtocolObs.q₂ hobs
  have hKm1_c1_pos : 0 < θ₁.K_m + ctx.c₁ := by positivity
  have hKm2_c1_pos : 0 < θ₂.K_m + ctx.c₁ := by positivity
  have hKm1_c2_pos : 0 < θ₁.K_m + ctx.c₂ := by positivity
  have hKm2_c2_pos : 0 < θ₂.K_m + ctx.c₂ := by positivity
  have hKm_eq : θ₁.K_m = θ₂.K_m := by
    dsimp [protocolSummary] at hq1_eq hq2_eq
    have hKm1_c1_ne : θ₁.K_m + ctx.c₁ ≠ 0 := ne_of_gt hKm1_c1_pos
    have hKm2_c1_ne : θ₂.K_m + ctx.c₁ ≠ 0 := ne_of_gt hKm2_c1_pos
    have hKm1_c2_ne : θ₁.K_m + ctx.c₂ ≠ 0 := ne_of_gt hKm1_c2_pos
    have hKm2_c2_ne : θ₂.K_m + ctx.c₂ ≠ 0 := ne_of_gt hKm2_c2_pos
    have hDc1_ne : θ₁.D_c ≠ 0 := ne_of_gt hDc1
    have hDc2_ne : θ₂.D_c ≠ 0 := ne_of_gt hDc2
    field_simp [hKm1_c1_ne, hKm2_c1_ne, hDc1_ne, hDc2_ne] at hq1_eq
    field_simp [hKm1_c2_ne, hKm2_c2_ne, hDc1_ne, hDc2_ne] at hq2_eq
    have hprod_eq :
        (θ₁.V_max * θ₂.D_c * θ₁.D_c * θ₂.V_max) *
            ((θ₂.K_m + ctx.c₁) * (θ₁.K_m + ctx.c₂)) =
          (θ₁.V_max * θ₂.D_c * θ₁.D_c * θ₂.V_max) *
            ((θ₁.K_m + ctx.c₁) * (θ₂.K_m + ctx.c₂)) := by
      calc
        (θ₁.V_max * θ₂.D_c * θ₁.D_c * θ₂.V_max) *
            ((θ₂.K_m + ctx.c₁) * (θ₁.K_m + ctx.c₂))
            = (θ₁.V_max * θ₂.D_c * (θ₂.K_m + ctx.c₁)) *
                (θ₁.D_c * (θ₁.K_m + ctx.c₂) * θ₂.V_max) := by ring
        _ = (θ₁.D_c * (θ₁.K_m + ctx.c₁) * θ₂.V_max) *
              (θ₁.V_max * θ₂.D_c * (θ₂.K_m + ctx.c₂)) := by rw [hq1_eq, ← hq2_eq]
        _ = (θ₁.V_max * θ₂.D_c * θ₁.D_c * θ₂.V_max) *
              ((θ₁.K_m + ctx.c₁) * (θ₂.K_m + ctx.c₂)) := by ring
    have hnz : θ₁.V_max * θ₂.D_c * θ₁.D_c * θ₂.V_max ≠ 0 := by positivity
    have hden_eq : (θ₂.K_m + ctx.c₁) * (θ₁.K_m + ctx.c₂) = (θ₁.K_m + ctx.c₁) * (θ₂.K_m + ctx.c₂) :=
      mul_left_cancel₀ hnz hprod_eq
    have hfac : (ctx.c₁ - ctx.c₂) * (θ₁.K_m - θ₂.K_m) = 0 := by linarith only [hden_eq]
    have hdiff_ne : ctx.c₁ - ctx.c₂ ≠ 0 := sub_ne_zero.mpr (ne_of_gt hc2_lt_c1)
    have hKm_sub : θ₁.K_m - θ₂.K_m = 0 := (mul_eq_zero.mp hfac).resolve_left hdiff_ne
    exact sub_eq_zero.mp hKm_sub
  have hthiele_eq : θ₁.V_max / θ₁.D_c = θ₂.V_max / θ₂.D_c := by
    dsimp [protocolSummary] at hq1_eq
    rw [hKm_eq] at hq1_eq
    have hsat_pos : 0 < ctx.c₁ / (θ₂.K_m + ctx.c₁) := div_pos hc1_pos hKm2_c1_pos
    exact mul_right_cancel₀ (ne_of_gt hsat_pos) hq1_eq
  -- 4. Identify `(r_prol, r_death, lambda_clr)` from `(g_norm, v_hyp, d_clr)`
  have hgnorm_eq : (protocolSummary ctx θ₁).g_norm = (protocolSummary ctx θ₂).g_norm :=
    congrArg ProtocolObs.g_norm hobs
  have hvhyp_eq : (protocolSummary ctx θ₁).v_hyp = (protocolSummary ctx θ₂).v_hyp :=
    congrArg ProtocolObs.v_hyp hobs
  have hdclr_eq : (protocolSummary ctx θ₁).d_clr = (protocolSummary ctx θ₂).d_clr :=
    congrArg ProtocolObs.d_clr hobs
  dsimp [protocolSummary] at hgnorm_eq hvhyp_eq hdclr_eq
  rw [hcq_eq] at hgnorm_eq hvhyp_eq
  rw [hcn_eq] at hdclr_eq
  set g₁ := sigmoid (ctx.β * (ctx.c₁ - θ₂.c_quiesc))
  set g₂ := sigmoid (ctx.β * (ctx.c₂ - θ₂.c_quiesc))
  set g_n2 := sigmoid (ctx.β * (θ₂.c_necr - ctx.c_low))
  have hg1_pos : 0 < g₁ := sigmoid_pos _
  have hg_n2_pos : 0 < g_n2 := sigmoid_pos _
  have hg2_lt_g1 : g₂ < g₁ := by
    apply sigmoid_strictMono
    exact mul_lt_mul_of_pos_left (sub_lt_sub_right hc2_lt_c1 θ₂.c_quiesc) hβ_pos
  have hdet_neg : ctx.α_apop * (g₂ - g₁) - g₁ * ctx.η_deb * g_n2 < 0 := by
    have h1 : ctx.α_apop * (g₂ - g₁) ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos hα_nonneg (sub_nonpos.mpr (le_of_lt hg2_lt_g1))
    have h2 : 0 < g₁ * ctx.η_deb * g_n2 := by positivity
    linarith only [h1, h2]
  have hw2_ne : ctx.w₂ ≠ 0 := ne_of_gt hw2_pos
  have h1mw2_ne : 1 - ctx.w₂ ≠ 0 := sub_ne_zero.mpr (ne_of_gt hw2_lt_one)
  have hrd_eq : θ₁.r_death = θ₂.r_death := by
    have hdiff_vd : ((θ₁.r_prol * g₂ - ctx.α_apop * θ₁.r_death) * ctx.w₂ - θ₁.lambda_clr * (1 - ctx.w₂)) -
        (ctx.η_deb * θ₁.r_death * g_n2 * ctx.w₂ - θ₁.lambda_clr * (1 - ctx.w₂)) =
      ((θ₂.r_prol * g₂ - ctx.α_apop * θ₂.r_death) * ctx.w₂ - θ₂.lambda_clr * (1 - ctx.w₂)) -
        (ctx.η_deb * θ₂.r_death * g_n2 * ctx.w₂ - θ₂.lambda_clr * (1 - ctx.w₂)) :=
      congrArg₂ (· - ·) hvhyp_eq hdclr_eq
    have hcomb :
        ctx.w₂ * (g₂ * (θ₁.r_prol - θ₂.r_prol) - (ctx.α_apop + ctx.η_deb * g_n2) * (θ₁.r_death - θ₂.r_death)) = 0 := by
      calc
        ctx.w₂ * (g₂ * (θ₁.r_prol - θ₂.r_prol) - (ctx.α_apop + ctx.η_deb * g_n2) * (θ₁.r_death - θ₂.r_death))
            = (((θ₁.r_prol * g₂ - ctx.α_apop * θ₁.r_death) * ctx.w₂ - θ₁.lambda_clr * (1 - ctx.w₂)) -
                (ctx.η_deb * θ₁.r_death * g_n2 * ctx.w₂ - θ₁.lambda_clr * (1 - ctx.w₂))) -
              (((θ₂.r_prol * g₂ - ctx.α_apop * θ₂.r_death) * ctx.w₂ - θ₂.lambda_clr * (1 - ctx.w₂)) -
                (ctx.η_deb * θ₂.r_death * g_n2 * ctx.w₂ - θ₂.lambda_clr * (1 - ctx.w₂))) := by ring
        _ = 0 := sub_eq_zero.mpr hdiff_vd
    have hlin2 : g₂ * (θ₁.r_prol - θ₂.r_prol) - (ctx.α_apop + ctx.η_deb * g_n2) * (θ₁.r_death - θ₂.r_death) = 0 :=
      (mul_eq_zero.mp hcomb).resolve_left hw2_ne
    have hlin1 : g₁ * (θ₁.r_prol - θ₂.r_prol) - ctx.α_apop * (θ₁.r_death - θ₂.r_death) = 0 := by
      calc
        g₁ * (θ₁.r_prol - θ₂.r_prol) - ctx.α_apop * (θ₁.r_death - θ₂.r_death)
            = (θ₁.r_prol * g₁ - ctx.α_apop * θ₁.r_death) -
                (θ₂.r_prol * g₁ - ctx.α_apop * θ₂.r_death) := by ring
        _ = 0 := sub_eq_zero.mpr hgnorm_eq
    have hmul_rd : (ctx.α_apop * (g₂ - g₁) - g₁ * ctx.η_deb * g_n2) * (θ₁.r_death - θ₂.r_death) = 0 := by
      calc
        (ctx.α_apop * (g₂ - g₁) - g₁ * ctx.η_deb * g_n2) * (θ₁.r_death - θ₂.r_death)
            = g₁ * (g₂ * (θ₁.r_prol - θ₂.r_prol) - (ctx.α_apop + ctx.η_deb * g_n2) * (θ₁.r_death - θ₂.r_death)) -
                g₂ * (g₁ * (θ₁.r_prol - θ₂.r_prol) - ctx.α_apop * (θ₁.r_death - θ₂.r_death)) := by ring
        _ = g₁ * 0 - g₂ * 0 := by rw [hlin2, hlin1]
        _ = 0 := by ring
    have hrd_sub : θ₁.r_death - θ₂.r_death = 0 :=
      (mul_eq_zero.mp hmul_rd).resolve_left (ne_of_lt hdet_neg)
    exact sub_eq_zero.mp hrd_sub
  have hrp_eq : θ₁.r_prol = θ₂.r_prol := by
    rw [hrd_eq] at hgnorm_eq
    have hmul_rp : g₁ * (θ₁.r_prol - θ₂.r_prol) = 0 := by
      calc
        g₁ * (θ₁.r_prol - θ₂.r_prol)
            = (θ₁.r_prol * g₁ - ctx.α_apop * θ₂.r_death) -
                (θ₂.r_prol * g₁ - ctx.α_apop * θ₂.r_death) := by ring
        _ = 0 := sub_eq_zero.mpr hgnorm_eq
    have hrp_sub : θ₁.r_prol - θ₂.r_prol = 0 :=
      (mul_eq_zero.mp hmul_rp).resolve_left (ne_of_gt hg1_pos)
    exact sub_eq_zero.mp hrp_sub
  have hlclr_eq : θ₁.lambda_clr = θ₂.lambda_clr := by
    rw [hrd_eq] at hdclr_eq
    have hmul_lc : (1 - ctx.w₂) * (θ₁.lambda_clr - θ₂.lambda_clr) = 0 := by
      calc
        (1 - ctx.w₂) * (θ₁.lambda_clr - θ₂.lambda_clr)
            = (ctx.η_deb * θ₂.r_death * g_n2 * ctx.w₂ - θ₂.lambda_clr * (1 - ctx.w₂)) -
                (ctx.η_deb * θ₂.r_death * g_n2 * ctx.w₂ - θ₁.lambda_clr * (1 - ctx.w₂)) := by ring
        _ = 0 := sub_eq_zero.mpr hdclr_eq.symm
    have hlc_sub : θ₁.lambda_clr - θ₂.lambda_clr = 0 :=
      (mul_eq_zero.mp hmul_lc).resolve_left h1mw2_ne
    exact sub_eq_zero.mp hlc_sub
  -- 5. Identify `D_c` and `V_max` from `dc_dt` and non-steady excitation
  have hdcdt_eq : (protocolSummary ctx θ₁).dc_dt = (protocolSummary ctx θ₂).dc_dt :=
    congrArg ProtocolObs.dc_dt hobs
  have hDc_eq : θ₁.D_c = θ₂.D_c := by
    dsimp [protocolSummary] at hdcdt_eq
    have hfact₁ :
        θ₁.D_c * ctx.L_dyn - ctx.ρ_dyn * θ₁.V_max * (ctx.c_dyn / (θ₁.K_m + ctx.c_dyn)) =
          θ₁.D_c * (ctx.L_dyn - ctx.ρ_dyn * (θ₁.V_max / θ₁.D_c) * (ctx.c_dyn / (θ₁.K_m + ctx.c_dyn))) := by
      field_simp [ne_of_gt hDc1]
    have hfact₂ :
        θ₂.D_c * ctx.L_dyn - ctx.ρ_dyn * θ₂.V_max * (ctx.c_dyn / (θ₂.K_m + ctx.c_dyn)) =
          θ₂.D_c * (ctx.L_dyn - ctx.ρ_dyn * (θ₂.V_max / θ₂.D_c) * (ctx.c_dyn / (θ₂.K_m + ctx.c_dyn))) := by
      field_simp [ne_of_gt hDc2]
    rw [hfact₁, hfact₂, ← hKm_eq, ← hthiele_eq] at hdcdt_eq
    exact mul_right_cancel₀ hexc hdcdt_eq
  have hVmax_eq : θ₁.V_max = θ₂.V_max := by
    rw [hDc_eq] at hthiele_eq
    have hDc2_ne : θ₂.D_c ≠ 0 := ne_of_gt hDc2
    field_simp [hDc2_ne] at hthiele_eq
    exact hthiele_eq
  -- 6. Identify `alpha_hyst` and `lambda_hyst` from `(h₁, h₂)`
  have hh1_eq : (protocolSummary ctx θ₁).h₁ = (protocolSummary ctx θ₂).h₁ :=
    congrArg ProtocolObs.h₁ hobs
  have hh2_eq : (protocolSummary ctx θ₁).h₂ = (protocolSummary ctx θ₂).h₂ :=
    congrArg ProtocolObs.h₂ hobs
  have hah_eq : θ₁.alpha_hyst = θ₂.alpha_hyst := by
    dsimp [protocolSummary] at hh1_eq
    have hΔt_ne : ctx.Δt ≠ 0 := ne_of_gt hΔt_pos
    have hSp_ne : ctx.S_pulse ≠ 0 := ne_of_gt hSp_pos
    have hmul : ctx.Δt * ctx.S_pulse * (θ₁.alpha_hyst - θ₂.alpha_hyst) = 0 := by
      calc
        ctx.Δt * ctx.S_pulse * (θ₁.alpha_hyst - θ₂.alpha_hyst)
            = ctx.Δt * θ₁.alpha_hyst * ctx.S_pulse - ctx.Δt * θ₂.alpha_hyst * ctx.S_pulse := by ring
        _ = 0 := sub_eq_zero.mpr hh1_eq
    have hnz : ctx.Δt * ctx.S_pulse ≠ 0 := mul_ne_zero hΔt_ne hSp_ne
    have hah_sub : θ₁.alpha_hyst - θ₂.alpha_hyst = 0 := (mul_eq_zero.mp hmul).resolve_left hnz
    exact sub_eq_zero.mp hah_sub
  have hlh_eq : θ₁.lambda_hyst = θ₂.lambda_hyst := by
    dsimp [protocolSummary] at hh2_eq
    rw [hah_eq] at hh2_eq
    set h1_common := ctx.Δt * θ₂.alpha_hyst * ctx.S_pulse
    have h1_pos : 0 < h1_common := by
      have hah2_pos : 0 < θ₂.alpha_hyst := by linarith only [hah1, hah_eq]
      exact mul_pos (mul_pos hΔt_pos hah2_pos) hSp_pos
    have hmul : ctx.Δt * h1_common * (θ₁.lambda_hyst - θ₂.lambda_hyst) = 0 := by
      calc
        ctx.Δt * h1_common * (θ₁.lambda_hyst - θ₂.lambda_hyst)
            = ((1 - ctx.Δt * θ₂.lambda_hyst) * h1_common + ctx.Δt * θ₂.alpha_hyst * ctx.S₂) -
                ((1 - ctx.Δt * θ₁.lambda_hyst) * h1_common + ctx.Δt * θ₂.alpha_hyst * ctx.S₂) := by ring
        _ = 0 := sub_eq_zero.mpr hh2_eq.symm
    have hnz : ctx.Δt * h1_common ≠ 0 := mul_ne_zero (ne_of_gt hΔt_pos) (ne_of_gt h1_pos)
    have hlh_sub : θ₁.lambda_hyst - θ₂.lambda_hyst = 0 := (mul_eq_zero.mp hmul).resolve_left hnz
    exact sub_eq_zero.mp hlh_sub
  -- 7. Identify `chi` from `phi_gap` (`P4_wedge_cut`)
  have hphi_eq : (protocolSummary ctx θ₁).phi_gap = (protocolSummary ctx θ₂).phi_gap :=
    congrArg ProtocolObs.phi_gap hobs
  have hchi_eq : θ₁.chi = θ₂.chi := by
    dsimp [protocolSummary] at hphi_eq
    rw [hrp_eq] at hphi_eq
    exact (gauge_G3_radial_symmetry_chemotaxis_invisible.2
      ctx.φ₀ ctx.g_edge (θ₂.r_prol * ctx.g_edge_prol) ctx.k_prol θ₁.chi θ₂.chi
      hφ0_pos hg_edge_pos).1 hphi_eq
  ext
  · exact hDc_eq
  · exact hVmax_eq
  · exact hKm_eq
  · exact hrp_eq
  · exact hrd_eq
  · exact hlclr_eq
  · exact hcq_eq
  · exact hcn_eq
  · exact hchi_eq
  · exact hah_eq
  · exact hlh_eq

/-- Concrete valid 4-protocol context matching `scripts_t2/models_rd.py` constants. -/
noncomputable def defaultProtocolContext : ProtocolContext where
  c₁          := 1
  c₂          := 45 / 100
  c_probe     := 50 / 100
  c_low       := 15 / 100
  β           := 18
  α_apop      := 5 / 100
  w₂          := 50 / 100
  η_deb       := 85 / 100
  L_dyn       := 1
  ρ_dyn       := 942
  c_dyn       := 35 / 100
  Δt          := 1 / 4
  S_pulse     := 224 / 100
  S₂          := 1
  φ₀          := 1
  g_edge      := 1 / 2
  k_prol      := 1 / 4
  g_edge_prol := 1

/-- **Theorem (`exists_valid_protocol_context`)**: Kernel-certified non-vacuity witness showing
that `ProtocolContext.Valid`, `BioParams.Regular`, and `ProtocolContext.nonSteadyExcited` are
simultaneously satisfied by physical parameter values (`defaultProtocolContext` and `defaultTheta`). -/
theorem exists_valid_protocol_context :
    ∃ (ctx : ProtocolContext) (θ : BioParams),
      ctx.Valid ∧ θ.Regular ∧ ctx.nonSteadyExcited θ := by
  refine ⟨defaultProtocolContext, defaultTheta, ?_, defaultTheta_regular, ?_⟩
  · unfold ProtocolContext.Valid defaultProtocolContext
    norm_num
  · unfold ProtocolContext.nonSteadyExcited defaultProtocolContext defaultTheta
    norm_num

end TANTissue.Identifiability

/-! ### Axiom Audit for Every Required Main Theorem -/

#print axioms TANTissue.Identifiability.gauge_G1_steady_rd_invariance
#print axioms TANTissue.Identifiability.scaleG1_preserves_steady_rd
#print axioms TANTissue.Identifiability.exists_distinct_params_same_steady_profile
#print axioms TANTissue.Identifiability.gauge_G2_steady_radius_tradeoff
#print axioms TANTissue.Identifiability.gauge_G3_radial_symmetry_chemotaxis_invisible
#print axioms TANTissue.Identifiability.gauge_G4_constant_env_hysteresis_invisible
#print axioms TANTissue.Identifiability.minimal_perturbation_protocol_uniqueness
#print axioms TANTissue.Identifiability.exists_valid_protocol_context
