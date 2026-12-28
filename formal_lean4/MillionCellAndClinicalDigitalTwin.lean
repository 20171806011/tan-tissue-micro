import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Max
import Mathlib.Data.Fintype.Fin
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FinCases

/-!
# Module 15: Million-Cell SoA Engine, Virtual Clinical Digital Twin & Spatial-Omics Mapping

Self-contained, zero-`sorry`, standard-axioms-only Lean 4.36.0 formalization of:
1. 1,000,000-cell SoA linear memory bounds and GPU 128 KB SMEM residency
   (`million_cell_soa_memory_and_smem_bound`)
2. Counting-sort spatial hash exact bin-count, prefix-offset, and mass conservation
   (`spatial_hash_bin_count_conservation`)
3. Counterfactual digital-twin stratification pointwise & cohort-mean dominance
   (`digital_twin_counterfactual_dominance`)
4. Hard cardiac safety constraint feasibility and zero-toxicity invariance
   (`digital_twin_cardiac_safety_invariance`)
5. Unconstrained surrogate planner negative-uptake mis-dosing counterexample
   (`unconstrained_surrogate_misdosing_counterexample`)
6. Spatial transcriptomics `log1p`-sigmoid biophysical initial-condition bounds
   (`spatial_omics_biophysical_bounds`)
-/

namespace TANTissue.MillionCellAndClinicalDigitalTwin

open scoped BigOperators

section MillionCellSoAAndSpatialHash

/-- Target population scale (`1,000,000` cells). -/
def N_million : ℕ := 1000000

/-- Trainable parameter count of physics-locked `M3TANCell` (`P = 578`). -/
def P_M3 : ℕ := 578

/-- Trainable parameter count of unconstrained `M1OverparamMLP` (`P = 68,360`). -/
def P_M1 : ℕ := 68360

/-- Reference 100M-parameter Foundation Model parameter count. -/
def P_FM : ℕ := 100000000

/-- FP32 / INT32 scalar size in bytes (`4` bytes). -/
def fp32Bytes : ℕ := 4

/-- Shared FP32 weight footprint of `M3TANCell` (`2,312` bytes). -/
def m3WeightBytes : ℕ := P_M3 * fp32Bytes

/-- Shared FP32 weight footprint of `M1OverparamMLP` (`273,440` bytes). -/
def m1WeightBytes : ℕ := P_M1 * fp32Bytes

/-- GPU Shared Memory (SMEM) budget per SM (`128 KB = 131,072` bytes). -/
def smem128KB : ℕ := 128 * 1024

/-- Consumer 16 GB host RAM in decimal bytes (`16,000,000,000` bytes). -/
def hostRam16GB : ℕ := 16000000000

/-- Consumer 16 GiB host RAM in binary bytes (`16 * 1024^3 = 17,179,869,184` bytes). -/
def hostRam16GiB : ℕ := 16 * 1024 * 1024 * 1024

/-- Nominal SoA per-cell state footprint (`140` bytes/cell = `35` FP32/INT32 channels). -/
def soaNominalStateBytesPerCell : ℕ := 140

/-- Full `MillionCellTissueEngine` SoA + hash index footprint (`144` bytes/cell = `36` channels). -/
def soaEngineBytesPerCell : ℕ := 144

/-- 2D PDE grid resolution at 1M-cell scale (`G = 176`). -/
def pdeGridDim1M : ℕ := 176

/-- Number of FP32 PDE grid arrays (`7` grids: `c_grid`, `p_grid`, `grid_buf0..4`). -/
def pdeGridCount : ℕ := 7

/-- Spatial hash bin count at 1M-cell scale (`512 * 512 = 262,144`). -/
def hashBins1M : ℕ := 512 * 512

/-- Exact byte footprint of the SoA tissue engine (cells + PDE grids + hash + weights). -/
def soaTotalBytes (N G nBins bytesPerCell : ℕ) : ℕ :=
  N * bytesPerCell + pdeGridCount * G * G * fp32Bytes + (2 * nBins + 1) * fp32Bytes + m3WeightBytes

/-- Total 1M-cell SoA engine bytes using the nominal `140` B/cell state size (`142,966,796` B). -/
def soa1MTotalBytesSpec : ℕ :=
  soaTotalBytes N_million pdeGridDim1M hashBins1M soaNominalStateBytesPerCell

/-- Total 1M-cell SoA engine bytes using the full `144` B/cell engine layout (`146,966,796` B). -/
def soa1MTotalBytesEngine : ℕ :=
  soaTotalBytes N_million pdeGridDim1M hashBins1M soaEngineBytesPerCell

/-- Per-cell intermediate MLP activation footprint (`(192 + 192 + 128) * 4 = 2,048` B). -/
def m1IntermediateActBytesPerCell : ℕ := (192 + 192 + 128) * 4

/-- Total 1M-cell footprint of `M1OverparamMLP` (`2,195,237,924` B). -/
def m1Total1MBytes : ℕ :=
  soa1MTotalBytesEngine - m3WeightBytes + m1WeightBytes + N_million * m1IntermediateActBytesPerCell

/-- Total 1M-cell footprint of a 100M-parameter Foundation Model (`4,496,000,000` B). -/
def fmTotal1MBytes : ℕ :=
  P_FM * fp32Bytes + N_million * (1024 * fp32Bytes)

/--
**Main Theorem 1 (`million_cell_soa_memory_and_smem_bound`)**:
Machine-verified exact byte accounting for the 1,000,000-cell SoA engine and GPU SMEM residency:
1. `M3TANCell` weights (`2,312` B) occupy `< 1.8%` of `128 KB` SMEM, leaving `> 98%` free.
2. `M1OverparamMLP` weights (`273,440` B) exceed `2 * 128 KB` (`> 208%` SMEM).
3. Both nominal (`142,966,796` B) and full-engine (`146,966,796` B) 1M-cell SoA footprints fit
   under `150 MB`, occupy `< 1%` of `16 GB`/`16 GiB` RAM, and are `> 10x` smaller than M1/FM.
-/
theorem million_cell_soa_memory_and_smem_bound :
    m3WeightBytes = 2312 ∧
    smem128KB = 131072 ∧
    m1WeightBytes = 273440 ∧
    (m3WeightBytes : ℝ) / (smem128KB : ℝ) < 18 / 1000 ∧
    (98 : ℝ) / 100 < 1 - (m3WeightBytes : ℝ) / (smem128KB : ℝ) ∧
    2 * smem128KB < m1WeightBytes ∧
    (208 : ℝ) / 100 < (m1WeightBytes : ℝ) / (smem128KB : ℝ) ∧
    soa1MTotalBytesSpec = 142966796 ∧
    soa1MTotalBytesEngine = 146966796 ∧
    soa1MTotalBytesSpec ≤ 150000000 ∧
    soa1MTotalBytesEngine ≤ 150000000 ∧
    100 * soa1MTotalBytesEngine < hostRam16GB ∧
    100 * soa1MTotalBytesEngine < hostRam16GiB ∧
    10 * soa1MTotalBytesEngine < m1Total1MBytes ∧
    10 * soa1MTotalBytesEngine < fmTotal1MBytes := by
  dsimp only [m3WeightBytes, P_M3, fp32Bytes, smem128KB, m1WeightBytes, P_M1,
    soa1MTotalBytesSpec, soa1MTotalBytesEngine, soaTotalBytes,
    N_million, pdeGridDim1M, pdeGridCount, hashBins1M,
    soaNominalStateBytesPerCell, soaEngineBytesPerCell,
    hostRam16GB, hostRam16GiB, m1Total1MBytes, m1IntermediateActBytesPerCell,
    fmTotal1MBytes, P_FM]
  norm_num

/-- Set of cell indices mapped to spatial hash bin `b`. -/
def binCells {N B : ℕ} (h : Fin N → Fin B) (b : Fin B) : Finset (Fin N) :=
  Finset.univ.filter (fun i => h i = b)

/-- Counting-sort histogram bin count `|{i : h(i) = b}|`. -/
def binCount {N B : ℕ} (h : Fin N → Fin B) (b : Fin B) : ℕ :=
  (binCells h b).card

/-- Total cellular biomass/uptake deposited into spatial hash bin `b`. -/
def binMass {N B : ℕ} (h : Fin N → Fin B) (mass : Fin N → ℝ) (b : Fin B) : ℝ :=
  ∑ i ∈ binCells h b, mass i

/-- Prefix-sum offset invariant produced by two-pass counting sort over `B` spatial bins. -/
def validPrefixOffsets {N B : ℕ} (h : Fin N → Fin B) (offsets : Fin (B + 1) → ℕ) : Prop :=
  offsets ⟨0, Nat.zero_lt_succ B⟩ = 0 ∧
  ∀ b : Fin B,
    offsets ⟨b.1 + 1, Nat.succ_lt_succ b.2⟩ =
      offsets ⟨b.1, Nat.lt_trans b.2 (Nat.lt_succ_self B)⟩ + binCount h b

lemma validPrefixOffsets_eq_sum {N B : ℕ} (h : Fin N → Fin B) (offsets : Fin (B + 1) → ℕ)
    (hv : validPrefixOffsets h offsets) :
    ∀ k : ℕ, (hk : k ≤ B) →
      offsets ⟨k, Nat.lt_succ_of_le hk⟩ =
        ∑ j : Fin k, binCount h ⟨j.1, lt_of_lt_of_le j.2 hk⟩ := by
  intro k
  induction k with
  | zero =>
    intro _
    have h0 : offsets ⟨0, Nat.lt_succ_of_le (Nat.zero_le B)⟩ = 0 := hv.1
    rw [h0]
    simp
  | succ k ih =>
    intro hk
    have hk' : k ≤ B := Nat.le_of_lt hk
    have hb : offsets ⟨k + 1, Nat.lt_succ_of_le hk⟩ =
        offsets ⟨k, Nat.lt_succ_of_le hk'⟩ + binCount h ⟨k, hk⟩ :=
      hv.2 ⟨k, hk⟩
    rw [hb, ih hk', Fin.sum_univ_castSucc]
    rfl

/--
**Main Theorem 2 (`spatial_hash_bin_count_conservation`)**:
For any finite population of `N` cells partitioned by any cell-to-bin hash map `h : Fin N → Fin B`:
1. Exact cell count conservation: `∑ b, binCount h b = N` (zero lost or duplicated cells).
2. Prefix-sum offset invariant: `offsets[B] = N`.
3. Exact deposited mass/oxygen consumption conservation: `∑ b, binMass h mass b = ∑ i, mass i`.
4. Non-negative cell masses induce non-negative bin masses across every spatial bin.
-/
theorem spatial_hash_bin_count_conservation :
    (∀ {N B : ℕ} (h : Fin N → Fin B),
      (∑ b : Fin B, binCount h b) = N) ∧
    (∀ {N B : ℕ} (h : Fin N → Fin B) (offsets : Fin (B + 1) → ℕ),
      validPrefixOffsets h offsets →
      offsets ⟨B, Nat.lt_succ_self B⟩ = N) ∧
    (∀ {N B : ℕ} (h : Fin N → Fin B) (mass : Fin N → ℝ),
      (∑ b : Fin B, binMass h mass b) = ∑ i : Fin N, mass i) ∧
    (∀ {N B : ℕ} (h : Fin N → Fin B) (mass : Fin N → ℝ),
      (∀ i : Fin N, 0 ≤ mass i) →
      ∀ b : Fin B, 0 ≤ binMass h mass b) := by
  have hcount : ∀ {N B : ℕ} (h : Fin N → Fin B), (∑ b : Fin B, binCount h b) = N := by
    intro N B h
    have hmaps : ∀ i ∈ (Finset.univ : Finset (Fin N)),
        h i ∈ (Finset.univ : Finset (Fin B)) :=
      fun _ _ => Finset.mem_univ _
    have hcard := Finset.card_eq_sum_card_fiberwise hmaps
    unfold binCount binCells
    rw [← hcard, Finset.card_fin]
  refine ⟨hcount, ?_, ?_, ?_⟩
  · intro N B h offsets hv
    have heq := validPrefixOffsets_eq_sum h offsets hv B (le_refl B)
    rw [heq]
    exact hcount h
  · intro N B h mass
    have hmaps : ∀ i ∈ (Finset.univ : Finset (Fin N)),
        h i ∈ (Finset.univ : Finset (Fin B)) :=
      fun _ _ => Finset.mem_univ _
    unfold binMass binCells
    exact Finset.sum_fiberwise_of_maps_to hmaps mass
  · intro N B h mass hnonneg b
    unfold binMass
    exact Finset.sum_nonneg (fun i _ => hnonneg i)

end MillionCellSoAAndSpatialHash

section CounterfactualDigitalTwin

/-- Cohort mean utility / Net-Clinical-Benefit across `N` patients under treatment policy `π`. -/
noncomputable def cohortMean {N A : ℕ} (U : Fin N → Fin A → ℝ) (π : Fin N → Fin A) : ℝ :=
  (∑ i : Fin N, U i (π i)) / (N : ℝ)

lemma fin_univ_nonempty {A : ℕ} (hA : 0 < A) : (Finset.univ : Finset (Fin A)).Nonempty :=
  ⟨⟨0, hA⟩, Finset.mem_univ _⟩

/-- Per-patient optimal counterfactual Digital-Twin protocol `π*(i) ∈ argmax_{a} U_i(a)`. -/
noncomputable def optimalTwinPolicy {N A : ℕ} (hA : 0 < A)
    (U : Fin N → Fin A → ℝ) (i : Fin N) : Fin A :=
  Classical.choose (Finset.exists_max_image Finset.univ (U i) (fin_univ_nonempty hA))

lemma optimalTwinPolicy_spec {N A : ℕ} (hA : 0 < A)
    (U : Fin N → Fin A → ℝ) (i : Fin N) (a : Fin A) :
    U i a ≤ U i (optimalTwinPolicy hA U i) :=
  (Classical.choose_spec
    (Finset.exists_max_image Finset.univ (U i) (fin_univ_nonempty hA))).2 a (Finset.mem_univ a)

open Classical in
/-- Feasible cardiac-safe regimen set `{a : Fin A | R_card_i a ≤ tau_safe}`. -/
noncomputable def cardSafeSet {A : ℕ} (R_card_i : Fin A → ℝ) (tau_safe : ℝ) : Finset (Fin A) :=
  Finset.univ.filter (fun a => R_card_i a ≤ tau_safe)

lemma cardSafeSet_nonempty {A : ℕ} (R_card_i : Fin A → ℝ) (tau_safe : ℝ)
    (hfeas : ∃ a : Fin A, R_card_i a ≤ tau_safe) :
    (cardSafeSet R_card_i tau_safe).Nonempty := by
  classical
  rcases hfeas with ⟨a, ha⟩
  exact ⟨a, Finset.mem_filter.mpr ⟨Finset.mem_univ a, ha⟩⟩

/-- Safety-filtered counterfactual Digital-Twin policy maximizing `U_i` over `cardSafeSet`. -/
noncomputable def safeTwinPolicy {N A : ℕ}
    (U R_card : Fin N → Fin A → ℝ) (tau_safe : ℝ)
    (hfeas : ∀ i : Fin N, ∃ a : Fin A, R_card i a ≤ tau_safe) (i : Fin N) : Fin A :=
  Classical.choose
    (Finset.exists_max_image (cardSafeSet (R_card i) tau_safe) (U i)
      (cardSafeSet_nonempty (R_card i) tau_safe (hfeas i)))

lemma safeTwinPolicy_safe {N A : ℕ}
    (U R_card : Fin N → Fin A → ℝ) (tau_safe : ℝ)
    (hfeas : ∀ i : Fin N, ∃ a : Fin A, R_card i a ≤ tau_safe) (i : Fin N) :
    R_card i (safeTwinPolicy U R_card tau_safe hfeas i) ≤ tau_safe := by
  classical
  have hmem :=
    (Classical.choose_spec
      (Finset.exists_max_image (cardSafeSet (R_card i) tau_safe) (U i)
        (cardSafeSet_nonempty (R_card i) tau_safe (hfeas i)))).1
  unfold cardSafeSet at hmem
  exact (Finset.mem_filter.mp hmem).2

lemma safeTwinPolicy_opt {N A : ℕ}
    (U R_card : Fin N → Fin A → ℝ) (tau_safe : ℝ)
    (hfeas : ∀ i : Fin N, ∃ a : Fin A, R_card i a ≤ tau_safe)
    (i : Fin N) (a : Fin A) (ha : R_card i a ≤ tau_safe) :
    U i a ≤ U i (safeTwinPolicy U R_card tau_safe hfeas i) := by
  classical
  have hmax :=
    (Classical.choose_spec
      (Finset.exists_max_image (cardSafeSet (R_card i) tau_safe) (U i)
        (cardSafeSet_nonempty (R_card i) tau_safe (hfeas i)))).2
  apply hmax a
  unfold cardSafeSet
  exact Finset.mem_filter.mpr ⟨Finset.mem_univ a, ha⟩

open Classical in
/-- Number of patients in cohort `N` exceeding cardiac safety threshold `tau_safe`. -/
noncomputable def cardiotoxCount {N A : ℕ}
    (R_card : Fin N → Fin A → ℝ) (tau_safe : ℝ) (π : Fin N → Fin A) : ℕ :=
  (Finset.univ.filter (fun i => ¬ R_card i (π i) ≤ tau_safe)).card

/-- Cohort severe cardiotoxicity event rate under policy `π`. -/
noncomputable def severeCardiotoxRate {N A : ℕ}
    (R_card : Fin N → Fin A → ℝ) (tau_safe : ℝ) (π : Fin N → Fin A) : ℝ :=
  (cardiotoxCount R_card tau_safe π : ℝ) / (N : ℝ)

/-- Size of the virtual clinical trial combinatorial protocol space (`2^3 = 8`). -/
def protoSpaceSize : ℕ := 2 ^ 3

/-- Concrete 2-patient × 8-protocol witness showing strict dominance over all uniform arms. -/
def U_hetWitness (i : Fin 2) (a : Fin 8) : ℝ :=
  if i = 0 then (if a = 0 then 90 else 40) else (if a = 7 then 80 else 0)

/--
**Main Theorem 3 (`digital_twin_counterfactual_dominance`)**:
1. Protocol space cardinality `2^3 = 8`.
2. Pointwise and cohort-mean dominance over every fixed unstratified arm `a₀`.
3. Strict cohort-mean dominance whenever any patient `j` has a strictly better regimen `a_j`.
4. Explicit 2-patient × 8-protocol heterogeneity witness where `optimalTwinPolicy` strictly
   outperforms ALL 8 fixed uniform regimens simultaneously.
-/
theorem digital_twin_counterfactual_dominance :
    (protoSpaceSize = 8) ∧
    (∀ {N A : ℕ}, 0 < N → ∀ (hA : 0 < A) (U : Fin N → Fin A → ℝ) (a₀ : Fin A),
      (∀ i : Fin N, U i a₀ ≤ U i (optimalTwinPolicy hA U i)) ∧
      cohortMean U (fun _ => a₀) ≤ cohortMean U (optimalTwinPolicy hA U)) ∧
    (∀ {N A : ℕ}, 0 < N → ∀ (hA : 0 < A) (U : Fin N → Fin A → ℝ) (a₀ : Fin A),
      (∃ j : Fin N, ∃ a_j : Fin A, U j a₀ < U j a_j) →
      cohortMean U (fun _ => a₀) < cohortMean U (optimalTwinPolicy hA U)) ∧
    (∃ (U_het : Fin 2 → Fin 8 → ℝ),
      ∀ a₀ : Fin 8,
        cohortMean U_het (fun _ => a₀) <
          cohortMean U_het (optimalTwinPolicy (by decide : 0 < 8) U_het)) := by
  refine ⟨by unfold protoSpaceSize; norm_num, ?_, ?_, ?_⟩
  · intro N A hN hA U a₀
    have hpt : ∀ i : Fin N, U i a₀ ≤ U i (optimalTwinPolicy hA U i) :=
      fun i => optimalTwinPolicy_spec hA U i a₀
    refine ⟨hpt, ?_⟩
    unfold cohortMean
    have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hN
    exact (div_le_div_iff_of_pos_right hN_pos).mpr
      (Finset.sum_le_sum (fun i _ => hpt i))
  · intro N A hN hA U a₀ ⟨j, a_j, hj⟩
    unfold cohortMean
    have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hN
    have hsum_lt : ∑ i : Fin N, U i a₀ < ∑ i : Fin N, U i (optimalTwinPolicy hA U i) := by
      apply Finset.sum_lt_sum
      · intro i _
        exact optimalTwinPolicy_spec hA U i a₀
      · refine ⟨j, Finset.mem_univ j, ?_⟩
        exact lt_of_lt_of_le hj (optimalTwinPolicy_spec hA U j a_j)
    exact div_lt_div_of_pos_right hsum_lt hN_pos
  · refine ⟨U_hetWitness, ?_⟩
    have h8 : (0 : ℕ) < 8 := by decide
    have hopt0 : (90 : ℝ) ≤ U_hetWitness 0 (optimalTwinPolicy h8 U_hetWitness 0) := by
      simpa [U_hetWitness] using optimalTwinPolicy_spec h8 U_hetWitness 0 0
    have hopt1 : (80 : ℝ) ≤ U_hetWitness 1 (optimalTwinPolicy h8 U_hetWitness 1) := by
      simpa [U_hetWitness] using optimalTwinPolicy_spec h8 U_hetWitness 1 7
    have htwin_ge : (85 : ℝ) ≤ cohortMean U_hetWitness (optimalTwinPolicy h8 U_hetWitness) := by
      unfold cohortMean
      rw [Fin.sum_univ_two]
      norm_num at *
      linarith
    intro a₀
    have ha_le : cohortMean U_hetWitness (fun _ => a₀) ≤ (60 : ℝ) := by
      fin_cases a₀ <;> unfold cohortMean U_hetWitness <;> norm_num [Fin.sum_univ_two]
    linarith

/--
**Main Theorem 4 (`digital_twin_cardiac_safety_invariance`)**:
1. For any cohort where every patient has at least one schedule within `tau_safe`,
   `safeTwinPolicy` satisfies `R_card i (π_safe i) ≤ tau_safe` for all patients, achieves
   `cardiotoxCount = 0` and `severeCardiotoxRate = 0`, and maximizes `cohortMean U` over all
   cardiac-safe policies.
2. Concrete 2-patient witness mirroring the `peak_b_hERG = 0.42` (`42/100`) safety threshold:
   unstratified bolus (`a = 0`) causes `1` severe cardiotoxicity event (`R_w 1 0 = 0.72 > 0.42`),
   whereas `safeTwinPolicy` switches Patient 1 to fractionated dosing (`a = 1`, `R_w 1 1 = 0.30`)
   and achieves `0` cardiotoxicity events (`severeCardiotoxRate = 0`).
-/
theorem digital_twin_cardiac_safety_invariance :
    (∀ {N A : ℕ}, 0 < N → ∀ (U R_card : Fin N → Fin A → ℝ) (tau_safe : ℝ)
      (hfeas : ∀ i : Fin N, ∃ a : Fin A, R_card i a ≤ tau_safe),
      let π_safe := safeTwinPolicy U R_card tau_safe hfeas
      (∀ i : Fin N, R_card i (π_safe i) ≤ tau_safe) ∧
      cardiotoxCount R_card tau_safe π_safe = 0 ∧
      severeCardiotoxRate R_card tau_safe π_safe = 0 ∧
      (∀ (i : Fin N) (a : Fin A), R_card i a ≤ tau_safe → U i a ≤ U i (π_safe i)) ∧
      (∀ (π_other : Fin N → Fin A),
        (∀ i : Fin N, R_card i (π_other i) ≤ tau_safe) →
        cohortMean U π_other ≤ cohortMean U π_safe)) ∧
    (∃ (U_w R_w : Fin 2 → Fin 2 → ℝ) (tau_safe : ℝ)
      (hfeas : ∀ i : Fin 2, ∃ a : Fin 2, R_w i a ≤ tau_safe),
      tau_safe = 42 / 100 ∧
      R_w 1 0 > tau_safe ∧
      R_w 1 1 ≤ tau_safe ∧
      cardiotoxCount R_w tau_safe (fun _ => (0 : Fin 2)) = 1 ∧
      cardiotoxCount R_w tau_safe (safeTwinPolicy U_w R_w tau_safe hfeas) = 0 ∧
      severeCardiotoxRate R_w tau_safe (safeTwinPolicy U_w R_w tau_safe hfeas) = 0) := by
  classical
  have hgen :
      ∀ {N A : ℕ}, 0 < N → ∀ (U R_card : Fin N → Fin A → ℝ) (tau_safe : ℝ)
        (hfeas : ∀ i : Fin N, ∃ a : Fin A, R_card i a ≤ tau_safe),
        let π_safe := safeTwinPolicy U R_card tau_safe hfeas
        (∀ i : Fin N, R_card i (π_safe i) ≤ tau_safe) ∧
        cardiotoxCount R_card tau_safe π_safe = 0 ∧
        severeCardiotoxRate R_card tau_safe π_safe = 0 ∧
        (∀ (i : Fin N) (a : Fin A), R_card i a ≤ tau_safe → U i a ≤ U i (π_safe i)) ∧
        (∀ (π_other : Fin N → Fin A),
          (∀ i : Fin N, R_card i (π_other i) ≤ tau_safe) →
          cohortMean U π_other ≤ cohortMean U π_safe) := by
    intro N A hN U R_card tau_safe hfeas
    dsimp only
    have hsafe : ∀ i : Fin N, R_card i (safeTwinPolicy U R_card tau_safe hfeas i) ≤ tau_safe :=
      fun i => safeTwinPolicy_safe U R_card tau_safe hfeas i
    have hcnt : cardiotoxCount R_card tau_safe (safeTwinPolicy U R_card tau_safe hfeas) = 0 := by
      unfold cardiotoxCount
      rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff]
      intro i _
      exact not_not.mpr (hsafe i)
    have hrate :
        severeCardiotoxRate R_card tau_safe (safeTwinPolicy U R_card tau_safe hfeas) = 0 := by
      unfold severeCardiotoxRate
      rw [hcnt]
      simp
    have hopt : ∀ (i : Fin N) (a : Fin A),
        R_card i a ≤ tau_safe → U i a ≤ U i (safeTwinPolicy U R_card tau_safe hfeas i) :=
      fun i a ha => safeTwinPolicy_opt U R_card tau_safe hfeas i a ha
    have hcohort : ∀ (π_other : Fin N → Fin A),
        (∀ i : Fin N, R_card i (π_other i) ≤ tau_safe) →
        cohortMean U π_other ≤ cohortMean U (safeTwinPolicy U R_card tau_safe hfeas) := by
      intro π_other hother
      unfold cohortMean
      have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hN
      exact (div_le_div_iff_of_pos_right hN_pos).mpr
        (Finset.sum_le_sum (fun i _ => hopt i (π_other i) (hother i)))
    exact ⟨hsafe, hcnt, hrate, hopt, hcohort⟩
  refine ⟨hgen, ?_⟩
  let U_w : Fin 2 → Fin 2 → ℝ :=
    fun i a => if i = 0 then (if a = 0 then 85 else 80) else (if a = 0 then 20 else 75)
  let R_w : Fin 2 → Fin 2 → ℝ :=
    fun i a =>
      if i = 0 then (if a = 0 then 25 / 100 else 12 / 100)
      else (if a = 0 then 72 / 100 else 30 / 100)
  let tau : ℝ := 42 / 100
  have hfeas : ∀ i : Fin 2, ∃ a : Fin 2, R_w i a ≤ tau := by
    intro i
    fin_cases i
    · exact ⟨0, by dsimp [R_w, tau]; norm_num⟩
    · exact ⟨1, by dsimp [R_w, tau]; norm_num⟩
  have h2 : (0 : ℕ) < 2 := by decide
  have hgen_w := hgen h2 U_w R_w tau hfeas
  have hbolus_set :
      Finset.univ.filter (fun i : Fin 2 => ¬ R_w i 0 ≤ tau) = ({1} : Finset (Fin 2)) := by
    ext i
    fin_cases i
    · simp [R_w, tau]
      norm_num
    · simp [R_w, tau]
      norm_num
  have hbolus_cnt : cardiotoxCount R_w tau (fun _ => (0 : Fin 2)) = 1 := by
    unfold cardiotoxCount
    rw [hbolus_set, Finset.card_singleton]
  refine ⟨U_w, R_w, tau, hfeas, rfl, ?_, ?_, hbolus_cnt, hgen_w.2.1, hgen_w.2.2.1⟩
  · dsimp [R_w, tau]
    norm_num
  · dsimp [R_w, tau]
    norm_num

end CounterfactualDigitalTwin

section UnconstrainedSurrogateCounterexample

/-- Single-step oxygen update in the linear Euler surrogate (`digital_twin_engine.py:2255`). -/
def surrogateOxygenUpdate (c₀ dt gamma k_up V_pred : ℝ) : ℝ :=
  c₀ + dt * (gamma * (1 - c₀) - k_up * V_pred)

/-- Hallucinated efficacy inflation caused by predicting `V_surr < V_true`. -/
def surrogateFluxBias (alpha_eff V_true V_surr : ℝ) : ℝ :=
  alpha_eff * (V_true - V_surr)

/-- Conservation & box-invariance residual `max(0, -V_surr) + max(0, -c) + max(0, c - 1)`. -/
def surrogateConsResidual (V_surr c_pred : ℝ) : ℝ :=
  max 0 (-V_surr) + max 0 (-c_pred) + max 0 (c_pred - 1)

/-- Ground-truth Net Clinical Benefit across toxic bolus (`0`) vs safe schedule (`1`). -/
def trueClinicalBenefit (a : Fin 2) : ℝ :=
  if a = 0 then -35 else 78

/-- Surrogate-hallucinated clinical benefit under negative-uptake inflation on bolus (`a = 0`). -/
def hallucinatedSurrogateBenefit (alpha_eff V_true V_surr : ℝ) (a : Fin 2) : ℝ :=
  trueClinicalBenefit a + if a = 0 then surrogateFluxBias alpha_eff V_true V_surr else 0

/--
**Main Theorem 5 (`unconstrained_surrogate_misdosing_counterexample`)**:
1. Whenever a surrogate predicts negative oxygen uptake `V_surr < 0 ≤ V_true`, it strictly
   overestimates next-step oxygen compared to `V_true`.
2. For any `alpha_eff > 0`, `V_true ≥ 0`, and margin `M`, there exists `V_surr < 0` whose
   hallucinated efficacy bias `surrogateFluxBias` exceeds `M` while violating uptake positivity.
3. Concrete witness calibrated to `UnconstrainedSurrogatePlanner` (`c₀ = 0.95`, `dt = 0.25`,
   `gamma = 0.20`, `k_up = 40`, `V_true = 0.002`, `V_surr = -0.0252775`, `alpha_eff = 5000`):
   the unconstrained surrogate breaches `c_surr > 1` (`surrogateConsResidual > 0`) and ranks
   toxic bolus `0` strictly above safe fractionated protocol `1`, flipping the true ordering.
-/
theorem unconstrained_surrogate_misdosing_counterexample :
    (∀ (c₀ dt gamma k_up V_true V_surr : ℝ),
      0 < dt → 0 < k_up → 0 ≤ V_true → V_surr < 0 →
      surrogateOxygenUpdate c₀ dt gamma k_up V_true <
        surrogateOxygenUpdate c₀ dt gamma k_up V_surr) ∧
    (∀ (alpha_eff V_true : ℝ) (M : ℝ),
      0 < alpha_eff → 0 ≤ V_true →
      ∃ V_surr : ℝ,
        V_surr < 0 ∧
        0 < max 0 (-V_surr) ∧
        M < surrogateFluxBias alpha_eff V_true V_surr) ∧
    (∃ (c₀ dt gamma k_up V_true V_surr alpha_eff : ℝ),
      (0 ≤ c₀ ∧ c₀ ≤ 1) ∧ 0 < dt ∧ 0 < gamma ∧ 0 < k_up ∧
      0 ≤ V_true ∧ V_surr < 0 ∧ 0 < alpha_eff ∧
      let c_surr := surrogateOxygenUpdate c₀ dt gamma k_up V_surr
      1 < c_surr ∧
      0 < surrogateConsResidual V_surr c_surr ∧
      trueClinicalBenefit 0 < trueClinicalBenefit 1 ∧
      hallucinatedSurrogateBenefit alpha_eff V_true V_surr 1 <
        hallucinatedSurrogateBenefit alpha_eff V_true V_surr 0) := by
  refine ⟨?_, ?_, ?_⟩
  · intro c₀ dt gamma k_up V_true V_surr hdt hk hVtrue hVsurr
    unfold surrogateOxygenUpdate
    have hdiff : 0 < dt * k_up * (V_true - V_surr) := by
      have h1 : 0 < dt * k_up := mul_pos hdt hk
      have h2 : 0 < V_true - V_surr := by linarith
      exact mul_pos h1 h2
    linarith
  · intro alpha_eff V_true M ha hVtrue
    let V_surr : ℝ := -(max 1 ((M + 1) / alpha_eff))
    have hVneg : V_surr < 0 := by
      dsimp [V_surr]
      have h1 : (1 : ℝ) ≤ max 1 ((M + 1) / alpha_eff) := le_max_left _ _
      linarith
    have hmax_pos : 0 < max 0 (-V_surr) := lt_of_lt_of_le (by linarith) (le_max_right 0 (-V_surr))
    have hbias : M < surrogateFluxBias alpha_eff V_true V_surr := by
      unfold surrogateFluxBias
      have hge_div : (M + 1) / alpha_eff ≤ -V_surr := by
        dsimp [V_surr]
        linarith [le_max_right (1 : ℝ) ((M + 1) / alpha_eff)]
      have hmul : M + 1 ≤ alpha_eff * (-V_surr) := by
        have h1 : alpha_eff * ((M + 1) / alpha_eff) ≤ alpha_eff * (-V_surr) :=
          mul_le_mul_of_nonneg_left hge_div ha.le
        have hcancel : alpha_eff * ((M + 1) / alpha_eff) = M + 1 :=
          mul_div_cancel₀ (M + 1) ha.ne'
        linarith
      have hV_nonneg : 0 ≤ alpha_eff * V_true := mul_nonneg ha.le hVtrue
      linarith
    exact ⟨V_surr, hVneg, hmax_pos, hbias⟩
  · refine ⟨95 / 100, 1 / 4, 2 / 10, 40, 2 / 1000, -(10111 / 400000), 5000, ?_⟩
    dsimp only
    have h10 : (1 : Fin 2) ≠ 0 := by decide
    simp only [surrogateOxygenUpdate, surrogateConsResidual, trueClinicalBenefit,
      hallucinatedSurrogateBenefit, surrogateFluxBias, ite_true, ite_false, h10]
    norm_num

end UnconstrainedSurrogateCounterexample

section SpatialOmicsBiophysicalBounds

/-- Analytic logistic sigmoid `σ(x) = (1 + exp(-x))⁻¹`. -/
noncomputable def sigmoid (x : ℝ) : ℝ :=
  (1 + Real.exp (-x))⁻¹

/-- `log1p`-sigmoid gene-signature score `σ(α * log(1 + x) - β)` (`biophysical_mapper.py`). -/
noncomputable def log1pSigmoid (α β x : ℝ) : ℝ :=
  sigmoid (α * Real.log (1 + x) - β)

/-- Affine biophysical initial oxygen field `c₀ = 1 - λ_c * s_hyp`. -/
def mappedOxygen (lam_c s_hyp : ℝ) : ℝ :=
  1 - lam_c * s_hyp

/-- Affine biophysical initial extracellular pH field `pH₀ = 7.4 - λ_pH * s_acid`. -/
noncomputable def mappedPH (lam_pH s_acid : ℝ) : ℝ :=
  (74 / 10 : ℝ) - lam_pH * s_acid

lemma sigmoid_pos (x : ℝ) : 0 < sigmoid x := by
  unfold sigmoid
  positivity

lemma sigmoid_lt_one (x : ℝ) : sigmoid x < 1 := by
  unfold sigmoid
  have hexp : 0 < Real.exp (-x) := Real.exp_pos (-x)
  have hden : 1 < 1 + Real.exp (-x) := by linarith
  exact inv_lt_one_of_one_lt₀ hden

lemma sigmoid_strictMono : StrictMono sigmoid := by
  intro x₁ x₂ hx
  unfold sigmoid
  have hexp : Real.exp (-x₂) < Real.exp (-x₁) := Real.exp_strictMono (by linarith)
  have hden_pos : 0 < 1 + Real.exp (-x₂) := by positivity
  have hden_lt : 1 + Real.exp (-x₂) < 1 + Real.exp (-x₁) := by linarith
  exact inv_strictAnti₀ hden_pos hden_lt

lemma log1pSigmoid_strictMono {α β x₁ x₂ : ℝ}
    (hα : 0 < α) (hx₁ : 0 ≤ x₁) (hx₁₂ : x₁ < x₂) :
    log1pSigmoid α β x₁ < log1pSigmoid α β x₂ := by
  unfold log1pSigmoid
  have h1pos : 0 < 1 + x₁ := by linarith
  have h1lt : 1 + x₁ < 1 + x₂ := by linarith
  have hlog : Real.log (1 + x₁) < Real.log (1 + x₂) := Real.log_lt_log h1pos h1lt
  have harg : α * Real.log (1 + x₁) - β < α * Real.log (1 + x₂) - β := by
    have hmul : α * Real.log (1 + x₁) < α * Real.log (1 + x₂) :=
      mul_lt_mul_of_pos_left hlog hα
    linarith
  exact sigmoid_strictMono harg

/--
**Main Theorem 6 (`spatial_omics_biophysical_bounds`)**:
For all raw spatial-transcriptomics expression counts `x ≥ 0` and slope `α > 0`:
1. `log1pSigmoid α β x ∈ (0, 1)` unconditionally.
2. `log1pSigmoid α β` is strictly monotone increasing in raw count `x ≥ 0`.
3. For `λ_c ∈ [0, 1]`, mapped initial oxygen satisfies `0 < c₀ ≤ 1` (`< 1` if `λ_c > 0`).
4. For `λ_pH ∈ [0, 1.4]`, mapped pH satisfies `6.0 < pH₀ ≤ 7.4` (`< 7.4` if `λ_pH > 0`).
5. Both `mappedOxygen` and `mappedPH` are strictly antitone in count `x ≥ 0` when `λ_c, λ_pH > 0`.
-/
theorem spatial_omics_biophysical_bounds :
    (∀ (α β x : ℝ), 0 < α → 0 ≤ x →
      0 < log1pSigmoid α β x ∧ log1pSigmoid α β x < 1) ∧
    (∀ (α β x₁ x₂ : ℝ), 0 < α → 0 ≤ x₁ → x₁ < x₂ →
      log1pSigmoid α β x₁ < log1pSigmoid α β x₂) ∧
    (∀ (α β lam_c x : ℝ),
      0 < α → 0 ≤ lam_c → lam_c ≤ 1 → 0 ≤ x →
      let c₀ := mappedOxygen lam_c (log1pSigmoid α β x)
      0 < c₀ ∧ c₀ ≤ 1 ∧ (0 < lam_c → c₀ < 1)) ∧
    (∀ (α β lam_pH x : ℝ),
      0 < α → 0 ≤ lam_pH → lam_pH ≤ 14 / 10 → 0 ≤ x →
      let pH₀ := mappedPH lam_pH (log1pSigmoid α β x)
      6 < pH₀ ∧ pH₀ ≤ 74 / 10 ∧ (0 < lam_pH → pH₀ < 74 / 10)) ∧
    (∀ (α β lam_c lam_pH x₁ x₂ : ℝ),
      0 < α → 0 < lam_c → lam_c ≤ 1 → 0 < lam_pH → lam_pH ≤ 14 / 10 →
      0 ≤ x₁ → x₁ < x₂ →
      mappedOxygen lam_c (log1pSigmoid α β x₂) <
        mappedOxygen lam_c (log1pSigmoid α β x₁) ∧
      mappedPH lam_pH (log1pSigmoid α β x₂) <
        mappedPH lam_pH (log1pSigmoid α β x₁)) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro α β x _hα _hx
    unfold log1pSigmoid
    exact ⟨sigmoid_pos _, sigmoid_lt_one _⟩
  · intro α β x₁ x₂ hα hx₁ hx₁₂
    exact log1pSigmoid_strictMono hα hx₁ hx₁₂
  · intro α β lam_c x _hα hlam0 hlam1 _hx
    dsimp only
    unfold mappedOxygen
    set s : ℝ := log1pSigmoid α β x
    have hs0 : 0 < s := sigmoid_pos _
    have hs1 : s < 1 := sigmoid_lt_one _
    have hprod_nonneg : 0 ≤ lam_c * s := mul_nonneg hlam0 hs0.le
    have hprod_lt : lam_c * s < 1 := by nlinarith
    refine ⟨by linarith, by linarith, ?_⟩
    intro hlam_pos
    have hprod_pos : 0 < lam_c * s := mul_pos hlam_pos hs0
    linarith
  · intro α β lam_pH x _hα hlam0 hlam1 _hx
    dsimp only
    unfold mappedPH
    set s : ℝ := log1pSigmoid α β x
    have hs0 : 0 < s := sigmoid_pos _
    have hs1 : s < 1 := sigmoid_lt_one _
    have hprod_nonneg : 0 ≤ lam_pH * s := mul_nonneg hlam0 hs0.le
    have hprod_lt : lam_pH * s < 14 / 10 := by nlinarith
    refine ⟨by linarith, by linarith, ?_⟩
    intro hlam_pos
    have hprod_pos : 0 < lam_pH * s := mul_pos hlam_pos hs0
    linarith
  · intro α β lam_c lam_pH x₁ x₂ hα hlc _hlc1 hlp _hlp1 hx₁ hx₁₂
    have hs_lt : log1pSigmoid α β x₁ < log1pSigmoid α β x₂ :=
      log1pSigmoid_strictMono hα hx₁ hx₁₂
    unfold mappedOxygen mappedPH
    have hc_lt : lam_c * log1pSigmoid α β x₁ < lam_c * log1pSigmoid α β x₂ :=
      mul_lt_mul_of_pos_left hs_lt hlc
    have hp_lt : lam_pH * log1pSigmoid α β x₁ < lam_pH * log1pSigmoid α β x₂ :=
      mul_lt_mul_of_pos_left hs_lt hlp
    exact ⟨by linarith, by linarith⟩

end SpatialOmicsBiophysicalBounds

#print axioms million_cell_soa_memory_and_smem_bound
#print axioms spatial_hash_bin_count_conservation
#print axioms digital_twin_counterfactual_dominance
#print axioms digital_twin_cardiac_safety_invariance
#print axioms unconstrained_surrogate_misdosing_counterexample
#print axioms spatial_omics_biophysical_bounds

end TANTissue.MillionCellAndClinicalDigitalTwin
