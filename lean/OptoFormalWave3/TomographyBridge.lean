import Mathlib.Tactic

namespace OptoFormalWave3.TomographyBridge

/-- Exact two-surface thick-cornea Gaussian optical power (SI units: 1/m = diopters). -/
noncomputable def cornealTruePower (Ra Rp tc nc na : ℝ) : ℝ :=
  (nc - 1) / Ra + (na - nc) / Rp - (tc / nc) * ((nc - 1) / Ra) * ((na - nc) / Rp)

/-- Single-surface Placido keratometric power using standardized index `nk` (1/m). -/
noncomputable def cornealSimK (Ra nk : ℝ) : ℝ :=
  (nk - 1) / Ra

/-- Signed convention discrepancy `P_true - P_SimK` (1/m). -/
noncomputable def cornealConvDiscrepancy (Ra Rp tc nc na nk : ℝ) : ℝ :=
  cornealTruePower Ra Rp tc nc na - cornealSimK Ra nk

/-- Paraboloidal corneal sag approximation `z(x, y) = (x^2 + y^2) / (2 R)`. -/
noncomputable def paraboloidSag (R x y : ℝ) : ℝ :=
  (x ^ 2 + y ^ 2) / (2 * R)

/-- Half-span tilt elevation bias induced over zone radius `a` by lateral shift `delta` on radius `R`. -/
noncomputable def decentrationElevBias (a delta R : ℝ) : ℝ :=
  a * delta / R

/-- 1. Exact rational identity for the thick-cornea Gaussian vs. SimK convention discrepancy. -/
theorem corneal_two_surface_vs_simk_identity
    (Ra Rp tc nc na nk : ℝ) (hRa : Ra ≠ 0) (hRp : Rp ≠ 0) (hnc : nc ≠ 0) :
    cornealConvDiscrepancy Ra Rp tc nc na nk =
      ((nc - nk) * nc * Rp + (na - nc) * nc * Ra - tc * (nc - 1) * (na - nc)) /
        (nc * Ra * Rp) := by
  unfold cornealConvDiscrepancy cornealTruePower cornealSimK
  field_simp [hRa, hRp, hnc]
  ring

/-- 2. Exact algebraic criterion for when Placido SimK strictly overestimates true corneal power. -/
theorem simk_overestimates_true_power_iff
    (Ra Rp tc nc na nk : ℝ) (hRa : 0 < Ra) (hRp : 0 < Rp) (hnc : 0 < nc) :
    cornealTruePower Ra Rp tc nc na < cornealSimK Ra nk ↔
      (nc - nk) * nc * Rp + tc * (nc - 1) * (nc - na) < (nc - na) * nc * Ra := by
  have hden : 0 < nc * Ra * Rp := by positivity
  have hid := corneal_two_surface_vs_simk_identity Ra Rp tc nc na nk hRa.ne' hRp.ne' hnc.ne'
  unfold cornealConvDiscrepancy at hid
  constructor
  · intro hlt
    have hneg : cornealTruePower Ra Rp tc nc na - cornealSimK Ra nk < 0 := by linarith
    rw [hid, div_lt_iff hden] at hneg
    nlinarith
  · intro hcond
    have hneg : cornealTruePower Ra Rp tc nc na - cornealSimK Ra nk < 0 := by
      rw [hid, div_lt_iff hden]
      nlinarith
    linarith

/-- 3. Gullstrand-index specialization (`nc = 1.376, na = 1.336, nk = 1.3375`): SimK overestimates
true corneal power whenever the anatomical radius-ratio and pachymetry condition holds. -/
theorem gullstrand_simk_overestimates_true_power
    (Ra Rp tc : ℝ) (hRa : 0 < Ra) (hRp : 0 < Rp)
    (hcond : (385 / 10000 : ℝ) * (1376 / 1000 : ℝ) * Rp +
      (1504 / 100000 : ℝ) * tc < (40 / 1000 : ℝ) * (1376 / 1000 : ℝ) * Ra) :
    cornealTruePower Ra Rp tc (1376 / 1000) (1336 / 1000) <
      cornealSimK Ra (13375 / 10000) := by
  rw [simk_overestimates_true_power_iff Ra Rp tc (1376 / 1000) (1336 / 1000) (13375 / 10000)
      hRa hRp (by norm_num)]
  linarith

/-- 4. Posterior-only subclinical ectasia blindness: when anterior radius is unchanged while
posterior radius steepens (`Rp2 < Rp1`) and pachymetry does not thicken (`t2 ≤ t1`), Placido SimK
registers identically zero change while true two-surface Gaussian power strictly shifts. -/
theorem posterior_only_ectasia_simk_blind
    (Ra Rp1 Rp2 t1 t2 nc na nk : ℝ)
    (hRa : 0 < Ra) (hRp2 : 0 < Rp2) (hRp : Rp2 < Rp1)
    (ht : t2 ≤ t1) (hnc1 : 1 < nc) (hnac : na < nc)
    (hgeom : (nc - 1) * t1 < nc * Ra) :
    cornealSimK Ra nk - cornealSimK Ra nk = 0 ∧
      cornealTruePower Ra Rp2 t2 nc na < cornealTruePower Ra Rp1 t1 nc na := by
  refine ⟨sub_self _, ?_⟩
  unfold cornealTruePower
  have hRp1 : 0 < Rp1 := by linarith
  have hnc : 0 < nc := by linarith
  have hca : 0 < nc - na := by linarith
  have hc1 : 0 < nc - 1 := by linarith
  have hstep_t :
      (nc - 1) / Ra + (na - nc) / Rp2 - (t2 / nc) * ((nc - 1) / Ra) * ((na - nc) / Rp2) ≤
      (nc - 1) / Ra + (na - nc) / Rp2 - (t1 / nc) * ((nc - 1) / Ra) * ((na - nc) / Rp2) := by
    have hfac : 0 ≤ ((nc - 1) / Ra) * ((nc - na) / Rp2) / nc := by positivity
    have hdiff :
        ((nc - 1) / Ra + (na - nc) / Rp2 - (t1 / nc) * ((nc - 1) / Ra) * ((na - nc) / Rp2)) -
        ((nc - 1) / Ra + (na - nc) / Rp2 - (t2 / nc) * ((nc - 1) / Ra) * ((na - nc) / Rp2)) =
        (t1 - t2) * (((nc - 1) / Ra) * ((nc - na) / Rp2) / nc) := by
      field_simp [hRa.ne', hRp2.ne', hnc.ne']
      ring
    have hnn : 0 ≤ (t1 - t2) * (((nc - 1) / Ra) * ((nc - na) / Rp2) / nc) :=
      mul_nonneg (by linarith) hfac
    linarith
  have hstep_Rp :
      (nc - 1) / Ra + (na - nc) / Rp2 - (t1 / nc) * ((nc - 1) / Ra) * ((na - nc) / Rp2) <
      (nc - 1) / Ra + (na - nc) / Rp1 - (t1 / nc) * ((nc - 1) / Ra) * ((na - nc) / Rp1) := by
    have hdiff :
        ((nc - 1) / Ra + (na - nc) / Rp1 - (t1 / nc) * ((nc - 1) / Ra) * ((na - nc) / Rp1)) -
        ((nc - 1) / Ra + (na - nc) / Rp2 - (t1 / nc) * ((nc - 1) / Ra) * ((na - nc) / Rp2)) =
        (nc - na) * (Rp1 - Rp2) * (nc * Ra - (nc - 1) * t1) / (nc * Ra * Rp1 * Rp2) := by
      field_simp [hRa.ne', hRp1.ne', hRp2.ne', hnc.ne']
      ring
    have hpos :
        0 < (nc - na) * (Rp1 - Rp2) * (nc * Ra - (nc - 1) * t1) / (nc * Ra * Rp1 * Rp2) := by
      have h1 : 0 < Rp1 - Rp2 := by linarith
      have h2 : 0 < nc * Ra - (nc - 1) * t1 := by linarith
      positivity
    linarith
  linarith

/-- 5. Exact paraboloid lateral-shift decomposition into spurious planar tilt and apical piston. -/
theorem paraboloid_shift_tilt_piston_decomposition (R x y delta : ℝ) (hR : R ≠ 0) :
    paraboloidSag R (x - delta) y - paraboloidSag R x y =
      -(delta / R) * x + delta ^ 2 / (2 * R) := by
  unfold paraboloidSag
  field_simp [hR]
  ring

/-- 6. Strict monotonicity of decentration elevation bias in fixation shift `delta`. -/
theorem decentration_elevation_bias_strict_mono_delta
    (a R delta1 delta2 : ℝ) (ha : 0 < a) (hR : 0 < R) (hd : delta1 < delta2) :
    decentrationElevBias a delta1 R < decentrationElevBias a delta2 R := by
  unfold decentrationElevBias
  exact div_lt_div_of_pos_right (mul_lt_mul_of_pos_left hd ha) hR

/-- 7. Steeper keratoconic corneas (`R2 < R1`) suffer strictly larger elevation bias under the
exact same lateral fixation error `delta > 0`. -/
theorem decentration_elevation_bias_steeper_cornea_worse
    (a delta R1 R2 : ℝ) (ha : 0 < a) (hdel : 0 < delta) (hR2 : 0 < R2) (hR : R2 < R1) :
    decentrationElevBias a delta R1 < decentrationElevBias a delta R2 := by
  unfold decentrationElevBias
  have hnum : 0 < a * delta := mul_pos ha hdel
  exact div_lt_div_of_pos_left hnum hR2 hR

/-- 8. Abstention Equivalence Theorem (Strict Non-Comparability):
No observed cross-device delta `d_obs` can soundly certify stability (`|d_true| < tau`) under
additive discrepancy budget `r_align + b_conv` if and only if `r_align + b_conv ≥ tau`. -/
theorem strict_non_comparability_iff
    (r_align b_conv tau : ℝ) (hr : 0 ≤ r_align) (hb : 0 ≤ b_conv) (htau : 0 < tau) :
    (∀ d_obs : ℝ, ∃ d_true : ℝ, |d_obs - d_true| ≤ r_align + b_conv ∧ tau ≤ |d_true|) ↔
      tau ≤ r_align + b_conv := by
  set B := r_align + b_conv
  have hB : 0 ≤ B := add_nonneg hr hb
  constructor
  · intro hall
    rcases hall 0 with ⟨d_true, hdist, hprog⟩
    rw [zero_sub, abs_neg] at hdist
    linarith
  · intro hge d_obs
    by_cases hsign : 0 ≤ d_obs
    · refine ⟨d_obs + B, ?_, ?_⟩
      · have : d_obs - (d_obs + B) = -B := by ring
        rw [this, abs_neg, abs_of_nonneg hB]
      · have hpos : 0 ≤ d_obs + B := by linarith
        rw [abs_of_nonneg hpos]
        linarith
    · refine ⟨d_obs - B, ?_, ?_⟩
      · have : d_obs - (d_obs - B) = B := by ring
        rw [this, abs_of_nonneg hB]
      · have hneg : d_obs - B ≤ 0 := by linarith
        rw [abs_of_nonpos hneg]
        linarith

/-- 9. Exact false-progression reachability from a strictly stable eye (`d_true = 0`). -/
theorem false_alarm_from_stable_iff
    (r_align b_conv tau : ℝ) (htau : 0 < tau) :
    (∃ d_obs : ℝ, |d_obs - 0| ≤ r_align + b_conv ∧ tau ≤ d_obs) ↔
      tau ≤ r_align + b_conv := by
  constructor
  · rintro ⟨d_obs, hdist, hge⟩
    rw [sub_zero, abs_of_nonneg (by linarith)] at hdist
    linarith
  · intro hge
    refine ⟨tau, ?_, le_rfl⟩
    rw [sub_zero, abs_of_nonneg htau.le]
    exact hge

/-- 10. Exact complete masking of threshold progression (`d_true = tau`) to zero observed change. -/
theorem masked_progression_zero_obs_iff
    (r_align b_conv tau : ℝ) (htau : 0 < tau) :
    |(0 : ℝ) - tau| ≤ r_align + b_conv ↔ tau ≤ r_align + b_conv := by
  rw [zero_sub, abs_neg, abs_of_nonneg htau.le]

/-- 11. P02-Style Binary Classifier Impossibility without Abstention:
Whenever `r_align + b_conv ≥ tau / 2`, NO binary decision rule `clf : ℝ → Bool` can
simultaneously guarantee zero false progression alarms on a stable eye (`d_true = 0`) and
zero missed progressions on a threshold-progressing eye (`d_true = tau`). -/
theorem binary_classifier_impossibility_half_tau
    (r_align b_conv tau : ℝ) (htau : 0 < tau) (hB : tau / 2 ≤ r_align + b_conv) :
    ¬ ∃ clf : ℝ → Bool,
        (∀ d_obs : ℝ, |d_obs - 0| ≤ r_align + b_conv → clf d_obs = false) ∧
        (∀ d_obs : ℝ, |d_obs - tau| ≤ r_align + b_conv → clf d_obs = true) := by
  rintro ⟨clf, hstable, hprog⟩
  have hmid0 : |tau / 2 - 0| ≤ r_align + b_conv := by
    rw [sub_zero, abs_of_nonneg (by linarith)]
    exact hB
  have hmid1 : |tau / 2 - tau| ≤ r_align + b_conv := by
    have : tau / 2 - tau = -(tau / 2) := by ring
    rw [this, abs_neg, abs_of_nonneg (by linarith)]
    exact hB
  have hf := hstable (tau / 2) hmid0
  have ht := hprog (tau / 2) hmid1
  rw [hf] at ht
  exact Bool.noConfusion ht

/-- 12. Soundness and tightness of the 3-zone cross-device referral gating law:
(a) `|d_obs| < tau - B` soundly certifies stability (`|d_true| < tau`);
(b) `d_obs ≥ tau + B` soundly certifies progression (`d_true ≥ tau`);
(c) every observation in the abstention band `[tau - B, tau + B)` admits both a non-progressing
    witness (`d_s < tau`) and a progressing witness (`d_p ≥ tau`). -/
theorem three_zone_gate_soundness
    (r_align b_conv tau : ℝ) (hr : 0 ≤ r_align) (hb : 0 ≤ b_conv) :
    let B := r_align + b_conv
    (∀ d_obs d_true : ℝ, |d_obs - d_true| ≤ B → |d_obs| < tau - B → |d_true| < tau) ∧
    (∀ d_obs d_true : ℝ, |d_obs - d_true| ≤ B → tau + B ≤ d_obs → tau ≤ d_true) ∧
    (∀ d_obs : ℝ, tau - B ≤ d_obs → d_obs < tau + B →
      (∃ d_s : ℝ, |d_obs - d_s| ≤ B ∧ d_s < tau) ∧
      (∃ d_p : ℝ, |d_obs - d_p| ≤ B ∧ tau ≤ d_p)) := by
  intro B
  have hB : 0 ≤ B := add_nonneg hr hb
  refine ⟨?_, ?_, ?_⟩
  · intro d_obs d_true hdist hlt
    rw [abs_le] at hdist
    rw [abs_lt] at hlt ⊢
    constructor <;> linarith
  · intro d_obs d_true hdist hge
    rw [abs_le] at hdist
    linarith
  · intro d_obs hlo hhi
    refine ⟨⟨d_obs - B, ?_, by linarith⟩, ⟨d_obs + B, ?_, by linarith⟩⟩
    · have : d_obs - (d_obs - B) = B := by ring
      rw [this, abs_of_nonneg hB]
    · have : d_obs - (d_obs + B) = -B := by ring
      rw [this, abs_neg, abs_of_nonneg hB]

/-- 13. Directional-Offset Separability vs. Unobservable-Width Impossibility Dichotomy:
Suppose the cross-device measurement discrepancy lies in a directional interval
`d_obs - d_true ∈ [b_lo - r_align, b_hi + r_align]` (e.g. a known-sign convention offset
varying over `[b_lo, b_hi]` across unmeasured posterior geometries plus symmetric alignment
error `r_align ≥ 0`). Then:
(a) If `(b_hi - b_lo) + 2 * r_align < tau`, the midpoint-calibrated classifier cleanly separates
    `d_true = 0` from `d_true = tau` (covering the known fixed-offset case `b_lo = b_hi`);
(b) Conversely, whenever `tau ≤ (b_hi - b_lo) + 2 * r_align`, NO binary classifier `clf : ℝ → Bool`
    (even with arbitrary fixed population-offset subtraction) can simultaneously avoid false
    progression alarms at `d_true = 0` and missed progressions at `d_true = tau`. -/
theorem directional_offset_dichotomy
    (b_lo b_hi r_align tau : ℝ) (htau : 0 < tau) :
    (∃ clf : ℝ → Bool,
        (∀ d_obs : ℝ, b_lo - r_align ≤ d_obs - 0 → d_obs - 0 ≤ b_hi + r_align → clf d_obs = false) ∧
        (∀ d_obs : ℝ, b_lo - r_align ≤ d_obs - tau → d_obs - tau ≤ b_hi + r_align → clf d_obs = true)) ↔
      (b_hi - b_lo) + 2 * r_align < tau := by
  classical
  constructor
  · rintro ⟨clf, h0, h1⟩
    by_contra hge
    push_neg at hge
    have hf : clf ((b_lo + b_hi + tau) / 2) = false := h0 _ (by linarith) (by linarith)
    have ht : clf ((b_lo + b_hi + tau) / 2) = true := h1 _ (by linarith) (by linarith)
    rw [hf] at ht
    exact Bool.noConfusion ht
  · intro hlt
    refine ⟨fun d_obs => decide (tau / 2 ≤ d_obs - (b_lo + b_hi) / 2), ?_, ?_⟩
    · intro d_obs _ hhi
      simp only [decide_eq_false_iff_not, not_le]
      linarith
    · intro d_obs hlo _
      simp only [decide_eq_true_eq]
      linarith

end OptoFormalWave3.TomographyBridge
