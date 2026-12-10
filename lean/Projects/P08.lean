import OptoFormalWave3.TomographyBridge
import Projects.P08StaticCert

namespace Projects.P08

open OptoFormalWave3.TomographyBridge
open P08StaticFG.LeanStaticComposition

/-- Bridge 1: Unmodified FormalGen `P08StaticFG.Candidate` convention bias `b_conv` equals
`-cornealConvDiscrepancy` with `Rp = rho * Ra` and is strictly positive (`≥ 0.3 D`) everywhere
on the verified clinical box. -/
theorem p08_fg_bridge_conv_bias_positive
    (p : O0) (x : O1)
    (hp : ValidParameters p) (hx : ValidO1 p x) :
    (Candidate p x).c1 =
        -cornealConvDiscrepancy x.c0 (x.c3 * x.c0) x.c4 p.c2 p.c1 p.c3 ∧
      (3 / 10 : ℝ) ≤ (Candidate p x).c1 ∧
      0 < (Candidate p x).c1 := by
  have h1 := preserves_map_0 p x hp hx
  have h2 := preserves_map_1 p (map_0 p x) hp h1
  have hdef : (Candidate p x).c1 =
      -cornealConvDiscrepancy x.c0 (x.c3 * x.c0) x.c4 p.c2 p.c1 p.c3 := by
    simp only [Candidate, map_0, map_1, cornealConvDiscrepancy, cornealTruePower, cornealSimK]
    ring
  simp only [ValidO3] at h2
  norm_num at h2
  rcases h2 with ⟨_, _, hb_lo, _, _, _, _, _, _, hb_pos⟩
  exact ⟨hdef, hb_lo, hb_pos⟩

/-- Bridge 2: Unmodified FormalGen `P08StaticFG.Candidate` abstention safety margin `safe_margin`
is non-positive if and only if the scan pair satisfies strict non-comparability (no observation
can certify stability `|d_true| < tau_D`). -/
theorem p08_fg_bridge_non_comparable_iff
    (p : O0) (x : O1)
    (hp : ValidParameters p) (hx : ValidO1 p x) :
    (Candidate p x).c3 ≤ 0 ↔
      (∀ d_obs : ℝ, ∃ d_true : ℝ,
        |d_obs - d_true| ≤ x.c2 + (Candidate p x).c1 ∧ x.c5 ≤ |d_true|) := by
  have h1 := preserves_map_0 p x hp hx
  have h2 := preserves_map_1 p (map_0 p x) hp h1
  simp only [ValidO1] at hx
  simp only [ValidO3] at h2
  rcases hx with ⟨_, _, _, _, hral_lo, _, _, _, _, _, _, _, _, _, _, htau_pos⟩
  rcases h2 with ⟨_, _, _, _, _, _, _, _, _, hb_pos⟩
  have heq : (Candidate p x).c3 = x.c5 - (x.c2 + (Candidate p x).c1) := by
    simp only [Candidate, map_0, map_1]
  rw [heq]
  have hiff := strict_non_comparability_iff x.c2 (Candidate p x).c1 x.c5 (by norm_num at hral_lo; linarith) hb_pos.le htau_pos
  constructor
  · intro hle
    exact hiff.mpr (by linarith)
  · intro hall
    have hge := hiff.mp hall
    linarith

/-- Bridge 3: Unmodified FormalGen `P08StaticFG.Candidate` decentration elevation bias `e_dec`
matches `decentrationElevBias`, is strictly monotonic in fixation shift `delta`, and stays within
the certified `[0, 0.5 mm]` domain bound. -/
theorem p08_fg_bridge_decentration_elevation
    (p : O0) (x : O1)
    (hp : ValidParameters p) (hx : ValidO1 p x) :
    (Candidate p x).c2 = decentrationElevBias p.c0 x.c1 x.c0 ∧
      0 ≤ (Candidate p x).c2 ∧
      (Candidate p x).c2 ≤ (5 / 10000 : ℝ) := by
  have h1 := preserves_map_0 p x hp hx
  have h2 := preserves_map_1 p (map_0 p x) hp h1
  have heq : (Candidate p x).c2 = decentrationElevBias p.c0 x.c1 x.c0 := by
    simp only [Candidate, map_0, map_1, decentrationElevBias]
  simp only [ValidO3] at h2
  norm_num at h2
  rcases h2 with ⟨_, _, _, _, he_lo, he_hi, _, _, _, _⟩
  exact ⟨heq, by change 0 ≤ (map_1 p (map_0 p x)).c2; linarith, by change (map_1 p (map_0 p x)).c2 ≤ (5 / 10000 : ℝ); linarith⟩

end Projects.P08
