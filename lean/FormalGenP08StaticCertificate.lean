import Mathlib
import Static
noncomputable section
namespace LeanStaticComposition
set_option maxHeartbeats 4000000
set_option linter.unusedVariables false
set_option linter.unusedTactic false
set_option linter.unreachableTactic false
set_option linter.unnecessarySeqFocus false
@[ext] structure O0 where
  c0 : ℝ
  c1 : ℝ
  c2 : ℝ
  c3 : ℝ
@[ext] structure O1 where
  c0 : ℝ
  c1 : ℝ
  c2 : ℝ
  c3 : ℝ
  c4 : ℝ
  c5 : ℝ
@[ext] structure O2 where
  c0 : ℝ
  c1 : ℝ
  c2 : ℝ
  c3 : ℝ
  c4 : ℝ
  c5 : ℝ
@[ext] structure O3 where
  c0 : ℝ
  c1 : ℝ
  c2 : ℝ
  c3 : ℝ
def ValidParameters (p : O0) : Prop := (p.c0 ≥ (0.003 : ℝ)) ∧ (p.c0 ≤ (0.0045 : ℝ)) ∧ (p.c1 ≥ (1.335 : ℝ)) ∧ (p.c1 ≤ (1.337 : ℝ)) ∧ (p.c2 ≥ (1.375 : ℝ)) ∧ (p.c2 ≤ (1.377 : ℝ)) ∧ (p.c3 ≥ (1.337 : ℝ)) ∧ (p.c3 ≤ (1.338 : ℝ)) ∧ (p.c0 > (0 : ℝ)) ∧ (p.c1 > (0 : ℝ)) ∧ (p.c2 > (0 : ℝ)) ∧ (p.c3 > (0 : ℝ)) ∧ (p.c1 > (1 : ℝ)) ∧ (p.c2 > p.c1) ∧ (p.c3 ≥ p.c1)
def ValidO1 (p : O0) (x : O1) : Prop := (x.c0 ≥ (0.0055 : ℝ)) ∧ (x.c0 ≤ (0.0095 : ℝ)) ∧ (x.c1 ≥ (0.0 : ℝ)) ∧ (x.c1 ≤ (0.0006 : ℝ)) ∧ (x.c2 ≥ (0.0 : ℝ)) ∧ (x.c2 ≤ (2.0 : ℝ)) ∧ (x.c3 ≥ (0.7 : ℝ)) ∧ (x.c3 ≤ (0.88 : ℝ)) ∧ (x.c4 ≥ (0.00038 : ℝ)) ∧ (x.c4 ≤ (0.00062 : ℝ)) ∧ (x.c5 ≥ (0.5 : ℝ)) ∧ (x.c5 ≤ (2.0 : ℝ)) ∧ (x.c0 > (0 : ℝ)) ∧ (x.c3 > (0 : ℝ)) ∧ (x.c4 > (0 : ℝ)) ∧ (x.c5 > (0 : ℝ))
def ValidO2 (p : O0) (x : O2) : Prop := (x.c0 ≥ (35.0 : ℝ)) ∧ (x.c0 ≤ (62.0 : ℝ)) ∧ (x.c1 ≥ (31.0 : ℝ)) ∧ (x.c1 ≤ (62.0 : ℝ)) ∧ (x.c2 ≥ (0.3 : ℝ)) ∧ (x.c2 ≤ (4.0 : ℝ)) ∧ (x.c3 ≥ (0.0 : ℝ)) ∧ (x.c3 ≤ (0.0005 : ℝ)) ∧ (x.c4 ≥ (0.0 : ℝ)) ∧ (x.c4 ≤ (2.0 : ℝ)) ∧ (x.c5 ≥ (0.5 : ℝ)) ∧ (x.c5 ≤ (2.0 : ℝ)) ∧ (x.c0 > x.c1) ∧ (x.c1 > (0 : ℝ)) ∧ (x.c2 > (0 : ℝ)) ∧ (x.c5 > (0 : ℝ))
def ValidO3 (p : O0) (x : O3) : Prop := (x.c0 ≥ (0.3 : ℝ)) ∧ (x.c0 ≤ (6.0 : ℝ)) ∧ (x.c1 ≥ (0.3 : ℝ)) ∧ (x.c1 ≤ (4.0 : ℝ)) ∧ (x.c2 ≥ (0.0 : ℝ)) ∧ (x.c2 ≤ (0.0005 : ℝ)) ∧ (x.c3 ≥ (-(5.5 : ℝ))) ∧ (x.c3 ≤ (1.7 : ℝ)) ∧ (x.c0 > (0 : ℝ)) ∧ (x.c1 > (0 : ℝ))
def map_0 (p : O0) (x : O1) : O2 := ⟨((p.c3 - (1 : ℝ)) / x.c0), ((((p.c2 - (1 : ℝ)) / x.c0) + ((p.c1 - p.c2) / (x.c3 * x.c0))) - (((x.c4 / p.c2) * ((p.c2 - (1 : ℝ)) / x.c0)) * ((p.c1 - p.c2) / (x.c3 * x.c0)))), (((p.c3 - (1 : ℝ)) / x.c0) - ((((p.c2 - (1 : ℝ)) / x.c0) + ((p.c1 - p.c2) / (x.c3 * x.c0))) - (((x.c4 / p.c2) * ((p.c2 - (1 : ℝ)) / x.c0)) * ((p.c1 - p.c2) / (x.c3 * x.c0))))), ((p.c0 * x.c1) / x.c0), x.c2, x.c5⟩
def map_1 (p : O0) (x : O2) : O3 := ⟨(x.c4 + x.c2), x.c2, x.c3, (x.c5 - (x.c4 + x.c2))⟩
def Candidate (p : O0) (x : O1) : O3 := (map_1 p (map_0 p x))
def FrozenReference (p : O0) (x : O1) : O3 := ⟨(x.c2 + (((p.c3 - (1 : ℝ)) / x.c0) - ((((p.c2 - (1 : ℝ)) / x.c0) + ((p.c1 - p.c2) / (x.c3 * x.c0))) - (((x.c4 / p.c2) * ((p.c2 - (1 : ℝ)) / x.c0)) * ((p.c1 - p.c2) / (x.c3 * x.c0)))))), (((p.c3 - (1 : ℝ)) / x.c0) - ((((p.c2 - (1 : ℝ)) / x.c0) + ((p.c1 - p.c2) / (x.c3 * x.c0))) - (((x.c4 / p.c2) * ((p.c2 - (1 : ℝ)) / x.c0)) * ((p.c1 - p.c2) / (x.c3 * x.c0))))), ((p.c0 * x.c1) / x.c0), (x.c5 - (x.c2 + (((p.c3 - (1 : ℝ)) / x.c0) - ((((p.c2 - (1 : ℝ)) / x.c0) + ((p.c1 - p.c2) / (x.c3 * x.c0))) - (((x.c4 / p.c2) * ((p.c2 - (1 : ℝ)) / x.c0)) * ((p.c1 - p.c2) / (x.c3 * x.c0)))))))⟩
theorem defined_map_0 (p : O0) (x : O1) (hp : ValidParameters p) (hx : ValidO1 p x) : (x.c0 ≠ (0 : ℝ)) ∧ ((x.c3 * x.c0) ≠ (0 : ℝ)) ∧ (p.c2 ≠ (0 : ℝ)) := by
  set_option maxHeartbeats 100000 in
    simp only [ValidParameters, ValidO1, ValidO2, ValidO3, map_0, map_1] at hp hx
    rcases hp with ⟨hp0, hp1, hp2, hp3, hp4, hp5, hp6, hp7, hp8, hp9, hp10, hp11, hp12, hp13, hp14⟩
    rcases hx with ⟨hx0, hx1, hx2, hx3, hx4, hx5, hx6, hx7, hx8, hx9, hx10, hx11, hx12, hx13, hx14, hx15⟩
    try simp only [ValidParameters, ValidO1, ValidO2, ValidO3, map_0, map_1]
    all_goals repeat' apply And.intro
    all_goals first
      | assumption
      | trivial
      | positivity
theorem preserves_map_0 (p : O0) (x : O1) (hp : ValidParameters p) (hx : ValidO1 p x) : ValidO2 p (map_0 p x) := by
  simp only [ValidParameters, ValidO1, ValidO2, map_0] at hp hx ⊢
  norm_num at hp hx
  rcases hp with ⟨haz_lo, haz_hi, hna_lo, hna_hi, hnc_lo, hnc_hi, hnk_lo, hnk_hi, _, _, _, _, _, _, _⟩
  rcases hx with ⟨hRa_lo, hRa_hi, hdel_lo, hdel_hi, hral_lo, hral_hi, hrho_lo, hrho_hi, htc_lo, htc_hi, htau_lo, htau_hi, hRa_pos, hrho_pos, htc_pos, htau_pos⟩
  have hnc_pos : (0 : ℝ) < p.c2 := by linarith only [hnc_lo]
  have hrhoRa_pos : (0 : ℝ) < x.c3 * x.c0 := by positivity
  have hrhoRa_lo : (385 / 100000 : ℝ) ≤ x.c3 * x.c0 := by nlinarith only [hrho_lo, hRa_lo]
  have hrhoRa_hi : x.c3 * x.c0 ≤ (836 / 100000 : ℝ) := by nlinarith only [hrho_lo, hrho_hi, hRa_lo, hRa_hi]
  have hPsim_lo : (35 : ℝ) ≤ (p.c3 - 1) / x.c0 := by
    rw [le_div_iff₀ hRa_pos]; nlinarith only [hnk_lo, hRa_hi]
  have hPsim_hi : (p.c3 - 1) / x.c0 ≤ (62 : ℝ) := by
    rw [div_le_iff₀ hRa_pos]; nlinarith only [hnk_hi, hRa_lo]
  have hth_num_hi : x.c4 * (p.c2 - 1) * (p.c2 - p.c1) ≤ (1 / 100000 : ℝ) := by
    have h1 : (0 : ℝ) ≤ p.c2 - 1 := by linarith only [hnc_lo]
    have h2 : p.c2 - 1 ≤ (377 / 1000 : ℝ) := by linarith only [hnc_hi]
    have h3 : (0 : ℝ) ≤ p.c2 - p.c1 := by linarith only [hnc_lo, hna_hi]
    have h4 : p.c2 - p.c1 ≤ (42 / 1000 : ℝ) := by linarith only [hnc_hi, hna_lo]
    have h12 : x.c4 * (p.c2 - 1) ≤ (234 / 1000000 : ℝ) := by nlinarith only [htc_lo, htc_hi, h1, h2]
    have h12_lo : (0 : ℝ) ≤ x.c4 * (p.c2 - 1) := by positivity
    nlinarith only [h12, h12_lo, h3, h4]
  have hncRa_lo : (756 / 100000 : ℝ) ≤ p.c2 * x.c0 := by nlinarith only [hnc_lo, hRa_lo]
  have hncRa_pos : (0 : ℝ) < p.c2 * x.c0 := by linarith only [hncRa_lo]
  have hth_q_hi : x.c4 * (p.c2 - 1) * (p.c2 - p.c1) / (p.c2 * x.c0) ≤ (14 / 10000 : ℝ) := by
    rw [div_le_iff₀ hncRa_pos]; nlinarith only [hth_num_hi, hncRa_lo]
  have hth_q_lo : (0 : ℝ) ≤ x.c4 * (p.c2 - 1) * (p.c2 - p.c1) / (p.c2 * x.c0) := by
    have : (0 : ℝ) ≤ p.c2 - 1 := by linarith only [hnc_lo]
    have : (0 : ℝ) ≤ p.c2 - p.c1 := by linarith only [hnc_lo, hna_hi]
    positivity
  have hbr_lo : (3 / 1000 : ℝ) ≤ (p.c2 - p.c1) * (1 - x.c3) + (p.c3 - p.c1) * x.c3 - x.c4 * (p.c2 - 1) * (p.c2 - p.c1) / (p.c2 * x.c0) := by
    have hca_lo : (38 / 1000 : ℝ) ≤ p.c2 - p.c1 := by linarith only [hnc_lo, hna_hi]
    have hka_lo : (0 : ℝ) ≤ p.c3 - p.c1 := by linarith only [hnk_lo, hna_hi]
    nlinarith only [hca_lo, hka_lo, hrho_lo, hrho_hi, hth_q_hi]
  have hbr_hi : (p.c2 - p.c1) * (1 - x.c3) + (p.c3 - p.c1) * x.c3 - x.c4 * (p.c2 - 1) * (p.c2 - p.c1) / (p.c2 * x.c0) ≤ (153 / 10000 : ℝ) := by
    have hca_hi : p.c2 - p.c1 ≤ (42 / 1000 : ℝ) := by linarith only [hnc_hi, hna_lo]
    have hka_hi : p.c3 - p.c1 ≤ (3 / 1000 : ℝ) := by linarith only [hnk_hi, hna_lo]
    have hka_lo : (0 : ℝ) ≤ p.c3 - p.c1 := by linarith only [hnk_lo, hna_hi]
    nlinarith only [hca_hi, hka_hi, hka_lo, hrho_lo, hrho_hi, hth_q_lo]
  have hdiff_eq : (p.c3 - 1) / x.c0 - ((p.c2 - 1) / x.c0 + (p.c1 - p.c2) / (x.c3 * x.c0) - x.c4 / p.c2 * ((p.c2 - 1) / x.c0) * ((p.c1 - p.c2) / (x.c3 * x.c0))) = ((p.c2 - p.c1) * (1 - x.c3) + (p.c3 - p.c1) * x.c3 - x.c4 * (p.c2 - 1) * (p.c2 - p.c1) / (p.c2 * x.c0)) / (x.c3 * x.c0) := by
    field_simp [hRa_pos.ne', hrho_pos.ne', hnc_pos.ne']; ring
  have hb_lo : (3 / 10 : ℝ) ≤ (p.c3 - 1) / x.c0 - ((p.c2 - 1) / x.c0 + (p.c1 - p.c2) / (x.c3 * x.c0) - x.c4 / p.c2 * ((p.c2 - 1) / x.c0) * ((p.c1 - p.c2) / (x.c3 * x.c0))) := by
    rw [hdiff_eq, le_div_iff₀ hrhoRa_pos]; nlinarith only [hbr_lo, hrhoRa_hi]
  have hb_hi : (p.c3 - 1) / x.c0 - ((p.c2 - 1) / x.c0 + (p.c1 - p.c2) / (x.c3 * x.c0) - x.c4 / p.c2 * ((p.c2 - 1) / x.c0) * ((p.c1 - p.c2) / (x.c3 * x.c0))) ≤ (4 : ℝ) := by
    rw [hdiff_eq, div_le_iff₀ hrhoRa_pos]; nlinarith only [hbr_hi, hrhoRa_lo]
  have he_lo : (0 : ℝ) ≤ p.c0 * x.c1 / x.c0 := by positivity
  have he_hi : p.c0 * x.c1 / x.c0 ≤ (5 / 10000 : ℝ) := by
    rw [div_le_iff₀ hRa_pos]; nlinarith only [haz_lo, haz_hi, hdel_lo, hdel_hi, hRa_lo]
  refine ⟨by norm_num; linarith only [hPsim_lo], by norm_num; linarith only [hPsim_hi], by norm_num; linarith only [hPsim_lo, hb_hi], by norm_num; linarith only [hPsim_hi, hb_lo], by norm_num; linarith only [hb_lo], by norm_num; linarith only [hb_hi], by norm_num; linarith only [he_lo], by norm_num; linarith only [he_hi], by norm_num; linarith only [hral_lo], by norm_num; linarith only [hral_hi], by norm_num; linarith only [htau_lo], by norm_num; linarith only [htau_hi], by linarith only [hb_lo], by linarith only [hPsim_lo, hb_hi], by linarith only [hb_lo], htau_pos⟩
theorem defined_map_1 (p : O0) (x : O2) (hp : ValidParameters p) (hx : ValidO2 p x) : True := by
  set_option maxHeartbeats 100000 in
    simp only [ValidParameters, ValidO1, ValidO2, ValidO3, map_0, map_1] at hp hx
    rcases hp with ⟨hp0, hp1, hp2, hp3, hp4, hp5, hp6, hp7, hp8, hp9, hp10, hp11, hp12, hp13, hp14⟩
    rcases hx with ⟨hx0, hx1, hx2, hx3, hx4, hx5, hx6, hx7, hx8, hx9, hx10, hx11, hx12, hx13, hx14, hx15⟩
    try simp only [ValidParameters, ValidO1, ValidO2, ValidO3, map_0, map_1]
    all_goals repeat' apply And.intro
    all_goals first
      | assumption
      | trivial
      | positivity
theorem preserves_map_1 (p : O0) (x : O2) (hp : ValidParameters p) (hx : ValidO2 p x) : ValidO3 p (map_1 p x) := by
  simp only [ValidParameters, ValidO2, ValidO3, map_1] at hp hx ⊢
  norm_num at hp hx
  rcases hx with ⟨_, _, _, _, hb_lo, hb_hi, he_lo, he_hi, hral_lo, hral_hi, htau_lo, htau_hi, _, _, hb_pos, _⟩
  refine ⟨by norm_num; linarith only [hral_lo, hb_lo], by norm_num; linarith only [hral_hi, hb_hi], by norm_num; linarith only [hb_lo], by norm_num; linarith only [hb_hi], by norm_num; linarith only [he_lo], by norm_num; linarith only [he_hi], by norm_num; linarith only [htau_lo, hral_hi, hb_hi], by norm_num; linarith only [htau_hi, hral_lo, hb_lo], by linarith only [hral_lo, hb_pos], hb_pos⟩
theorem defined_reference (p : O0) (x : O1) (hp : ValidParameters p) (hx : ValidO1 p x) : (x.c0 ≠ (0 : ℝ)) ∧ ((x.c3 * x.c0) ≠ (0 : ℝ)) ∧ (p.c2 ≠ (0 : ℝ)) := by
  set_option maxHeartbeats 100000 in
    simp only [ValidParameters, ValidO1, ValidO2, ValidO3, map_0, map_1] at hp hx
    rcases hp with ⟨hp0, hp1, hp2, hp3, hp4, hp5, hp6, hp7, hp8, hp9, hp10, hp11, hp12, hp13, hp14⟩
    rcases hx with ⟨hx0, hx1, hx2, hx3, hx4, hx5, hx6, hx7, hx8, hx9, hx10, hx11, hx12, hx13, hx14, hx15⟩
    try simp only [ValidParameters, ValidO1, ValidO2, ValidO3, map_0, map_1]
    all_goals repeat' apply And.intro
    all_goals first
      | assumption
      | trivial
      | positivity
theorem nonempty_O1 : ∃ p : O0, ∃ x : O1, ValidParameters p ∧ ValidO1 p x := by
  refine ⟨⟨4 / 1000, 1336 / 1000, 1376 / 1000, 13375 / 10000⟩, ⟨775 / 100000, 25 / 100000, 2 / 10, 84 / 100, 54 / 100000, 1⟩, ?_⟩
  norm_num [ValidParameters, ValidO1]
theorem nonempty_O2 : ∃ p : O0, ∃ x : O2, ValidParameters p ∧ ValidO2 p x := by
  set_option maxHeartbeats 100000 in
    obtain ⟨p, x, hp, hx⟩ := nonempty_O1
    exact ⟨p, map_0 p x, hp, preserves_map_0 p x hp hx⟩
theorem nonempty_O3 : ∃ p : O0, ∃ x : O3, ValidParameters p ∧ ValidO3 p x := by
  set_option maxHeartbeats 100000 in
    obtain ⟨p, x, hp, hx⟩ := nonempty_O2
    exact ⟨p, map_1 p x, hp, preserves_map_1 p x hp hx⟩
theorem units_0 : ((0 : Fin 6 → ℚ)) = ((0 : Fin 6 → ℚ)) := by
  set_option maxHeartbeats 100000 in
    ext i
    fin_cases i <;> norm_num
theorem units_1 : (((0 : Fin 6 → ℚ) - (![1, 0, 0, 0, 0, 0] : Fin 6 → ℚ))) = (((0 : Fin 6 → ℚ) - (![1, 0, 0, 0, 0, 0] : Fin 6 → ℚ))) := by
  set_option maxHeartbeats 100000 in
    ext i
    fin_cases i <;> norm_num
theorem units_2 : (((0 : Fin 6 → ℚ) - (![1, 0, 0, 0, 0, 0] : Fin 6 → ℚ))) = (((0 : Fin 6 → ℚ) - ((0 : Fin 6 → ℚ) + (![1, 0, 0, 0, 0, 0] : Fin 6 → ℚ)))) := by
  set_option maxHeartbeats 100000 in
    ext i
    fin_cases i <;> norm_num
theorem units_3 : (((0 : Fin 6 → ℚ) - (![1, 0, 0, 0, 0, 0] : Fin 6 → ℚ))) = (((((![1, 0, 0, 0, 0, 0] : Fin 6 → ℚ) - (0 : Fin 6 → ℚ)) + ((0 : Fin 6 → ℚ) - (![1, 0, 0, 0, 0, 0] : Fin 6 → ℚ))) + ((0 : Fin 6 → ℚ) - ((0 : Fin 6 → ℚ) + (![1, 0, 0, 0, 0, 0] : Fin 6 → ℚ))))) := by
  set_option maxHeartbeats 100000 in
    ext i
    fin_cases i <;> norm_num
theorem units_4 : ((((![1, 0, 0, 0, 0, 0] : Fin 6 → ℚ) + (![1, 0, 0, 0, 0, 0] : Fin 6 → ℚ)) - (![1, 0, 0, 0, 0, 0] : Fin 6 → ℚ))) = ((![1, 0, 0, 0, 0, 0] : Fin 6 → ℚ)) := by
  set_option maxHeartbeats 100000 in
    ext i
    fin_cases i <;> norm_num
theorem units_5 : ((![1, 0, 0, 0, 0, 0] : Fin 6 → ℚ)) = ((![1, 0, 0, 0, 0, 0] : Fin 6 → ℚ)) := by
  set_option maxHeartbeats 100000 in
    ext i
    fin_cases i <;> norm_num
theorem candidate_equals_reference (p : O0) (x : O1) (hp : ValidParameters p) (hx : ValidO1 p x) : Candidate p x = FrozenReference p x := by
  ext <;> rfl
end LeanStaticComposition

namespace LeanStaticComposition
open CategoryTheory
set_option maxHeartbeats 4000000
abbrev Parameters := {p : O0 // ValidParameters p}
theorem identity_O1 (p : O0) (x : O1) (hx : ValidO1 p x) : ValidO1 p (id x) := hx
def family_O1 : FormalGen.StaticFamily Parameters := FormalGen.StaticFamily.ofFamily (fun p => {x : O1 // ValidO1 p.val x})
theorem identity_O2 (p : O0) (x : O2) (hx : ValidO2 p x) : ValidO2 p (id x) := hx
def family_O2 : FormalGen.StaticFamily Parameters := FormalGen.StaticFamily.ofFamily (fun p => {x : O2 // ValidO2 p.val x})
theorem identity_O3 (p : O0) (x : O3) (hx : ValidO3 p x) : ValidO3 p (id x) := hx
def family_O3 : FormalGen.StaticFamily Parameters := FormalGen.StaticFamily.ofFamily (fun p => {x : O3 // ValidO3 p.val x})
def admissible_map_0 (p : O0) (hp : ValidParameters p) : {x : O1 // ValidO1 p x} → {y : O2 // ValidO2 p y} := fun x => ⟨map_0 p x.val, preserves_map_0 p x.val hp x.property⟩
theorem left_identity_map_0 (p : O0) (hp : ValidParameters p) : (admissible_map_0 p hp) ∘ id = admissible_map_0 p hp := rfl
theorem right_identity_map_0 (p : O0) (hp : ValidParameters p) : id ∘ (admissible_map_0 p hp) = admissible_map_0 p hp := rfl
def family_map_0 : family_O1 ⟶ family_O2 := FormalGen.StaticFamily.ofMap (fun p => admissible_map_0 p.val p.property)
theorem family_map_0_value (p : Parameters) (x : {x : O1 // ValidO1 p.val x}) : (family_map_0.app ⟨p⟩ x).val = map_0 p.val x.val := rfl
def admissible_map_1 (p : O0) (hp : ValidParameters p) : {x : O2 // ValidO2 p x} → {y : O3 // ValidO3 p y} := fun x => ⟨map_1 p x.val, preserves_map_1 p x.val hp x.property⟩
theorem left_identity_map_1 (p : O0) (hp : ValidParameters p) : (admissible_map_1 p hp) ∘ id = admissible_map_1 p hp := rfl
theorem right_identity_map_1 (p : O0) (hp : ValidParameters p) : id ∘ (admissible_map_1 p hp) = admissible_map_1 p hp := rfl
def family_map_1 : family_O2 ⟶ family_O3 := FormalGen.StaticFamily.ofMap (fun p => admissible_map_1 p.val p.property)
theorem family_map_1_value (p : Parameters) (x : {x : O2 // ValidO2 p.val x}) : (family_map_1.app ⟨p⟩ x).val = map_1 p.val x.val := rfl
def candidate_family : family_O1 ⟶ family_O3 := family_map_0 ≫ family_map_1
theorem candidate_family_value (p : Parameters) (x : {x : O1 // ValidO1 p.val x}) : (candidate_family.app ⟨p⟩ x).val = Candidate p.val x.val := by
  simp only [candidate_family, NatTrans.comp_app, types_comp_apply, family_map_0_value, family_map_1_value, Candidate]
def reference_family : family_O1 ⟶ family_O3 := FormalGen.StaticFamily.ofMap (fun p x => ⟨FrozenReference p.val x.val, by
  rw [← candidate_equals_reference p.val x.val p.property x.property]
  rw [← candidate_family_value p x]
  exact (candidate_family.app ⟨p⟩ x).property⟩)
theorem family_commutes : candidate_family = reference_family := by
  apply NatTrans.ext
  funext p x
  apply Subtype.ext
  change (candidate_family.app ⟨p.as⟩ x).val = FrozenReference p.as.val x.val
  rw [candidate_family_value]
  exact candidate_equals_reference p.as.val x.val p.as.property x.property
theorem composition_associative {A B C D : Type} (f : A → B) (g : B → C) (h : C → D) : (h ∘ g) ∘ f = h ∘ (g ∘ f) := rfl
end LeanStaticComposition

#print axioms LeanStaticComposition.ValidParameters
#print axioms LeanStaticComposition.ValidO1
#print axioms LeanStaticComposition.ValidO2
#print axioms LeanStaticComposition.ValidO3
#print axioms LeanStaticComposition.map_0
#print axioms LeanStaticComposition.map_1
#print axioms LeanStaticComposition.Candidate
#print axioms LeanStaticComposition.FrozenReference
#print axioms LeanStaticComposition.defined_map_0
#print axioms LeanStaticComposition.preserves_map_0
#print axioms LeanStaticComposition.defined_map_1
#print axioms LeanStaticComposition.preserves_map_1
#print axioms LeanStaticComposition.defined_reference
#print axioms LeanStaticComposition.nonempty_O1
#print axioms LeanStaticComposition.nonempty_O2
#print axioms LeanStaticComposition.nonempty_O3
#print axioms LeanStaticComposition.units_0
#print axioms LeanStaticComposition.units_1
#print axioms LeanStaticComposition.units_2
#print axioms LeanStaticComposition.units_3
#print axioms LeanStaticComposition.units_4
#print axioms LeanStaticComposition.units_5
#print axioms LeanStaticComposition.candidate_equals_reference
#print axioms LeanStaticComposition.Parameters
#print axioms LeanStaticComposition.identity_O1
#print axioms LeanStaticComposition.family_O1
#print axioms LeanStaticComposition.identity_O2
#print axioms LeanStaticComposition.family_O2
#print axioms LeanStaticComposition.identity_O3
#print axioms LeanStaticComposition.family_O3
#print axioms LeanStaticComposition.admissible_map_0
#print axioms LeanStaticComposition.left_identity_map_0
#print axioms LeanStaticComposition.right_identity_map_0
#print axioms LeanStaticComposition.family_map_0
#print axioms LeanStaticComposition.family_map_0_value
#print axioms LeanStaticComposition.admissible_map_1
#print axioms LeanStaticComposition.left_identity_map_1
#print axioms LeanStaticComposition.right_identity_map_1
#print axioms LeanStaticComposition.family_map_1
#print axioms LeanStaticComposition.family_map_1_value
#print axioms LeanStaticComposition.candidate_family
#print axioms LeanStaticComposition.candidate_family_value
#print axioms LeanStaticComposition.reference_family
#print axioms LeanStaticComposition.family_commutes
#print axioms LeanStaticComposition.composition_associative
#print axioms FormalGen.StaticFamily.ofMap_id
#print axioms FormalGen.StaticFamily.ofMap_comp
#print axioms FormalGen.StaticFamily.ofMap_eq
#print axioms FormalGen.StaticFamily.product_fiber
#print axioms FormalGen.StaticFamily.copy
#print axioms FormalGen.StaticFamily.discard
#print axioms FormalGen.StaticFamily.monoidal
#print axioms FormalGen.StaticFamily.symmetric
