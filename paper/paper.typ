// Compile from the repository root: typst compile --root . --creation-timestamp 1797465600 paper/paper.typ paper/paper.pdf
#import "opto_paper.typ": opto_paper, R, doi_link, toprule, midrule, bottomrule

#let data = json("../evidence/results.json")
#let expected = json("../evidence/expected.json")
#let receipt = json("../evidence/receipt.json")
#let checks = json("../evidence/checks.json")
#let audit = json("../evidence/lean_audit.json")
#let review = json("../review/adversarial_review_receipt.json")
#let limits = expected.checks

#let num(key) = float(R(data, key))
#let signed(value) = value.replace("-", "−")
#let sci(value) = {
  let (mantissa, exponent) = value.split("e")
  $#mantissa times 10^(#int(exponent))$
}

// Print the magnitude of a float with a fixed number of decimals.
#let fixed(x, digits) = {
  let unit = calc.pow(10, digits)
  let scaled = int(calc.round(calc.abs(x) * unit))
  let fraction = str(calc.rem(scaled, unit))
  str(calc.quo(scaled, unit)) + "." + "0" * (digits - fraction.len()) + fraction
}

// Theorem and audit counts come from the Lean sources and must match the receipts.
#let count_lines(path, prefix) = read(path).matches(regex("(?m)^" + prefix)).len()
#let static_path = "../lean/FormalGenP08StaticCertificate.lean"
#let n_static = count_lines(static_path, "theorem ")
#let n_declared = count_lines(static_path, "#print axioms ")
#let n_upstream = count_lines(static_path, "#print axioms FormalGen\\.")
#let n_library = count_lines("../lean/OptoFormalWave3/TomographyBridge.lean", "theorem ")
#let n_bridge = count_lines("../lean/Projects/P08.lean", "theorem ")
#let n_audited = count_lines("../lean/Projects/P08Audit.lean", "#print axioms ")
#assert.eq(str(n_static), data.fg_static_theorems)
#assert.eq(str(n_declared), data.fg_static_axioms_audited)
#assert.eq(str(n_library), data.wave3_tomo_theorems)
#assert.eq(str(n_bridge), data.bridge_p08_theorems)
#assert.eq(str(n_library + n_bridge), data.total_custom_theorems)
#assert.eq((n_static, n_declared, n_upstream), (27, 53, 8))
#assert.eq((n_library, n_bridge, n_audited), (13, 3, 16))
#assert.eq((n_library, n_bridge, n_audited), (audit.wave3_tomography_count, audit.p08_bridge_count, audit.total_audited_count))
// The namespace wrapper repeats the emitted theorems and contains no audit commands.
#assert.eq(count_lines("../lean/Projects/P08StaticCert.lean", "theorem "), n_static)
#assert.eq(count_lines("../lean/Projects/P08StaticCert.lean", "#print axioms "), 0)
#assert(audit.passed and audit.static_wrapper.deterministic_transform_verified)
#assert.eq(receipt.outputs.formalgen_static_cert, audit.static_wrapper.certificate_sha256)
#assert.eq(receipt.vendor.vendor_commit.slice(0, 8), data.vendor_commit_short)
#assert.eq(receipt.outputs.at("paper.pdf").slice(0, 8), "70869d3d")

// Every gate must pass, and the reported values must lie inside the declared thresholds.
#assert.eq((receipt.checks.len(), checks.total_count, checks.passed_count, limits.len()), (30, 28, 28, 22))
#assert(checks.all_passed and receipt.all_passed and receipt.checks.all(c => c.passed))
#for (key, value) in receipt.metrics { assert.eq(value, R(data, key)) }
#assert.eq((expected.progression_threshold_D, expected.posterior_bfs_threshold_um), (1.0, 15.0))
#let tau_d = expected.progression_threshold_D
#for (key, gate) in (
  ("norm_conv_bias", limits.normal_conv_bias_exceeds_1D),
  ("lasik_conv_bias", limits.post_lasik_conv_bias_D),
  ("kc_conv_bias_cone", limits.kc_conv_bias_D),
) { assert(gate.min_D <= num(key) and num(key) <= gate.max_D) }
#assert(num("reg_trans_err_um") <= limits.registration_trans_recovery_um.max_um)
#assert(num("reg_rot_err_deg") <= limits.registration_rot_recovery_deg.max_deg)
#assert(num("reg_post_rmse_um") <= limits.registration_surface_rmse_after_um.max_um)
#assert(num("gci_bfs_pct") <= limits.gci_bfs_post_elev_fine_pct.max_pct)
#assert(num("gci_bfs_p") >= limits.gci_bfs_post_elev_p_obs.min_p and num("gci_bfs_p") <= limits.gci_bfs_post_elev_p_obs.max_p)
#assert(num("gci_kmax_pct") <= limits.gci_discrete_kmax_fine_pct.max_pct)
#assert(num("wf_raw_delta") >= limits.witness_false_prog_raw_exceeds_D.min_D)
#assert(num("wf_aligned_delta") <= limits.witness_false_prog_aligned_abs_D.max_D)
#assert(num("wm_true_pr") >= limits.witness_masked_prog_true_D.min_D)
#assert(num("wm_raw_delta") <= limits.witness_masked_prog_raw_below_D.max_D)
#assert(num("wp_delta_simk") == 0)
#assert(num("wp_cone_refit_um") >= limits.witness_posterior_only_bfs_jump_um.min_um)
#assert(num("wp_cone_comeri_D") <= limits.witness_posterior_only_power_shift_neg_D.max_D)
#assert(num("wm_post_cone_refit_um") >= expected.posterior_bfs_threshold_um)

// Closed forms in millimeters and diopters. They do not use the simulator.
#let simk(front, nk: 1.3375) = (nk - 1) / front * 1000
#let gaussian(front, back, depth, nc: 1.376, na: 1.336) = {
  let f = (nc - 1) / front * 1000
  let b = (na - nc) / back * 1000
  f + b - depth / 1000 / nc * f * b
}
#for (front, back, depth, keys) in (
  (7.75, 6.50, 0.540, ("norm_P_simk", "norm_P_true", "norm_conv_bias")),
  (9.00, 6.50, 0.440, ("lasik_P_simk", "lasik_P_true", "lasik_conv_bias")),
  (7.45, 6.10, 0.470, ("kc_P_simk_apex", "kc_P_true_apex", "kc_conv_bias_apex")),
) {
  let (single, two) = (simk(front), gaussian(front, back, depth))
  assert.eq((fixed(single, 2), fixed(two, 2), fixed(single - two, 2)), keys.map(key => R(data, key)))
}
#let offset_low(front) = simk(front) - gaussian(front, 0.88 * front, 0.62)
#let offset_high(front) = simk(front) - gaussian(front, 0.70 * front, 0.38)
#let cone_radius = 337.5 / num("kc_P_simk_cone")
#assert.eq(
  (cone_radius, offset_low(cone_radius), offset_high(cone_radius), offset_high(cone_radius) - offset_low(cone_radius)).map(x => fixed(x, 2)),
  ("unobs_kc_Ra", "unobs_kc_blo", "unobs_kc_bhi", "unobs_kc_width").map(key => R(data, key)),
)
#assert.eq(fixed(offset_high(7.75) - offset_low(7.75), 2), R(data, "unobs_norm_width"))
#let apex_shift = gaussian(7.45, 5.85, 0.452) - gaussian(7.45, 6.10, 0.470)
#assert(apex_shift < 0)
#assert.eq("-" + fixed(apex_shift, 2), R(data, "wp_apex_power_D"))
// Extremes of the convention bias and of the tilt half-span over the FormalGen domain.
#let box_low = simk(9.5, nk: 1.337) - gaussian(9.5, 0.88 * 9.5, 0.62, nc: 1.375, na: 1.337)
#let box_high = simk(5.5, nk: 1.338) - gaussian(5.5, 0.70 * 5.5, 0.38, nc: 1.377, na: 1.335)
#let span_high = 4.5 * 0.60 / 5.5
#assert.eq((fixed(box_low, 2), fixed(box_high, 2), fixed(span_high, 3)), ("0.46", "3.61", "0.491"))
#assert.eq((fixed(4000 * 0.3 / 7.75, 1), fixed(4000 * 0.3 / 7.45, 1)), (R(data, "dec_0p3_norm_lean"), R(data, "dec_0p3_kc_lean")))
#for eye in ("norm", "kc") { assert(calc.round(100 * (num("dec_0p3_" + eye + "_num") / num("dec_0p3_" + eye + "_lean") - 1)) == 12) }

// Scenario arithmetic. The five-digit sensitivity comes from the raw run, which is not public.
#let l_axial = 0.02867
#let floor_d = 0.010
#assert.eq(fixed(l_axial, 4), R(data, "lip_ax_D_per_um"))
#assert.eq(fixed(l_axial * num("reg_raw_rmse_um") + floor_d, 2), R(data, "wf_ralign_obs"))
#assert.eq(fixed(l_axial * num("wm_reg_rmse_um") + floor_d, 3), R(data, "wm_aligned_ax_r"))
#assert.eq(fixed(num("lip_pr_D_per_um") * num("wm_reg_rmse_um") + floor_d, 3), R(data, "wm_aligned_pr_r"))
#assert.eq(fixed(num("wf_bconv") + num("wf_ralign_obs"), 2), R(data, "wf_raw_B"))
#assert.eq(fixed(num("wm_raw_bconv") + num("wm_raw_ralign"), 2), R(data, "wm_raw_B"))
#assert.eq("+" + fixed(num("wf_bconv") + num("wf_tilt_actual"), 2), R(data, "wf_raw_delta"))
#let masked = num("wm_true_pr") - num("wm_raw_delta")
#let missed = num("wm_true_ax") - num("wm_aligned_ax")
#assert.eq((fixed(masked, 2), fixed(masked - num("wm_raw_bconv"), 2), fixed(missed, 2)), ("2.17", "0.01", "0.35"))
#let decide(change, budget) = {
  if calc.abs(change) + budget < tau_d { "stable" } else if change - budget >= tau_d { "progression" } else { "abstain" }
}
#assert.eq(decide(num("wf_raw_delta"), num("wf_raw_B")), "abstain")
#assert.eq(decide(num("wf_aligned_delta"), num("wf_aligned_r")), "stable")
#assert.eq(decide(num("wm_raw_delta"), num("wm_raw_B")), "abstain")
#assert.eq(decide(num("wm_aligned_pr"), num("wm_aligned_pr_r")), "progression")
#assert.eq(decide(num("wm_aligned_ax"), num("wm_aligned_ax_r")), "progression")
#assert.eq(decide(num("wm_aligned_ax"), missed), "abstain")

// The stored order (1.93) and the rounded end values confine the middle raster RMSE and the pairwise slopes.
#let order_low = calc.pow(2.0, num("dicp_p_obs") - 0.005)
#let order_high = calc.pow(2.0, num("dicp_p_obs") + 0.005)
#let mid_high = (0.955 + order_low * 0.0605) / (1 + order_low)
#let mid_low = calc.max(0.245, (0.945 + order_high * 0.0595) / (1 + order_high))
#let slopes = (0.945 / mid_high, 0.955 / mid_low, mid_low / 0.0605, mid_high / 0.0595).map(x => fixed(calc.log(x, base: 2), 2))
#assert.eq((fixed(mid_low, 3), fixed(mid_high, 3), ..slopes), ("0.245", "0.247", "1.94", "1.96", "2.02", "2.05"))

#let repo = "https://github.com/hamiltoneyeinc/p08-tomography-comparability"

#show: opto_paper.with(
  title: "Formal Non-Comparability and Abstention Laws for Cross-Device Corneal Tomography Progression Referrals",
  running_title: "Cross-Device Corneal Tomography Non-Comparability and Abstention",
  subtitle: [Unmodified FormalGen Static Composition, Lean 4.12.0 Impossibility and Abstention Proofs, and Synthetic Rigid-Registration Tests],
  authors: ("Christopher Hamilton, O.D.",),
  affiliations: ("Hamilton Eye, Brandon, Florida, USA",),
  orcid: "0009-0007-5367-8615",
  email: "christopherhamiltonresearch@gmail.com",
  date: "December 17, 2026 (v1.1.0; first released December 9, 2026)",
  doi: "10.5281/zenodo.25333568",
  concept_doi: "10.5281/zenodo.25052819",
  keywords: (
    "keratoconus progression",
    "corneal tomography",
    "Placido topography",
    "Scheimpflug",
    "anterior segment OCT",
    "6-DOF rigid registration",
    "abstention law",
    "FormalGen",
    "Lean 4",
  ),
  abstract: [
    Keratoconus follow-up often spans two devices. A Placido topographer reports simulated keratometry (SimK) from the anterior surface, while a tomographer can report a two-surface corneal power. We ask when a change computed across such devices can be compared with a progression cutoff $tau$, here an illustrative 1.00 D. Lean 4 proofs linked to FormalGen split a symmetric error bound into an alignment term $r$ and a convention bias $b$, with $abs(Delta_"obs" - Delta_"true") <= r + b$. If $r + b >= tau$, no observation can guarantee that an eye is stable. If $r + b >= tau\/2$, no two-way rule can separate zero change from a change of $tau$. A known constant offset can be subtracted, but an uncertain one cannot: error-free separation exists if and only if the offset width plus $2r$ is below $tau$. A Placido map does not measure posterior shape or thickness. Over the declared ranges of both, the width is #R(data, "unobs_kc_width") D at a keratoconic cone. Synthetic 3D corneas illustrate these laws. A stable cone appears to change by #R(data, "wf_raw_delta") D, and a cone that steepens by #R(data, "wm_true_pr") D appears to change by #signed(R(data, "wm_raw_delta")) D. Rigid registration and one shared anterior convention recover #R(data, "wf_aligned_delta") D and #R(data, "wm_aligned_pr") D. The same registration misses an axial endpoint by #fixed(missed, 2) D, almost five times its estimated error, so the error estimates are not bounds. The surfaces omit measurement noise and biological variation. The study is not a diagnostic or treatment rule.
  ],
)

= Introduction

Timely detection of keratoconus progression guides referral for corneal cross-linking (CXL) before irreversible stromal thinning and irregular astigmatism accumulate @gomes2015 @belin2016. Under global consensus criteria, documented progression requires consistent change beyond measurement noise in at least two clinical domains: anterior corneal curvature, posterior corneal curvature, or corneal thinning or altered pachymetric progression. A single scalar cutoff is not enough @gomes2015.

In co-managed care, the baseline and follow-up examinations often come from different devices. A community clinic may capture an anterior-only Placido map and report simulated keratometry (SimK) at the keratometric index $n_k = 1.3375$. A referral center may use Scheimpflug imaging or anterior-segment optical coherence tomography (AS-OCT). It can then report a modeled two-surface corneal power with a stromal index $n_c = 1.376$ and an aqueous index $n_a = 1.336$, elevation over a best-fit sphere (BFS), and pachymetry. Both may also report a maximum anterior curvature ($K_"max"$).

Repeatability within one device has been characterized for the Pentacam HR @mcalinden2011. Agreement between devices has been studied for a combined AS-OCT and Placido instrument against Scheimpflug cameras @savini2018, and for the MS-39 against the Pentacam HR in mild to severe keratoconus @seiler2022. We ask a different question: what follows mathematically when measurements that were never harmonized are subtracted and compared with a scalar cutoff? We use $tau = 1.00$ D for anterior steepening and 15~µm for posterior elevation. Both values are illustrative.

We prove when a scalar change across devices can support a decision and when a rule must abstain, using unmodified upstream FormalGen @marom2026 and companion proofs in Lean 4.12.0. The proofs separate a known constant offset, which can be subtracted, from an offset that depends on unmeasured posterior geometry, which cannot (@fig:map). Synthetic 3D corneas and rigid registration with six degrees of freedom (6-DOF) then illustrate the laws and show where a practical error estimate fails.

#figure(
  image("figures/fig1_comparability_map.pdf", width: 100%),
  caption: [When a cross-device change supports a decision, for $tau = 1.00$ D. (a) Regions of the symmetric error budget $B$. Circles show the modeled convention bias alone for a normal cornea, a keratoconic cone, and a post-LASIK cornea (left to right). The raw scenarios and the circles lie where no observation can guarantee stability. Squares show both scenarios after registration with one anterior convention. Alignment terms are estimates and not bounds. (b) Observations that a true change of 0 or $tau$ can produce. With a known offset (here #R(data, "kc_conv_bias_cone") D) and an alignment error of ±0.20 D, the two sets are separate. When posterior shape and thickness are unseen, they overlap even without alignment error.],
) <fig:map>

= Formal Model

== FormalGen Composition

The static model has two stages. The first takes the anterior radius $R_a$, the posterior-to-anterior radius ratio $rho = R_p \/ R_a$, the central thickness $t_c$, the fixation decentration $delta$, the alignment residual $r_"align"$, and the cutoff $tau_D$. It returns SimK, the paraxial thick-cornea Gaussian power $P_G$, their difference $b_"conv"$, and a decentration tilt half-span $e_"dec"$ over a zone of radius $a_"zone"$:

$ P_"SimK" = (n_k - 1) / R_a, quad P_G = (n_c - 1) / R_a + (n_a - n_c) / (rho R_a) - t_c / n_c (n_c - 1) / R_a (n_a - n_c) / (rho R_a), $

$ b_"conv" = P_"SimK" - P_G, quad e_"dec" = (a_"zone" delta) / R_a. $

The second stage passes on $b_"conv"$ and $e_"dec"$ and returns the total budget $B = r_"align" + b_"conv"$ and the margin $tau_D - B$. All quantities use SI units (m, 1/m, and 1).

The declared domain is $R_a in [5.5, 9.5]$ mm, $rho in [0.70, 0.88]$, $t_c in [380, 620]$ µm, $delta in [0, 0.60]$ mm, $r_"align" in [0, 2.0]$ D, $tau_D in [0.5, 2.0]$ D, and $a_"zone" in [3.0, 4.5]$ mm. The indices lie in $n_a in [1.335, 1.337]$, $n_c in [1.375, 1.377]$, and $n_k in [1.337, 1.338]$. Domain preservation proves $b_"conv" in [0.30, 4.00]$ D and $e_"dec" in [0, 0.50]$ mm, so the convention bias is strictly positive everywhere in this domain. The closed form gives an actual range of about #fixed(box_low, 2) to #fixed(box_high, 2) D and a largest $e_"dec"$ of about #fixed(span_high, 3) mm.

Unmodified upstream FormalGen (commit #raw(R(data, "vendor_commit_short")), Apache-2.0) accepts this composition under Lean 4.12.0 with Mathlib. The artifact contains #R(data, "fg_static_theorems") theorems and audits the axioms of #R(data, "fg_static_axioms_audited") declarations, #n_upstream of them from FormalGen's own library. It contains no `sorry` and uses only the standard axioms `propext`, `Classical.choice`, and `Quot.sound`. The theorems cover definedness, domain preservation, nonempty domains, unit consistency, and equality with a frozen reference formula. One of them (`defined_map_1`) states only `True`, because the second stage contains no division.

== Companion Theorems

The library module `OptoFormalWave3.TomographyBridge` proves #R(data, "wave3_tomo_theorems") theorems about the scalar model. The module `Projects.P08` adds #R(data, "bridge_p08_theorems") bridges, which state results directly on FormalGen's emitted `Candidate` map. It imports the artifact through a namespace wrapper whose text transformation is checked by SHA-256. The file `Projects/P08Audit.lean` audits the axioms of all #R(data, "total_custom_theorems") theorems, which @tbl:theorems states. The optics, paraboloid geometry, and interval arguments are classical. The contribution is their machine-checked composition and its application to corneal measurements across devices.

#figure(
  table(
    columns: (3.05in, 1fr),
    align: left + top,
    toprule,
    table.header([*Lean theorem*], [*Proved statement*]),
    midrule,
    [`corneal_two_surface_vs_simk_identity`],
    [For nonzero radii and $n_c$, $P_G - P_"SimK"$ equals one explicit fraction with denominator $n_c R_a R_p$.],
    [`simk_overestimates_true_power_iff`],
    [For positive $R_a$, $R_p$, and $n_c$, $P_G < P_"SimK"$ if and only if @eq:criterion holds.],
    [`gullstrand_simk_overestimates_true_power`],
    [With $n_c = 1.376$, $n_a = 1.336$, and $n_k = 1.3375$, the same condition implies $P_G < P_"SimK"$.],
    [`posterior_only_ectasia_simk_blind`],
    [If $R_a > 0$ is unchanged, $0 < R_(p,2) < R_(p,1)$, $t_2 <= t_1$, $1 < n_c$, $n_a < n_c$, and $(n_c - 1) t_1 < n_c R_a$, then $Delta P_"SimK" = 0$ and $P_(G,2) < P_(G,1)$.],
    [`paraboloid_shift_tilt_piston_decomposition`],
    [A lateral shift of a paraboloid adds exactly the tilt and piston of @eq:shift.],
    [`decentration_elevation_bias_strict_mono_delta` \ `decentration_elevation_bias_steeper_cornea_worse`],
    [For $a, R > 0$, $e_"dec" = a delta \/ R$ increases strictly with $delta$. For $a, delta > 0$ and $0 < R_2 < R_1$, the smaller radius has the larger $e_"dec"$.],
    [`strict_non_comparability_iff`],
    [For $r_"align", b_"conv" >= 0$ and $tau > 0$, every $Delta_"obs"$ admits some $abs(Delta_"true") >= tau$ if and only if $B >= tau$.],
    [`false_alarm_from_stable_iff` \ `masked_progression_zero_obs_iff`],
    [For $tau > 0$, $Delta_"true" = 0$ can produce $Delta_"obs" >= tau$ if and only if $B >= tau$. The same condition lets $Delta_"true" = tau$ produce $Delta_"obs" = 0$.],
    [`binary_classifier_impossibility_half_tau`],
    [If $B >= tau\/2$ with $tau > 0$, no rule $RR -> "Bool"$ avoids every false alarm at $Delta_"true" = 0$ and every miss at $Delta_"true" = tau$.],
    [`three_zone_gate_soundness`],
    [$abs(Delta_"obs") < tau - B$ implies $abs(Delta_"true") < tau$, and $Delta_"obs" >= tau + B$ implies $Delta_"true" >= tau$. Every $Delta_"obs"$ from $tau - B$ up to but excluding $tau + B$ admits truths below $tau$ and at or above $tau$.],
    [`directional_offset_dichotomy`],
    [For $tau > 0$ and errors in $[b_"lo" - r_"align", b_"hi" + r_"align"]$, an error-free two-way rule for 0 and $tau$ exists if and only if $(b_"hi" - b_"lo") + 2 r_"align" < tau$.],
    midrule,
    [`p08_fg_bridge_conv_bias_positive`],
    [The emitted bias equals the library formula with $R_p = rho R_a$ and is at least 0.3 D.],
    [`p08_fg_bridge_non_comparable_iff`],
    [The emitted margin is at most 0 if and only if every $Delta_"obs"$ admits some $abs(Delta_"true") >= tau_D$.],
    [`p08_fg_bridge_decentration_elevation`],
    [The emitted $e_"dec"$ equals the library formula and lies in $[0, 0.5]$ mm.],
    bottomrule,
  ),
  caption: [Machine-checked comparability theorems (Lean 4.12.0), with $B = r_"align" + b_"conv"$. Statements about $Delta_"obs"$ and $Delta_"true"$ assume $abs(Delta_"obs" - Delta_"true") <= B$ unless an error interval is given. Names that begin with `p08` belong to `Projects.P08`, and all others belong to the library module. Every proof uses standard axioms only and contains no `sorry`.],
) <tbl:theorems>

The exact criterion for a two-surface power below SimK is

#[
  #set math.equation(numbering: "(1)")
  $ (n_c - n_k) n_c R_p + t_c (n_c - 1)(n_c - n_a) < (n_c - n_a) n_c R_a. $ <eq:criterion>
]

Posterior steepening without thickening therefore lowers $P_G$ while SimK stays the same. The SimK half of this statement holds by definition, because SimK does not take the posterior surface as an input.

For a paraboloid $z(x, y) = (x^2 + y^2) \/ (2R)$, a lateral fixation shift $delta$ adds a spurious planar tilt and an apical piston:

#[
  #set math.equation(numbering: "(1)")
  $ z(x - delta, y) - z(x, y) = -(delta / R) x + delta^2 / (2 R). $ <eq:shift>
]

== Abstention Rules

Under the symmetric model $abs(Delta_"obs" - Delta_"true") <= B$, the gate returns one of three outputs. It returns _stable_ if $abs(Delta_"obs") + B < tau$, _progression_ if $Delta_"obs" - B >= tau$, and _abstain_ otherwise. The first output guarantees $abs(Delta_"true") < tau$, and the second guarantees $Delta_"true" >= tau$. Both guarantees hold only when $B$ is a hard bound on the error.

When $B >= tau$, no observation can return _stable_. A sufficiently large observation, $Delta_"obs" >= tau + B$, still guarantees progression. Abstention between $tau - B$ and $tau + B$ is unavoidable, because such an observation admits truths on both sides of the cutoff. Abstention for strong flattening ($Delta_"obs" + B < tau$ while $abs(Delta_"obs") + B >= tau$) has another cause. Under those two conditions progression ($Delta_"true" >= tau$) is ruled out, so abstention reflects the two-sided definition of stability rather than ambiguity about progression.

The bridges place three results on FormalGen's emitted map: positive bias, the non-comparability equivalence, and the range of $e_"dec"$. The gate, the two-way impossibility, and the dichotomy are library results without a bridge. They also apply to alignment terms above the FormalGen limit of 2.0 D.

== Unseen Posterior Geometry

A device pair with a known, constant offset satisfies $b_"lo" = b_"hi"$. Subtraction then removes the offset but not the alignment error, so separation still requires $2 r_"align" < tau$. A Placido map omits $rho$ and $t_c$, and the offset is then known only as an interval. For an anterior radius of #R(data, "unobs_kc_Ra") mm, as at the keratoconic cone below, $rho in [0.70, 0.88]$ and $t_c in [380, 620]$ µm give $b_"conv"$ from #R(data, "unobs_kc_blo") to #R(data, "unobs_kc_bhi") D. The width of #R(data, "unobs_kc_width") D exceeds $tau$. At $R_a = 7.75$ mm the width is #R(data, "unobs_norm_width") D. Reversing the order of the devices changes the sign of the interval and not its width.

Subtracting a fixed population offset therefore cannot separate the two point hypotheses $Delta_"true" = 0$ and $Delta_"true" = tau$ for this mixed scalar (@fig:map(b)). The result does not apply to harmonized anterior endpoints or to rules that use several features. The ranges are the declared model domain and not a measured population distribution.

= Synthetic Corneal Model

== Test Surfaces

We evaluate analytical anterior and posterior surfaces in double precision with JAX. @tbl:surfaces lists them. Each surface has the conicoid sag

$ z_"base" (r) = r^2 / (R (1 + sqrt(1 - (1 + Q) r^2 \/ R^2))), $

and the posterior surface is offset by $t_0$. Keratoconic (KC) surfaces add a smooth Gaussian protrusion of amplitude $A_a$ or $A_p$, with a standard deviation of 1.45 mm and a center at $(0.85, -1.15)$ mm. The protrusion is shifted to vanish at the origin, so $t_0$ is the separation there.

#figure(
  table(
    columns: (1.9fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center, center, center, center, center),
    toprule,
    table.header([*Surface*], [$R_a$ (mm)], [$Q_a$], [$R_p$ (mm)], [$Q_p$], [$t_0$ (µm)], [$A_a$ (µm)], [$A_p$ (µm)]),
    midrule,
    [Normal, prolate], [7.75], [−0.26], [6.50], [−0.20], [540], [0], [0],
    [Post-myopic-LASIK, oblate], [9.00], [+0.65], [6.50], [−0.20], [440], [0], [0],
    [KC, baseline], [7.45], [−0.35], [6.10], [−0.30], [470], [80], [105],
    [KC, steepened (B)], [7.45], [−0.35], [6.10], [−0.30], [452], [92], [142],
    [KC, posterior change (C)], [7.45], [−0.35], [5.85], [−0.30], [452], [80], [142],
    bottomrule,
  ),
  caption: [Parameters of the five synthetic corneas. The post-LASIK surface has $rho =$ #R(data, "lasik_rho"). Letters name the scenarios that use the follow-up surfaces.],
) <tbl:surfaces>

== Power Operators

At each anterior point we form the symmetric $2 times 2$ shape operator in an orthonormal tangent frame. Newton iteration follows the anterior normal to the posterior surface and gives a normal stromal distance $t_"normal"$, for example #R(data, "kc_t_norm_um") µm at the KC cone. The anterior principal directions are projected onto the posterior tangent plane, and the posterior curvature tensor is expressed in those directions. A local paraxial transfer model in the thick-lens matrix form of #cite(<keating1981>, form: "prose") combines the two surfaces:

$ bold(P)_G = bold(F)_a + bold(F)_p - t_"normal" / n_c bold(F)_a bold(F)_p. $

We report the power along the steepest anterior meridian, which is the first diagonal entry of $bold(P)_G$, and the spherical equivalent $1/2 "tr"(bold(P)_G)$. The anterior normal locates the posterior point but need not be normal to the posterior surface. Oblique Snell refraction is not modeled. The outputs are modeled paraxial powers and not the ray-traced total corneal power of any vendor.

Two endpoints summarize each map over an annulus from 0.5 to 3.5 mm. The _principal_ $K_"max"$ is the largest principal curvature and is intrinsic to the surface. The _axial_ $K_"max"$ is the largest value of

$ kappa_"ax" = (partial_r z) / (r W), quad W = sqrt(1 + (partial_r z)^2 + (r^(-1) partial_theta z)^2), $

where $r$ is the distance from the point of zero slope. That point is a proxy for the specular vertex of a Placido image and not a reflection ray trace. Here, SimK means any anterior curvature scaled by $n_k - 1$. It is not the ring-averaged output of an instrument.

== Rigid Registration

Follow-up scans are rendered under an exact rigid motion $q = R(omega) p + t$, where $omega$ is a rotation vector, by implicit Newton intersection. A Levenberg-Marquardt solver then estimates all six pose parameters. It minimizes height differences at 1153 points within 3.2 mm of the axis. It uses no nearest-point search and therefore differs from the iterative closest point method of #cite(<besl1992>, form: "prose").

== Numerical Checks

*Smooth recovery.* The baseline KC surface is displaced by a rotation vector of (2.4, −1.8, 2.5)° and a translation of (0.28, −0.22, 0.06) mm. The elevation difference is then #R(data, "reg_raw_rmse_um") µm as a root-mean-square error (RMSE) and #R(data, "reg_raw_p2v_um") µm peak to valley. Registration returns a translation error of about #sci(R(data, "reg_trans_err_um")) µm, an RMSE of about #sci(R(data, "reg_post_rmse_um")) µm, and a printed rotation error of zero. The arccosine behind that zero cannot resolve angles below about $10^(-6)$ degrees. Fits of the normal and post-LASIK surfaces leave about #sci(R(data, "reg_norm_rmse_um")) and #sci(R(data, "reg_lasik_rmse_um")) µm, but an axisymmetric surface does not identify roll about its own axis. These are noiseless tests in which the model matches the data exactly.

*Sampled recovery.* We repeat the KC fit against bilinear interpolation of rasters with 25×25, 49×49, and 97×97 points. @tbl:grid lists the RMSE. The replayed pairwise log-log slopes are 1.95 and 2.02, with an overall slope of 1.99 across the three grids. On the finest raster, the pose error is still #R(data, "dicp_97_trans_um") µm and #R(data, "dicp_97_rot_deg")°, so a small height residual does not imply an equally exact pose.

*Grid refinement.* Polar grids of 16×32, 32×64, and 64×128 samples on the 8.0 mm zone give near-second-order convergence for the listed outputs, following #cite(<celik2008>, form: "prose"). Cone elevation is read at the fixed cone landmark. The finite-difference axial $K_"max"$ differs from the automatic-differentiation value by approximately #R(data, "gci_fd_vs_ana_D") D. The indices describe the discretization error of each listed output and not the accuracy of the model.

#figure(
  table(
    columns: (2.5fr, 1fr, 1fr, 1fr, 1fr, 1.15fr),
    align: (left, center, center, center, center, center),
    toprule,
    table.header([*Output*], [*Coarse*], [*Medium*], [*Fine*], [*Order $p$*], [*Fine GCI (%)*]),
    midrule,
    [Posterior cone elevation over BFS (µm)], R(data, "gci_bfs_f3"), R(data, "gci_bfs_f2"), R(data, "gci_bfs_f1"), R(data, "gci_bfs_p"), R(data, "gci_bfs_pct"),
    [Change in that elevation, scenario C], [], [], [], R(data, "gci_w3_p"), R(data, "gci_w3_pct"),
    [Posterior BFS radius], [], [], [], R(data, "gci_rbfs_p"), R(data, "gci_rbfs_pct"),
    [Axial $K_"max"$, finite difference], [], [], [], R(data, "gci_kmax_p"), R(data, "gci_kmax_pct"),
    [Mean axial curvature power], [], [], [], R(data, "gci_kmean_p"), R(data, "gci_kmean_pct"),
    midrule,
    [Raster registration RMSE (µm)], R(data, "dicp_25_rmse_um"), R(data, "dicp_49_rmse_um"), R(data, "dicp_97_rmse_um"), R(data, "dicp_p_obs"), [],
    bottomrule,
  ),
  caption: [Three-grid studies with a refinement ratio of 2 and the fine-grid convergence index (GCI). Blank cells are not stored in the receipts. The cone elevation extrapolates to #R(data, "gci_bfs_ext") µm.],
) <tbl:grid>

= Results

== Convention Bias

Even without alignment error, the modeled SimK exceeds the two-surface power by more than 1.00 D at every site in @tbl:bias. The symmetric budget then satisfies $B >= tau$, and no observed mixed-convention change can return _stable_.

#figure(
  table(
    columns: (2.2fr, 1fr, 1.2fr, 1fr),
    align: (left, center, center, center),
    toprule,
    table.header([*Evaluation site*], [*SimK (D)*], [*Two-surface (D)*], [*Bias (D)*]),
    midrule,
    [Normal cornea, apex], R(data, "norm_P_simk"), R(data, "norm_P_true"), R(data, "norm_conv_bias"),
    [KC cone, steepest meridian], R(data, "kc_P_simk_cone"), R(data, "kc_P_true_cone"), R(data, "kc_conv_bias_cone"),
    [KC base conicoid, apex without protrusion], R(data, "kc_P_simk_apex"), R(data, "kc_P_true_apex"), R(data, "kc_conv_bias_apex"),
    [Post-LASIK cornea, apex], R(data, "lasik_P_simk"), R(data, "lasik_P_true"), R(data, "lasik_conv_bias"),
    bottomrule,
  ),
  caption: [Modeled convention bias $P_"SimK" - P_G$ without alignment error. Each bias is rounded after subtraction, so one differs by 0.01 D from the difference of the printed powers.],
) <tbl:bias>

== Tilt and Decentration

The baseline KC surface has an axial $K_"max"$ of #R(data, "kc_axial_max") D and a principal $K_"max"$ of #R(data, "kc_princ_max") D. Pure tilt changes the axial endpoint without any disease change (@fig:tilt(a)). At 3°, the KC axial $K_"max"$ shifts by #R(data, "tilt_3deg_kc_ax") D, and at 5° by #R(data, "tilt_5deg_kc_ax") D. It crosses 1.00 D between 2° and 3°. The normal axial value shifts by #R(data, "tilt_3deg_norm_ax") D at 3° and by less than 0.02 D at every sampled tilt. The sampled principal $K_"max"$ of the KC surface shifts by only #R(data, "tilt_3deg_kc_pr") D at 3°, because rigid motion preserves the principal curvatures at corresponding points.

#figure(
  image("figures/fig2_tilt_decentration.pdf", width: 100%),
  caption: [Spurious change under pure rigid motion, with no disease change. (a) The axial $K_"max"$ of the keratoconic surface exceeds the illustrative 1.00 D cutoff between 2° and 3° of tilt. The normal axial value and the keratoconic principal value stay close to zero. (b) Half the difference between the elevation changes at $x = -4.0$ and $x = +4.0$ mm. The 3D surfaces (solid) exceed the paraboloid half-span $a delta \/ R$ for the base radius (dashed). At 0.30 mm the excess is about 12%.],
) <fig:tilt>

Lateral decentration also creates elevation differences (@fig:tilt(b)). At $delta = 0.30$ mm and $a = 4.0$ mm, the bias is #R(data, "dec_0p3_norm_num") µm for the normal surface and #R(data, "dec_0p3_kc_num") µm for the KC surface. The paraboloid formula gives #R(data, "dec_0p3_norm_lean") and #R(data, "dec_0p3_kc_lean") µm from the base radii, so it underestimates both. Uncorrected bias of this size is far above the 15 µm comparison value.

== Error Estimates

Each scenario below fixes the target change, both observation operators, their common annulus, and the sign of the convention difference. When the target is anterior change, harmonizing means applying one anterior operator to both anterior maps. When the target is two-surface change, one tomogram cannot restore the posterior curvature and thickness missing from an earlier Placido visit.

The alignment term is estimated without the simulated pose or the simulated true change:

$ r_"align,est" = L_"ep" dot "RMSE"_"elev" + 0.010 "D". $

The sensitivity $L_"ep"$ is 1.5 times the largest shift per micrometer over four baseline tilts of ±2° about two axes. It is #l_axial D/µm for the axial endpoint (stored as #R(data, "lip_ax_D_per_um")). For the principal endpoint, the code never returns less than 0.0020 D/µm, and this floor sets the stored value of #R(data, "lip_pr_D_per_um") D/µm. The formula needs anterior elevation from both visits, which a Placido system must reconstruct.

These estimates are heuristics and not validated worst-case bounds. The convention bias for a scenario is the difference between two map maxima, which need not occur at the same point.

== Three Scenarios

@tbl:scenarios and @fig:scenarios(a) summarize the scenarios, which the code and receipts call witnesses.

#figure(
  table(
    columns: (1.75fr, 1.2fr, 1.05fr, 0.95fr, 0.95fr, 1.55fr),
    align: (left, left, left, left, left, left),
    toprule,
    table.header([*Scenario and endpoint*], [*Imposed change*], [*Raw $Delta_"obs"$*], [*Estimated error*], [*Raw output*], [*Registered, one convention*]),
    midrule,
    [A. Stable KC, \ axial $K_"max"$], [0.00 D], [#R(data, "wf_raw_delta") D], [$B =$ #R(data, "wf_raw_B") D], [abstain], [#R(data, "wf_aligned_delta") D ± #R(data, "wf_aligned_r") D, \ stable],
    [B. Steepening KC, \ principal $K_"max"$], [#R(data, "wm_true_pr") D], [#signed(R(data, "wm_raw_delta")) D], [$B =$ #R(data, "wm_raw_B") D], [abstain], [#R(data, "wm_aligned_pr") D ± #R(data, "wm_aligned_pr_r") D, \ progression],
    [B. Steepening KC, \ axial $K_"max"$ audit], [#R(data, "wm_true_ax") D], [not evaluated], [not evaluated], [not evaluated], [#R(data, "wm_aligned_ax") D ± #R(data, "wm_aligned_ax_r") D, \ but actual error #fixed(missed, 2) D],
    [C. Posterior change, \ anterior unchanged], [elevation #R(data, "wp_cone_refit_um") µm (refit), #R(data, "wp_cone_fixed_um") µm (fixed)], [SimK \ #R(data, "wp_delta_simk") D], [not evaluable], [uninformative], [two-surface power \ #signed(R(data, "wp_cone_comeri_D")) D],
    bottomrule,
  ),
  caption: [Synthetic scenarios with $tau = 1.00$ D. Refit and fixed refer to the sphere against which posterior cone elevation is measured. The ± values are estimates and not validated bounds, so the outputs are illustrative.],
) <tbl:scenarios>

*A. False progression.* The baseline is the two-surface axial maximum from a tomographer, and the follow-up is a tilted Placido map of the same stable cornea. The raw change of #R(data, "wf_raw_delta") D combines a convention bias of +#R(data, "wf_bconv") D and a tilt shift of +#R(data, "wf_tilt_actual") D. The estimated alignment term is $#R(data, "reg_raw_rmse_um") times #l_axial + 0.010 =$ #R(data, "wf_ralign_obs") D, and $B =$ #R(data, "wf_raw_B") D. This term lies above the FormalGen limit of 2.0 D, so the library theorem applies and not the bridge. The gate abstains. After registration, with the anterior axial convention on both scans, the change is #R(data, "wf_aligned_delta") D.

*B. Masked progression.* The cornea steepens by #R(data, "wm_true_pr") D along its steepest anterior meridian. Its posterior cone elevation rises by #R(data, "wm_post_cone_refit_um") µm over a refitted sphere and by #R(data, "wm_post_cone_fixed_um") µm over the fixed baseline sphere. The two values differ because a refitted sphere absorbs part of the protrusion. The follow-up tomogram is rotated by (−1.5, 1.0, 1.5)° and shifted by (0.18, −0.12, 0.04) mm. Comparing its two-surface power with the baseline Placido value gives #signed(R(data, "wm_raw_delta")) D, a discrepancy of −#fixed(masked, 2) D. Convention bias explains #R(data, "wm_raw_bconv") D of it and leaves about −0.01 D. With an alignment term of #R(data, "wm_raw_ralign") D and $B =$ #R(data, "wm_raw_B") D, the gate abstains. After registration, with a residual of #R(data, "wm_reg_rmse_um") µm RMSE from the real shape change, one anterior convention recovers #R(data, "wm_aligned_pr") D.

#figure(
  image("figures/fig3_scenarios_grid.pdf", width: 100%),
  caption: [Scenario outcomes and grid refinement. (a) Observed change (circles), its estimated error (bars), and the imposed change (diamonds). Mixed conventions make a stable cone look progressive (A) and a steepening cone look stable (B). Registration with one anterior convention recovers both endpoints. The axial audit fails: the imposed change lies outside the estimated error. In scenario C, SimK does not move while the modeled two-surface power falls. (b) Cone elevation error over the BFS, measured from its extrapolate, and raster registration RMSE. Both follow the second-order reference slope.],
) <fig:scenarios>

*Failure on the axial endpoint.* The same registration gives an axial change of #R(data, "wm_aligned_ax") D, while the true value is #R(data, "wm_true_ax") D. The error of about #fixed(missed, 2) D is nearly 5 times the estimate of #R(data, "wm_aligned_ax_r") D ($#R(data, "wm_reg_rmse_um") times #l_axial + 0.010$). The rule would still return _progression_ with that estimate. With the actual error as its budget, it would abstain. This counterexample shows that a small height RMSE does not bound the drift of an axial curvature, which depends on derivatives of the height, when the shape itself changes. It favors intrinsic principal-curvature endpoints in this model.

*C. Posterior change.* The anterior surface is identical, while the posterior base and cone steepen and the base separation falls from 470 to 452 µm. SimK changes by #R(data, "wp_delta_simk") D by construction, so an anterior-only map cannot evaluate this change. Posterior cone elevation rises from #R(data, "wp_base_cone_um") to #R(data, "wp_follow_cone_um") µm over refitted spheres (#R(data, "wp_cone_refit_um") µm) and by #R(data, "wp_cone_fixed_um") µm over the fixed baseline sphere. The modeled two-surface power changes by #signed(R(data, "wp_cone_comeri_D")) D along the steepest meridian of the cone, by #signed(R(data, "wp_cone_se_D")) D as a spherical equivalent, and by #signed(R(data, "wp_apex_power_D")) D at the apex of the base conicoid.

= Scope and Limits

@tbl:scope separates what is proved, what is simulated, and what still needs clinical measurement.

#figure(
  table(
    columns: (1.35in, 1fr),
    align: left + top,
    toprule,
    table.header([*Evidence layer*], [*Scope and status in this study*]),
    midrule,
    [Mathematically proved \ (Lean 4.12.0)],
    [Conditional theorems for declared scalar error models: the two-surface and SimK discrepancy, SimK blindness to posterior change, paraboloid decentration, the abstention equivalence, the two-way impossibility and the offset dichotomy for two point hypotheses, and the gate with its unavoidable ambiguity interval. On FormalGen's emitted map: positive bias, the non-comparability equivalence, and the range of $e_"dec"$.],
    [Numerically simulated \ (3D JAX)],
    [A local paraxial two-surface model along anterior normals, near-second-order convergence (fine GCI of #R(data, "gci_bfs_pct")%, #R(data, "gci_w3_pct")%, and #R(data, "gci_kmax_pct")% for cone elevation, its change, and axial $K_"max"$), noiseless pose recovery, raster registration with an order of #R(data, "dicp_p_obs"), and three scenarios. They include one failure of the error estimate (#fixed(missed, 2) D against #R(data, "wm_aligned_ax_r") D).],
    [Requires clinical \ measurement],
    [Bias, repeatability, and covariance of each endpoint on each device pair, with probabilistic coverage stated separately from the deterministic theorems, together with consensus criteria that use several clinical domains @gomes2015.],
    bottomrule,
  ),
  caption: [Separation of proved scalar laws, synthetic tests, and clinical questions that this study does not answer.],
) <tbl:scope>

*No clinical claim.* The study gives mathematical and computational principles for a gate. It is not a cleared medical device and not a standalone directive for CXL treatment.

*Surface model.* The analytical surfaces omit epithelial remodeling, tear-film noise, oblique Snell refraction, ray distortion through scarred stroma, and clinical test-retest variance @mcalinden2011 @seiler2022.

*Hard bounds and repeatability.* For two independent Gaussian measurements with equal within-subject standard deviation $S_w$, $1.96 sqrt(2) S_w approx 2.77 S_w$ is a 95% repeatability limit and not a hard bound. Using it as $B$ does not carry over the guarantees of the theorems.

*Verified code.* The Lean theorems concern real numbers. The Python simulator and the demonstration script are tested but not formally verified. Although both Python gate functions convert IEEE-754 inputs via `Decimal.from_float` (which the historical review describes as exact boundary arithmetic), subsequent `Decimal` operations round at Python's default 28-digit precision: at `delta_obs = 0.03`, `r_align = 0.10`, `b_conv = 0.87`, and `tau = 1.0`, the exact rational sum of the three float inputs equals 1 (admitting $Delta_"true" = 1.00$ D), yet both functions return `CERTIFIED_STABLE` where the Lean rule requires abstention. The demonstration script applies the gate to fixed example inputs that differ from the scenarios. Its functions for reading surface files are not called, and its elevation difference pairs points by file order without checking their coordinates.

*Gate history.* All #receipt.checks.len() recorded checks pass: #checks.total_count named checks, the replayed acceptance of the FormalGen artifact, and the audit of axioms and wrapper. The file `evidence/expected.json` holds #limits.len() thresholds and labels them as frozen before the simulation, but the public record cannot confirm that order. Six further checks were added during an internal adversarial review that first blocked the work on #review.blocking_findings_closed.len() issues. The review led to the offset dichotomy, the estimates without simulated truth, the angular term in the finite differences, and the matched-meridian power model. The study was replayed afterward, and the review record gives a final verdict of approved. The receipt stores only pass flags for these checks. One check, `observable_envelope_soundness_W1_W2`, concerns whether the estimates contain the simulated error. The worker computes that test for both stages of A and for the principal endpoint of B. It does not compute it for the axial endpoint of B, where the estimate fails.
#assert.eq(review.verdict, "APPROVED")

= Conclusion and Discussion

Cross-device change fails as a scalar for two different reasons, and they need different remedies. Misalignment is a property of the two scans. Registration can reduce it, and an endpoint that does not depend on the viewing axis suffers less from it. Convention bias is a property of the quantity itself. No amount of registration removes it, and subtraction removes only the part that is known.

This distinction gives a practical order of work. First express both visits in one anterior convention, then register, and only then compare the change with a cutoff. If the question concerns the posterior surface and one visit is anterior-only, the missing data cannot be computed, and the comparison should stop there.

The axial failure is a warning about error estimates in general. A sensitivity calibrated on rigid tilts of one shape does not cover a change in shape, yet that change is what progression monitoring looks for. An estimate that is used as a bound must be tested on changing corneas and not only on moved ones.

We propose paired measurements of the same eyes on both devices, with repeated scans and a common anterior export. They would show whether the interval width found here is realistic and how often a gate would abstain. A measured posterior distribution narrower than the declared ranges would shrink the width and could restore separation for some eyes.

= Disclosures and Availability

*Financial disclosures.* The author has no financial interest in any corneal topography or tomography manufacturer.

*Commercial disclosures.* The author is developing separate proprietary software that reads corneal exports from multiple devices and supports clinical referral. That software is not part of this release. The repository also describes commercial licensing in `LICENSE-COMMERCIAL.md`.

*Availability.* Proofs, axiom audits, simulation code, a demonstration script, and receipts are distributed under Apache-2.0 at #link(repo) (Zenodo DOI #doi_link("10.5281/zenodo.25333568")\; concept DOI #doi_link("10.5281/zenodo.25052819")). FormalGen is at #link("https://github.com/lamm-mit/FormalGen").

*Missing build inputs.* The public tree does not contain everything needed to rebuild the proofs or replay the full study. Rebuilding the proofs also requires a Lean project with Mathlib and FormalGen's `Static` module. The full replay also requires the replay script (`verify_p08.sh`), the FormalGen model file (`formalgen_p08.py`), and the sandbox runner. The simulation worker, `sim/p08_sandbox_worker.py`, runs on its own with JAX when it is given an output path. The raw solver output (`sim_raw.json`) is not included, so only its digest and the rounded values in `evidence/results.json` are public. The five-digit axial sensitivity comes from that output.

*Reproduction.* The figures (Python 3 with `numpy`, `matplotlib`, and the Liberation Sans font) and this document (Typst 0.15.1) can be regenerated from the repository root:

```bash
python3 paper/make_figures.py
typst compile --root . --creation-timestamp 1797465600 paper/paper.typ paper/paper.pdf
```

The figure script reruns the study with a NumPy port of the worker, because the receipts do not store the curves. It stops if any simulated value in `evidence/results.json` disagrees at the stored precision. Registration residuals at the rounding floor are checked only against their gates.

#set list(tight: true, spacing: 0.30em)
*Version history.* Version 1.1.0 revises the text and figures and leaves the proofs, study code, and receipts of v1.0.0 (#doi_link("10.5281/zenodo.25052820")) unchanged. It corrects or clarifies the following points in the v1.0.0 text:

- *Bridges.* Version 1.0.0 said that the bridges apply the gate guarantees to FormalGen's map. They cover positive bias, the non-comparability equivalence, and the range of $e_"dec"$ only. The comment above the third bridge also claims monotonicity in $delta$, which only a library theorem proves. @tbl:theorems now names all #R(data, "total_custom_theorems") theorems. Version 1.0.0 named none of them.
- *Registration method.* Version 1.0.0 called the raster fit iterative closest point. The code minimizes height differences without a nearest-point search. The receipt keys with the prefix `dicp` are preserved.
- *Rotation.* The stated pose angles are components of a rotation vector and not Euler angles.
- *Reported power.* Version 1.0.0 said that the steepest-meridian power comes from the symmetrized matrix. The reported values use the steepest anterior meridian. The largest eigenvalue of the symmetrized matrix is computed but not stored in the receipts.
- *Endpoint name.* The endpoint that v1.0.0 called tangential $K_"max"$ is the largest principal curvature.
- *Sensitivity.* The principal sensitivity of #R(data, "lip_pr_D_per_um") D/µm is a floor in the code and not a calibrated value.
- *Raster slopes.* Version 1.0.0 printed pairwise slopes of 1.93 and 2.06 (computed from rounded values) and an overall slope of 1.99. Replaying the raster study gives pairwise slopes of 1.95 and 2.02 and an overall slope of 1.99 (and the rounded receipt values together with the stored order 1.93 yield rounded two-decimal slope estimates of #slopes.at(0) to #slopes.at(1) and #slopes.at(2) to #slopes.at(3), with middle RMSE about #fixed(mid_low, 3) to #fixed(mid_high, 3) µm).
- *Normal tilt shift.* The shift of #R(data, "tilt_3deg_norm_ax") D is the value at 3° and not the largest over the sweep.
- *Output labels.* The labels `VERIFIED_STABLE` and `VERIFIED_PROGRESSION` of v1.0.0 do not occur in the code, which uses a different prefix for the same two outputs.
- *Scenario details.* The pose in scenario B, the apex power change in scenario C, and the orders for axial $K_"max"$ and mean axial power are new in the text.
- *Availability.* Version 1.0.0 said that the materials were available by request and that no public archive existed. They are public.
- *Figures.* Three pure vector drawings (`paper/figures/*.pdf`) replace the duplicate raster copies in `paper/` (preserved verbatim in `evidence/`). Panel (b) of @fig:map is new. Decentration now has its own panel in @fig:tilt, with a paraboloid reference for both surfaces. @fig:scenarios(a) adds the estimated errors and the axial audit.

The preserved `evidence/receipt.json` lists a PDF digest (`70869d3d...`) that differs from the digest of the released v1.0.0 PDF in `SHA256SUMS` (`e3e6e987...`). The PubMed identifiers of v1.0.0 are retained in `paper/refs.yml` (correcting the Savini 2018 PMID to `29672435`).

#show bibliography: set par(spacing: 0.40em)
#bibliography("refs.yml", style: "harvard-cite-them-right", title: [References])
