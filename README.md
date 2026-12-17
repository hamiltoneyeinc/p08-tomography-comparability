# Formal Non-Comparability and Abstention Laws for Cross-Device Corneal Tomography Progression Referrals

> **Status: Preprint — not yet peer reviewed.** All formal Lean 4 theorems verify mathematical properties of the stated optical/physical models (`[propext, Classical.choice, Quot.sound]` only); numerical solvers and modeled scenarios are not diagnostic rules, clinical prescribing directives, or regulatory clearances.

**Author:** Christopher Hamilton, O.D. (ORCID [0009-0007-5367-8615](https://orcid.org/0009-0007-5367-8615); `christopherhamiltonresearch@gmail.com`)

[Paper (PDF)](paper/paper.pdf) · [Typst source](paper/paper.typ) · [Figure script](paper/make_figures.py) · [Results](evidence/results.json) · [Checks](evidence/checks.json) · [Expected gates](evidence/expected.json) · [Historical receipt](evidence/receipt.json) · [Lean audit](evidence/lean_audit.json) · [Demo](demo/toy_csv_comparator.py) · [Lean proofs](lean/) · [License](LICENSE)

- **Preprint PDF (10 pages, v1.1.0):** [`paper/paper.pdf`](paper/paper.pdf) (SHA-256 `7f9434593128eef935d0ae39ae859b6665ac95dda485df4b37145ad4f7313dab`)
- **Zenodo DOI (`v1.1.0`):** [`10.5281/zenodo.25333568`](https://doi.org/10.5281/zenodo.25333568) (evergreen concept DOI: [`10.5281/zenodo.25052819`](https://doi.org/10.5281/zenodo.25052819); historical `v1.0.0`: [`10.5281/zenodo.25052820`](https://doi.org/10.5281/zenodo.25052820))

## Abstract
Keratoconus follow-up often spans two devices. A Placido topographer reports simulated keratometry (SimK) from the anterior surface, while a tomographer can report a two-surface corneal power. We ask when a change computed across such devices can be compared with a progression cutoff τ, here an illustrative 1.00 D. Lean 4 proofs linked to FormalGen split a symmetric error bound into an alignment term r and a convention bias b, with |Δ_obs − Δ_true| ≤ r + b. If r + b ≥ τ, no observation can guarantee that an eye is stable. If r + b ≥ τ/2, no two-way rule can separate zero change from a change of τ. A known constant offset can be subtracted, but an uncertain one cannot: error-free separation exists if and only if the offset width plus 2r is below τ. A Placido map does not measure posterior shape or thickness. Over the declared ranges of both, the width is 2.05 D at a keratoconic cone. Synthetic 3D corneas illustrate these laws. A stable cone appears to change by +1.91 D, and a cone that steepens by +1.90 D appears to change by −0.27 D. Rigid registration and one shared anterior convention recover 0.0000 D and +1.90 D. The same registration misses an axial endpoint by 0.35 D, almost five times its estimated error, so the error estimates are not bounds. The surfaces omit measurement noise and biological variation. The study is not a diagnostic or treatment rule.

## Verified Key Findings (Strictly Mathematical & Synthetic Optical Models — Not a Diagnostic Rule)
- **Unmodified FormalGen Static Proof Artifact (`84c9d2a5`):** 27 Lean 4.12.0 theorems and 53 audited declarations (including 8 from FormalGen's own library; `accepted = True`, zero `sorry`, standard axioms only), proving `b_conv in [0.30, 4.00] D` and `e_dec in [0, 0.50] mm` across `R_a in [5.5, 9.5] mm`, `rho = R_p / R_a in [0.70, 0.88]`, `t_c in [380, 620] um` (one theorem, `defined_map_1`, states only `True`).
- **Library (`OptoFormalWave3.TomographyBridge`, 13 theorems) & Bridges (`Projects.P08`, 3 bridges; all 16 audited in `lean/Projects/P08Audit.lean`):**
  - The 3 FormalGen bridges transfer positive convention bias (`>= 0.30 D`), the non-comparability equivalence (`tau_D - B <= 0` iff every `Delta_obs` admits `|Delta_true| >= tau_D`), and the `e_dec in [0, 0.5] mm` range to FormalGen's emitted `Candidate` map.
  - The 13 library theorems cover the exact two-surface Gaussian vs. SimK discrepancy, posterior-only ectasia blindness of SimK, paraboloid tilt/piston decomposition and strict steep-cornea amplification, abstention equivalence (`r_align + b_conv >= tau`), binary-classifier impossibility (`r_align + b_conv >= tau/2`), soundness and tightness of the three-zone gate (`stable`, `progression`, `abstain`), and the directional offset dichotomy (`(b_hi - b_lo) + 2 r_align < tau`, yielding width `2.05 D` at a keratoconic cone and `1.54 D` at `R_a = 7.75 mm`).
- **Independent 3D Float64 JAX Differential-Geometry & 6-DOF Rigid-Registration Tests (`bwrap` sandbox):**
  - **Grid refinement (`16x32 -> 32x64 -> 64x128`, `r = 2.0`):** Posterior cone elevation over BFS `p = 1.967`, fine GCI `0.0631%` (change `0.0522%`); finite-difference axial `K_max` `p = 1.835`, fine GCI `0.0015%`; mean axial power `p = 1.983`, fine GCI `0.0012%`; raster height-difference Levenberg–Marquardt registration RMSE (`25x25 -> 49x49 -> 97x97`) `0.95 -> 0.25 -> 0.060 um`, `p = 1.93` (replayed pairwise slopes `1.95` and `2.02`, overall slope `1.99`; rounded receipt values yield rounded two-decimal slope estimates `1.94–1.96` and `2.02–2.05`; fine-raster pose error `2.54 um`, `0.117 deg`).
  - **Convention bias & pure rigid tilt:** Modeled SimK minus steepest-meridian two-surface power exceeds `1.00 D` across normal (`1.07 D`), keratoconic cone (`1.70 D`), KC base conicoid (`1.28 D`), and post-LASIK (`1.79 D`) corneas. Pure `3 deg` tilt shifts axial `K_max` by `+1.35 D` on KC (`+1.92 D` at `5 deg`) vs. `+0.012 D` on normal (under `0.02 D` across the sweep), while largest principal curvature shifts by only `+0.003 D`.
  - **Three synthetic scenarios (`tau = 1.00 D`, heuristic `r_align,est = L_ep * RMSE_elev + 0.010 D` with `L_axial = 0.02867 D/um` and principal floor `0.0020 D/um`):**
    - **Scenario A (Stable KC, false progression):** Raw `+1.91 D` (`B = 5.17 D`, `abstain`) -> after registration and shared anterior axial convention, `0.0000 +/- 0.010 D` (`stable`).
    - **Scenario B (Steepening KC, masked progression & axial audit failure):** True `+1.90 D` principal (`+1.58 D` axial) appears as `-0.27 D` raw (`B = 2.33 D`, `abstain`); shared anterior principal convention recovers `+1.90 +/- 0.014 D` (`progression`). On the axial endpoint, the same registration gives `+1.23 +/- 0.072 D`, missing the `+1.58 D` truth by `0.35 D` (almost `5x` the heuristic estimate), demonstrating that the error estimates are not worst-case bounds.
    - **Scenario C (Posterior-only change):** SimK changes `0.00 D` by construction while posterior cone elevation rises `+17.90 um` (refit BFS) / `+24.86 um` (fixed BFS) and modeled two-surface power shifts `-0.95 D` (`-0.92 D` SE, `-0.28 D` apex).

## Verify Released Artifacts & Reproduce Figures, Paper & Demo (Offline)
To verify the integrity of the downloaded release files without rebuilding:

```bash
sha256sum -c SHA256SUMS
```

To regenerate the three pure vector figures (which rerun the 3D surface and registration study in NumPy and verify 84 stored receipt values) and manuscript PDF from source (requires Python 3.12+ with `numpy`, `matplotlib` — release PDFs were rendered with `matplotlib 3.11.2` and embed its producer string — the `Liberation Sans` system font, and `typst 0.15.1`):

```bash
python3 paper/make_figures.py
typst compile --root . --creation-timestamp 1797465600 paper/paper.typ paper/paper.pdf
```

To run the standalone toy comparator demonstration script:

```bash
bash demo/run_open_demo.sh
```

*(Note on `demo/toy_csv_comparator.py` and Python gate boundary arithmetic: the demo applies the three-zone gate to fixed example inputs that differ from the paper scenarios; its CSV reader functions are not called by default and pair points by file order without coordinate matching. In addition, although both `demo/toy_csv_comparator.py` and `sim/p08_sandbox_worker.py` convert IEEE-754 floats via `Decimal.from_float`, subsequent `Decimal` arithmetic rounds at Python's default 28-digit precision: at `delta_obs = 0.03`, `r_align = 0.10`, `b_conv = 0.87`, `tau = 1.0`, the exact rational sum of the three float inputs equals `1` (admitting `Delta_true = 1.00 D`), yet both preserved v1.0.0 functions return `CERTIFIED_STABLE` where the Lean rule requires abstention.)*

External-environment proof & solver replay commands (not self-contained in this public archive; require the unbundled inputs listed below):

```bash
# Standalone JAX 3D surface and registration worker:
python3 sim/p08_sandbox_worker.py /tmp/p08_raw.json
# Inside an external Lean 4.12.0 + Mathlib + FormalGen (Static) project:
lake build OptoFormalWave3.TomographyBridge Projects.P08 Projects.P08Audit
# Historical full-replay entry point recorded in evidence/receipt.json is the unbundled verify_p08.sh.
```

*(Note on byte-for-byte regeneration and historical receipts: Using a different `matplotlib` version updates the PDF producer metadata inside `paper/figures/*.pdf` and changes the SHA-256 digests of regenerated PDFs relative to `SHA256SUMS`, even when plotted geometry matches. In `v1.1.0`, the two duplicate raster copies `paper/fig1_p08_abstention_phase_and_decentration.png` and `paper/fig2_p08_witnesses_and_registration.png` are removed from `paper/` while their byte-identical archival copies remain preserved in `evidence/`. The preserved `evidence/receipt.json` records PDF digest `70869d3d...`, which differs from the locked v1.0.0 PDF `e3e6e987...` and the v1.1.0 PDF above.)*

## Release History
- **v1.1.0 (2026-12-17):** Rewrites the manuscript to Rule 18 house style with clickable DOI and arXiv links across all 9 references (`paper/refs.yml`, preserving PubMed IDs, correcting Savini 2018 PMID to `29672435`, and preserving Celik `p. 078001`), replaces duplicate `paper/*.png` copies (retained verbatim in `evidence/`) with three pure `Liberation Sans` vector PDFs (`paper/make_figures.py`, verifying 84 values against `evidence/results.json`), adds Figure 1(b) separability intervals, Figure 2(b) decentration panel, and Figure 3(a) error bars & axial failure audit, and fixes v1.0.0 inaccuracies on exact bridge scope (3 bridges), height-difference Levenberg–Marquardt registration vs. ICP, rotation vectors vs. Euler angles, steepest anterior meridian vs. symmetrized matrix, largest principal curvature vs. tangential `K_max`, principal sensitivity floor (`0.0020 D/um`), raster convergence slopes (`1.94–1.96`, `2.02–2.05`), normal-eye tilt sweep maximum vs. `3 deg`, output labels, axial audit exclusion from `observable_envelope_soundness_W1_W2`, and missing rebuild inputs. All v1.0.0 Lean files, study code, demo, and evidence receipts are preserved unchanged.
- **v1.0.0 (2026-12-09):** First public release (`10.5281/zenodo.25052820`).

## Citation
```bibtex
@misc{hamilton2026p08tomography,
  author    = {Hamilton, Christopher},
  title     = {Formal Non-Comparability and Abstention Laws for Cross-Device Corneal Tomography Progression Referrals},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  version   = {1.1.0},
  doi       = {10.5281/zenodo.25333568},
  url       = {https://doi.org/10.5281/zenodo.25333568}
}
```

---

## Licensing & Inquiries

Open-research repository (Apache-2.0). Commercial licensing options are described in `LICENSE-COMMERCIAL.md`. Inquiries: `christopherhamiltonresearch@gmail.com`.
