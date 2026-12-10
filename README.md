# Formal Non-Comparability and Abstention Laws for Cross-Device Corneal Tomography Progression Referrals

> **Status: Preprint — not yet peer reviewed.** All formal Lean 4 theorems verify mathematical properties of the stated optical/physical models (`[propext, Classical.choice, Quot.sound]` only); numerical solvers and modeled witnesses are not clinical prescribing directives or regulatory clearances.

**Author:** Christopher Hamilton, O.D. (`christopherhamiltonresearch@gmail.com`)  

## Verified Key Findings
- **Unmodified FormalGen Static Proof Artifact (`84c9d2a5`):** 27 Lean 4.12.0 theorems and 53 audited declarations (`accepted = True`, zero `sorry`, standard axioms only), proving strict positivity of SimK-minus-two-surface convention bias (`b_conv >= 0.30 D`) across the clinical box `R_a in [5.5, 9.5] mm`, `rho = R_p/R_a in [0.70, 0.88]`, `t_c in [380, 620] um`.
- **Lean 4.12.0 Impossibility & Abstention Theorems (`OptoFormalWave3.TomographyBridge` + `Projects.P08`, 16 audited theorems):**
  - Exact thick-cornea Gaussian vs. SimK (`n = 1.3375`) discrepancy and *posterior-only subclinical ectasia blindness* (`Delta R_a = 0, Delta R_p < 0 => Delta SimK = 0` while `Delta P_true < 0`).
  - Exact paraboloid decentration tilt/piston decomposition and strict steep-cornea elevation amplification (`R_2 < R_1 => e_dec(R_1) < e_dec(R_2)`).
  - **Abstention Equivalence Theorem:** Strict non-comparability (empty machine-checked-stability zone), false-alarm reachability from a stable eye, and complete masking of threshold progression to zero observed change are each equivalent to `r_align + b_conv >= tau`.
  - **Binary-Classifier Impossibility:** Whenever `r_align + b_conv >= tau / 2`, no binary classifier without an explicit abstention state can simultaneously avoid false progression alarms and missed progression.
  - Soundness and tightness of the 3-zone referral gating law (`VERIFIED_STABLE`, `VERIFIED_PROGRESSION`, `NOT_COMPARABLE`).
- **Independent 3D Float64 JAX Differential-Geometry & 6-DOF $SE(3)$ Registration Solver (`bwrap --unshare-net`):**
  - Uniform `r = 2.0` 3-grid polar Celik GCI (`16x32 -> 32x64 -> 64x128`): posterior BFS cone elevation `p_obs = 1.967`, fine GCI `0.0631%`; discrete FD axial `K_max` fine GCI `0.0015%`; discrete raster 6-DOF ICP RMSE converges at `p_obs = 1.93` (`0.95 -> 0.25 -> 0.060 um`).
  - Convention bias alone exceeds `1.00 D` on normal prolate (`1.07 D`), keratoconic (`1.70 D` at cone), and post-myopic-LASIK (`1.79 D`) corneas.
  - Pure `3 deg` ocular tilt shifts Purkinje-centered axial `K_max` by `+1.35 D` on keratoconus vs. `+0.012 D` on normal eyes, while intrinsic principal `K_max` stays invariant (`+0.003 D`).
  - **Witness A (False Progression):** Stable keratoconic eye yields raw `+1.91 D` (elevation RMSE `127.46 um`) -> gated `NOT_COMPARABLE`; after 6-DOF alignment and convention unification -> `0.0000 D` (`VERIFIED_STABLE`).
  - **Witness B (Masked Progression):** True progression (`+1.90 D` tangential/principal, `+1.58 D` axial, `+17.19 um` refit / `+32.25 um` fixed-BFS cone elevation) appears as `-0.27 D` raw -> gated `NOT_COMPARABLE`; recovered as `+1.90 D` (`VERIFIED_PROGRESSION`) on the same unified tangential endpoint with zero-oracle observable budget.
  - **Witness C (Posterior-Only Ectasia):** Zero anterior SimK shift (`0.00 D`) while matched cone-apex posterior elevation rises `+17.90 um` refit (`+24.86 um` fixed-BFS) and co-meridional cone two-surface power shifts `-0.95 D`.

---

## Licensing & Inquiries

Open-research repository (Apache-2.0). Commercial licensing inquiries: `christopherhamiltonresearch@gmail.com`.
