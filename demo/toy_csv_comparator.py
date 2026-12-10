"""Open Apache-2.0 single-schema toy corneal surface CSV comparator (Project P08).

Demonstrates the formally verified 3-zone cross-device comparability gate
(CERTIFIED_STABLE / CERTIFIED_PROGRESSION / NOT_COMPARABLE) on a single generic
Cartesian elevation CSV format (`x_mm,y_mm,z_mm`).
"""
from __future__ import annotations

import csv
from decimal import Decimal
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


N_C = 1.376
N_A = 1.336
N_K = 1.3375


@dataclass(frozen=True)
class ToyScanSummary:
    device_convention: str  # "simk_13375" or "two_surface_gaussian"
    Ra_mm: float
    Rp_mm: float | None
    t_mm: float | None
    reported_power_D: float


def gaussian_two_surface_power_D(Ra_mm: float, Rp_mm: float, t_mm: float) -> float:
    Ra, Rp, tc = Ra_mm * 1e-3, Rp_mm * 1e-3, t_mm * 1e-3
    pa = (N_C - 1.0) / Ra
    pp = (N_A - N_C) / Rp
    return pa + pp - (tc / N_C) * pa * pp


def simk_power_D(Ra_mm: float) -> float:
    return (N_K - 1.0) / (Ra_mm * 1e-3)


def evaluate_comparability_gate(
    delta_obs_D: float,
    r_align_D: float,
    b_conv_D: float,
    tau_D: float = 1.0,
) -> dict[str, float | str]:
    """Exact 3-zone Abstention Gate verified in OptoFormalWave3.TomographyBridge.
    Uses exact Decimal conversion of IEEE-754 floats so boundary inequalities
    (e.g., tau=1, r_align=2^-53) cannot misclassify due to float rounding."""
    if r_align_D < 0.0 or b_conv_D < 0.0 or tau_D <= 0.0:
        raise ValueError("Invalid non-negativity/positivity precondition for gate.")
    d_obs = Decimal.from_float(float(delta_obs_D))
    d_ral = Decimal.from_float(float(r_align_D))
    d_bcv = Decimal.from_float(float(b_conv_D))
    d_tau = Decimal.from_float(float(tau_D))
    budget_dec = d_ral + d_bcv
    margin_dec = d_tau - budget_dec
    if budget_dec >= d_tau:
        decision = "CERTIFIED_PROGRESSION" if d_obs >= d_tau + budget_dec else "NOT_COMPARABLE"
    elif abs(d_obs) < d_tau - budget_dec:
        decision = "CERTIFIED_STABLE"
    elif d_obs >= d_tau + budget_dec:
        decision = "CERTIFIED_PROGRESSION"
    else:
        decision = "NOT_COMPARABLE"
    return {
        "delta_obs_D": float(delta_obs_D),
        "r_align_D": float(r_align_D),
        "b_conv_D": float(b_conv_D),
        "B_total_D": float(budget_dec),
        "tau_D": float(tau_D),
        "safe_margin_D": float(margin_dec),
        "decision": decision,
    }


def load_generic_surface_csv(path: Path) -> list[tuple[float, float, float]]:
    pts: list[tuple[float, float, float]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            pts.append((float(row["x_mm"]), float(row["y_mm"]), float(row["z_mm"])))
    return pts


def surface_elevation_rmse_um(
    pts_a: Iterable[tuple[float, float, float]],
    pts_b: Iterable[tuple[float, float, float]],
) -> float:
    diffs = [(zb - za) ** 2 for (_, _, za), (_, _, zb) in zip(pts_a, pts_b)]
    if not diffs:
        return 0.0
    return math.sqrt(sum(diffs) / len(diffs)) * 1000.0


if __name__ == "__main__":
    # Illustrative example matching the P08 paper's cross-device keratoconus handoff
    b_conv = simk_power_D(5.80) - gaussian_two_surface_power_D(5.80, 4.70, 0.45)
    print("Convention bias (SimK - Two-Surface):", round(b_conv, 3), "D")
    print("Unaligned cross-device gate:", evaluate_comparability_gate(1.85, 0.35, b_conv, tau_D=1.0))
    print("Aligned unified-convention gate:", evaluate_comparability_gate(0.01, 0.02, 0.0, tau_D=1.0))
