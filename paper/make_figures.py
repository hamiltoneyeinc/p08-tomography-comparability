#!/usr/bin/env python3
"""Generate the three figures of paper/paper.typ as pure vector PDFs (pass --png for 300-DPI PNG copies).

Run from the repository root: python3 paper/make_figures.py

The public receipts store rounded headline values only, not the sweep curves or the raw solver output. This script
therefore reruns the study with a NumPy port of sim/p08_sandbox_worker.py in which analytic derivatives replace
automatic differentiation. check_receipts() compares every simulated value in evidence/results.json with the port at
the stored precision and stops the run on any disagreement. Residuals at the rounding floor are checked against their
gates only. The port shares the formulas of the worker, so agreement shows reproducibility. Figures are drawn at their
placed width, so font sizes print at true size.
"""
import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import NullLocator

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper" / "figures"


def load(name):
    return json.loads((ROOT / "evidence" / name).read_text(encoding="utf-8"))


results = load("results.json")
expected = load("expected.json")
receipt = load("receipt.json")
checks = load("checks.json")
limits = expected["checks"]
TAU = expected["progression_threshold_D"]

WIDTH = 6.80  # placed width in inches (letter page, 0.85 in side margins)

# Study inputs, as set in sim/p08_sandbox_worker.py (millimeters, degrees, and diopters)
N_C, N_A, N_K = 1.376, 1.336, 1.3375
ZONE = 4.0  # radius of the best-fit-sphere and decentration zone
ANNULUS = (0.5, 3.5)  # radii searched for curvature maxima
REGISTERED = 3.2  # radius of the registered zone
CONE = (0.85, -1.15)
SIGMA2 = 1.45**2
FLOOR = 0.01  # constant term of every alignment estimate
PRINCIPAL_FLOOR = 0.002  # smallest principal-curvature sensitivity that the worker accepts (D per micrometer)
TILTS = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
SHIFTS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
POSE_A = np.array([*np.deg2rad([2.4, -1.8, 2.5]), 0.28, -0.22, 0.06])
POSE_B = np.array([*np.deg2rad([-1.5, 1.0, 1.5]), 0.18, -0.12, 0.04])
POLAR_GRIDS = ((16, 32), (32, 64), (64, 128))
RASTERS = (25, 49, 97)
RASTER_HALF_SPAN = 4.2

BLACK = "#000000"
GRID = "#5a6772"
# Okabe-Ito colors
BLUE = "#0072B2"
GREEN = "#009E73"
ORANGE = "#E69F00"
PURPLE = "#CC79A7"
VERMILLION = "#D55E00"
# Light tints of green, orange, and vermillion for the three regions
TINTS = ("#cdeade", "#fbeccb", "#f8e2d5")

MARK = dict(markeredgecolor=BLACK, markeredgewidth=0.4)
MASK = dict(facecolor="white", edgecolor="none", pad=1.0)
LEGEND = dict(frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, fancybox=False, handlelength=1.8,
              handletextpad=0.5, labelspacing=0.3, columnspacing=1.0, borderpad=0.3, borderaxespad=0.2)

# Stop if Liberation Sans is missing instead of silently substituting another font.
font_manager.findfont("Liberation Sans", fallback_to_default=False)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans",
    "mathtext.sf": "Liberation Sans",
    "mathtext.tt": "Liberation Sans",
    "mathtext.cal": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "mathtext.fallback": None,
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.titlepad": 6,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "text.color": BLACK,
    "axes.edgecolor": BLACK,
    "axes.labelcolor": BLACK,
    "xtick.color": BLACK,
    "ytick.color": BLACK,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def require(condition, message):
    if not condition:
        raise ValueError(f"Receipt check failed: {message}")


def stored(key):
    """Numeric value of a receipt, which is stored as a rounded string."""
    return float(results[key])


# Closed forms -------------------------------------------------------------------------------------------------------

def simk(front):
    return (N_K - 1.0) / front * 1e3


def gaussian(front, back, depth):
    """Paraxial two-surface power (D) from radii and thickness in millimeters."""
    f, b = (N_C - 1.0) / front * 1e3, (N_A - N_C) / back * 1e3
    return f + b - depth * 1e-3 / N_C * f * b


def offset_interval(front):
    """Smallest and largest SimK minus two-surface power over the unobserved posterior box at a fixed front radius."""
    return (simk(front) - gaussian(front, 0.88 * front, 0.62), simk(front) - gaussian(front, 0.70 * front, 0.38))


# Surfaces -----------------------------------------------------------------------------------------------------------
# A surface is a function of (x, y) that returns z, z_x, z_y, z_xx, z_xy, z_yy.

def surface(radius, asphericity, offset=0.0, amplitude=0.0):
    """Conicoid with an optional Gaussian protrusion that is shifted to vanish at the origin."""
    shape = 1.0 + asphericity
    rise = amplitude * math.exp(-(CONE[0] ** 2 + CONE[1] ** 2) / (2.0 * SIGMA2))

    def evaluate(x, y):
        r2 = x * x + y * y
        root = np.sqrt(radius * radius - shape * r2)
        c = shape / root**3
        dx, dy = x - CONE[0], y - CONE[1]
        g = -amplitude * np.exp(-(dx * dx + dy * dy) / (2.0 * SIGMA2))
        return (
            offset + r2 / (radius + root) + g + rise,
            x / root - g * dx / SIGMA2,
            y / root - g * dy / SIGMA2,
            1.0 / root + c * x * x + g * (dx * dx / SIGMA2 - 1.0) / SIGMA2,
            c * x * y + g * dx * dy / SIGMA2**2,
            1.0 / root + c * y * y + g * (dy * dy / SIGMA2 - 1.0) / SIGMA2,
        )

    return evaluate


def skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def rotation(omega):
    """Rodrigues rotation for a rotation vector in radians."""
    theta2 = float(omega @ omega)
    k = skew(omega)
    if theta2 < 1e-12:
        return np.eye(3) + (1.0 - theta2 / 6.0) * k + (0.5 - theta2 / 24.0) * (k @ k)
    theta = math.sqrt(theta2)
    return np.eye(3) + math.sin(theta) / theta * k + (1.0 - math.cos(theta)) / theta2 * (k @ k)


def right_jacobian(omega):
    theta2 = float(omega @ omega)
    k = skew(omega)
    if theta2 < 1e-12:
        return np.eye(3) - 0.5 * k + (k @ k) / 6.0
    theta = math.sqrt(theta2)
    return np.eye(3) - (1.0 - math.cos(theta)) / theta2 * k + (theta - math.sin(theta)) / theta**3 * (k @ k)


def moved(base, pose):
    """Height map of the rigidly moved surface q = R p + t, solved by eight Newton steps as in the worker."""
    rot, shift = rotation(pose[:3]), pose[3:]

    def evaluate(x, y):
        dx, dy = x - shift[0], y - shift[1]
        dz = base(dx, dy)[0]
        for _ in range(8):
            px, py, pz = [rot[0, k] * dx + rot[1, k] * dy + rot[2, k] * dz for k in range(3)]
            height, gx, gy = base(px, py)[:3]
            dz = dz - (pz - height) / (rot[2, 2] - gx * rot[2, 0] - gy * rot[2, 1])
        px, py = [rot[0, k] * dx + rot[1, k] * dy + rot[2, k] * dz for k in range(2)]
        _, gx, gy, hxx, hxy, hyy = base(px, py)

        # Differentiate the implicit equation p_z - base(p_x, p_y) = 0 with p = R^T (q - t).
        grad = [rot[i, 2] - rot[i, 0] * gx - rot[i, 1] * gy for i in range(3)]

        def hess(i, j):
            return -(rot[i, 0] * rot[j, 0] * hxx + rot[i, 1] * rot[j, 1] * hyy
                     + (rot[i, 0] * rot[j, 1] + rot[i, 1] * rot[j, 0]) * hxy)

        zx, zy = -grad[0] / grad[2], -grad[1] / grad[2]
        slope = (zx, zy)

        def second(i, j):
            return -(hess(i, j) + hess(i, 2) * slope[j] + hess(j, 2) * slope[i]
                     + hess(2, 2) * slope[i] * slope[j]) / grad[2]

        return dz + shift[2], zx, zy, second(0, 0), second(0, 1), second(1, 1)

    return evaluate


def inverse(pose):
    return np.concatenate([-pose[:3], -(rotation(pose[:3]).T @ pose[3:])])


def polar(rings, spokes, outer, inner=0.0, center=(0.0, 0.0)):
    """Polar grid with trapezoidal area weights. A grid that starts at zero keeps one center point of zero weight."""
    radius = np.linspace(inner, outer, rings + 1)
    theta = np.linspace(0.0, 2.0 * math.pi, spokes, endpoint=False)
    weight = radius.copy()
    weight[0] *= 0.5
    weight[-1] *= 0.5
    first = 1 if inner == 0.0 else 0
    rr, tt = np.meshgrid(radius[first:], theta, indexing="ij")
    ww = np.broadcast_to(weight[first:, None], rr.shape).ravel()
    x, y = (center[0] + rr * np.cos(tt)).ravel(), (center[1] + rr * np.sin(tt)).ravel()
    if first:
        x, y, ww = np.concatenate([[center[0]], x]), np.concatenate([[center[1]], y]), np.concatenate([[0.0], ww])
    return x, y, ww / ww.sum()


def vertex(front):
    """Point of zero slope, used as a proxy for the coaxial specular vertex."""
    x = y = 0.0
    for _ in range(12):
        _, gx, gy, hxx, hxy, hyy = front(x, y)
        if math.hypot(gx, gy) < 1e-13:
            break
        det = hxx * hyy - hxy * hxy
        x, y = x - (hyy * gx - hxy * gy) / det, y - (hxx * gy - hxy * gx) / det
    return float(x), float(y)


# Power maps ---------------------------------------------------------------------------------------------------------

def power_maps(front, back, x, y, origin):
    """Anterior and two-surface powers (D) at anterior points. All arrays are one-dimensional."""
    za, pa, qa, hxx, hxy, hyy = front(x, y)
    one = np.ones_like(za)
    wa = np.sqrt(1.0 + pa * pa + qa * qa)
    normal = np.stack([-pa, -qa, one]) / wa
    e1 = np.stack([one, 0.0 * one, pa]) / np.sqrt(1.0 + pa * pa)
    e2 = np.cross(normal, e1, axis=0)

    def form(a, b):
        return (a[0] * b[0] * hxx + (a[0] * b[1] + a[1] * b[0]) * hxy + a[1] * b[1] * hyy) / wa

    shape = np.moveaxis(np.array([[form(e1, e1), form(e1, e2)], [form(e1, e2), form(e2, e2)]]), -1, 0)
    curvature, vectors = np.linalg.eigh(shape)
    flat, steep = [vectors[:, 0, k] * e1 + vectors[:, 1, k] * e2 for k in range(2)]
    k_flat, k_steep = curvature[:, 0], curvature[:, 1]

    # Follow the anterior normal to the posterior surface.
    depth = np.maximum(back(x, y)[0] - za, 0.1)
    for _ in range(6):
        height, gx, gy = back(x + depth * normal[0], y + depth * normal[1])[:3]
        depth = depth - (za + depth * normal[2] - height) / (normal[2] - gx * normal[0] - gy * normal[1])
    xb, yb = x + depth * normal[0], y + depth * normal[1]
    _, pb, qb, bxx, bxy, byy = back(xb, yb)
    wb = np.sqrt(1.0 + pb * pb + qb * qb)
    normal_b = np.stack([-pb, -qb, one]) / wb

    # Posterior normal curvature along the projected anterior principal directions.
    u1 = steep - np.sum(steep * normal_b, axis=0) * normal_b
    u1 = u1 / np.linalg.norm(u1, axis=0)
    u2 = flat - np.sum(flat * normal_b, axis=0) * normal_b
    u2 = u2 - np.sum(u2 * u1, axis=0) * u1
    u2 = u2 / np.linalg.norm(u2, axis=0)
    back_steep, back_flat = [(u[0] * u[0] * bxx + 2.0 * u[0] * u[1] * bxy + u[1] * u[1] * byy) / wb for u in (u1, u2)]

    def combine(ka, kb):
        f, b = (N_C - 1.0) * 1e3 * ka, (N_A - N_C) * 1e3 * kb
        return f + b - depth * 1e-3 / N_C * f * b

    dx, dy = x - origin[0], y - origin[1]
    dxb, dyb = xb - origin[0], yb - origin[1]
    axial = (dx * pa + dy * qa) / ((dx * dx + dy * dy) * wa)
    axial_b = (dxb * pb + dyb * qb) / ((dxb * dxb + dyb * dyb) * wb)
    keratometric = (N_K - 1.0) * 1e3
    return {
        "axial": keratometric * axial,
        "axial_two": combine(axial, axial_b),
        "principal": keratometric * k_steep,
        "principal_two": combine(k_steep, back_steep),
        "equivalent": 0.5 * (combine(k_steep, back_steep) + combine(k_flat, back_flat)),
        "depth": depth,
    }


def map_maxima(front, back):
    """Map maxima over the 0.5 to 3.5 mm annulus around the zero-slope vertex."""
    origin = vertex(front)
    x, y, _ = polar(32, 96, ANNULUS[1], ANNULUS[0], origin)
    maps = power_maps(front, back, x, y, origin)
    return {name: float(np.max(values)) for name, values in maps.items()}


def at_cone(front, back):
    maps = power_maps(front, back, np.array([CONE[0]]), np.array([CONE[1]]), (0.0, 0.0))
    return {name: float(values[0]) for name, values in maps.items()}


# Best-fit sphere and grid convergence -------------------------------------------------------------------------------

def best_fit_sphere(back, rings, spokes):
    """Area-weighted least-squares sphere (x0, y0, z0, R) by Gauss-Newton iteration."""
    x, y, weight = polar(rings, spokes, ZONE)
    points = np.stack([x, y, back(x, y)[0]], axis=1)
    root = np.sqrt(weight)
    sphere = np.array([0.0, 0.0, points[0, 2] + 7.0, 7.0])
    for _ in range(20):
        delta = points - sphere[:3]
        distance = np.linalg.norm(delta, axis=1)
        residual = root * (distance - sphere[3])
        jacobian = -root[:, None] * np.column_stack([delta / distance[:, None], np.ones(len(distance))])
        step = np.linalg.solve(jacobian.T @ jacobian + 1e-12 * np.eye(4), -jacobian.T @ residual)
        sphere = sphere + step
        if np.linalg.norm(step) < 1e-13:
            break
    return sphere


def cone_elevation(back, sphere):
    """Height of the cone landmark in front of a sphere (micrometers)."""
    x, y = CONE
    z = sphere[2] - math.sqrt(sphere[3] ** 2 - (x - sphere[0]) ** 2 - (y - sphere[1]) ** 2)
    return float(1e3 * (z - back(x, y)[0]))


def polar_axial(front, rings, spokes):
    """Maximum and area-weighted mean of finite-difference axial curvature power (D)."""
    cx, cy = vertex(front)
    radius = np.linspace(0.0, ZONE, rings + 1)
    theta = np.linspace(0.0, 2.0 * math.pi, spokes, endpoint=False)
    rr, tt = np.meshgrid(radius, theta, indexing="ij")
    z = front(cx + rr * np.cos(tt), cy + rr * np.sin(tt))[0]
    step_r, step_t = ZONE / rings, 2.0 * math.pi / spokes
    radial = (z[2:] - z[:-2]) / (2.0 * step_r)
    inner = z[1:-1]
    angular = (np.roll(inner, -1, axis=1) - np.roll(inner, 1, axis=1)) / (2.0 * step_t)
    ring = radius[1:-1, None]
    power = (N_K - 1.0) * 1e3 * radial / (ring * np.sqrt(1.0 + radial**2 + (angular / ring) ** 2))
    keep = (radius[1:-1] >= ANNULUS[0]) & (radius[1:-1] <= ANNULUS[1])
    power, weight = power[keep], radius[1:-1][keep].copy()
    weight[0] *= 0.5
    weight[-1] *= 0.5
    return float(np.max(power)), float(np.sum(weight * np.mean(power, axis=1)) / np.sum(weight))


def convergence(coarse, medium, fine):
    """Observed order, Richardson extrapolate, and fine-grid index (%) for a refinement ratio of 2."""
    ratio = (coarse - medium) / (medium - fine)
    require(ratio > 1.0, "changes shrink under refinement")
    extrapolate = (ratio * fine - medium) / (ratio - 1.0)
    return math.log2(ratio), extrapolate, 125.0 * abs((fine - medium) / fine) / (ratio - 1.0)


# Registration -------------------------------------------------------------------------------------------------------

def raster(front, size):
    """Bilinear interpolation of a sampled height map. Returns z and its slopes."""
    axis = np.linspace(-RASTER_HALF_SPAN, RASTER_HALF_SPAN, size)
    h = float(axis[1] - axis[0])
    xx, yy = np.meshgrid(axis, axis, indexing="ij")
    grid = front(xx, yy)[0]

    def evaluate(x, y):
        u = np.clip((x + RASTER_HALF_SPAN) / h, 0.0, size - 1.000001)
        v = np.clip((y + RASTER_HALF_SPAN) / h, 0.0, size - 1.000001)
        i, j = np.floor(u).astype(int), np.floor(v).astype(int)
        fx, fy = u - i, v - j
        a, b, c, d = grid[i, j], grid[i + 1, j], grid[i, j + 1], grid[i + 1, j + 1]
        z = (1 - fx) * (1 - fy) * a + fx * (1 - fy) * b + (1 - fx) * fy * c + fx * fy * d
        return z, ((1 - fy) * (b - a) + fy * (d - c)) / h, ((1 - fx) * (c - a) + fx * (d - b)) / h

    return evaluate


def register(reference, target):
    """Levenberg-Marquardt pose that minimizes height differences to the target. Returns the pose and RMSE (um)."""
    x, y, _ = polar(24, 48, REGISTERED)
    points = np.stack([x, y, reference(x, y)[0]], axis=1)

    def linearize(pose):
        rot = rotation(pose[:3])
        q = points @ rot.T + pose[3:]
        z, zx, zy = target(q[:, 0], q[:, 1])[:3]
        right = right_jacobian(pose[:3])
        columns = [np.cross(right[:, k], points) @ rot.T for k in range(3)]
        columns += [np.broadcast_to(np.eye(3)[k], points.shape) for k in range(3)]
        return q[:, 2] - z, np.stack([c[:, 2] - zx * c[:, 0] - zy * c[:, 1] for c in columns], axis=1)

    pose, damping = np.zeros(6), 1e-4
    residual, jacobian = linearize(pose)
    cost = 0.5 * float(residual @ residual)
    for _ in range(40):
        step = np.linalg.solve(jacobian.T @ jacobian + damping * np.eye(6), -jacobian.T @ residual)
        trial_residual, trial_jacobian = linearize(pose + step)
        trial = 0.5 * float(trial_residual @ trial_residual)
        if trial < cost:
            pose, cost, residual, jacobian = pose + step, trial, trial_residual, trial_jacobian
            damping = max(0.25 * damping, 1e-12)
            if np.linalg.norm(step) < 1e-12:
                break
        else:
            damping = min(5.0 * damping, 1e6)
    return pose, 1e3 * math.sqrt(float(np.mean(residual**2)))


def height_difference(first, second, rings, spokes):
    """RMSE and peak-to-valley difference of two height maps over the registered zone (micrometers)."""
    x, y, _ = polar(rings, spokes, REGISTERED)
    delta = 1e3 * (second(x, y)[0] - first(x, y)[0])
    return math.sqrt(float(np.mean(delta**2))), float(np.ptp(delta))


# Study --------------------------------------------------------------------------------------------------------------

NORMAL = (surface(7.75, -0.26), surface(6.50, -0.20, 0.540))
LASIK = (surface(9.00, 0.65), surface(6.50, -0.20, 0.440))
KC = (surface(7.45, -0.35, 0.0, 0.080), surface(6.10, -0.30, 0.470, 0.105))
KC_GROWN = (surface(7.45, -0.35, 0.0, 0.092), surface(6.10, -0.30, 0.452, 0.142))
KC_POSTERIOR = (surface(7.45, -0.35, 0.0, 0.080), surface(5.85, -0.30, 0.452, 0.142))


def move_both(pair, pose):
    return moved(pair[0], pose), moved(pair[1], pose)


@lru_cache(maxsize=None)
def tilt_sweep():
    """Change of the map maxima under tilt about the x axis (D)."""
    start_kc, start_normal = map_maxima(*KC), map_maxima(*NORMAL)
    rows = {"kc_axial": [], "normal_axial": [], "kc_principal": []}
    for degrees in TILTS:
        pose = np.array([math.radians(degrees), 0.0, 0.0, 0.0, 0.0, 0.0])
        kc, normal = map_maxima(*move_both(KC, pose)), map_maxima(*move_both(NORMAL, pose))
        rows["kc_axial"].append(kc["axial"] - start_kc["axial"])
        rows["kc_principal"].append(kc["principal"] - start_kc["principal"])
        rows["normal_axial"].append(normal["axial"] - start_normal["axial"])
    return rows


def decentration_bias(front, shift):
    """Half the difference of the height changes at x = -4 mm and x = +4 mm (micrometers)."""
    change = [front(x - shift, 0.0)[0] - front(x, 0.0)[0] for x in (-ZONE, ZONE)]
    return 500.0 * abs(float(change[0] - change[1]))


@lru_cache(maxsize=None)
def sensitivities():
    """Axial and principal sensitivity (D per micrometer) before the principal floor is applied."""
    start = map_maxima(*KC)
    axial = principal = 0.0
    for wx, wy in ((2.0, 0.0), (-2.0, 0.0), (0.0, 2.0), (0.0, -2.0)):
        pair = move_both(KC, np.array([math.radians(wx), math.radians(wy), 0.0, 0.0, 0.0, 0.0]))
        rmse = height_difference(KC[0], pair[0], 24, 48)[0]
        tilted = map_maxima(*pair)
        axial = max(axial, abs(tilted["axial"] - start["axial"]) / rmse)
        principal = max(principal, abs(tilted["principal"] - start["principal"]) / rmse)
    return 1.5 * axial, 1.5 * principal


@lru_cache(maxsize=None)
def scenarios():
    l_axial, l_principal = sensitivities()
    l_principal = max(l_principal, PRINCIPAL_FLOOR)
    base, grown = map_maxima(*KC), map_maxima(*KC_GROWN)

    # A: stable cone, tomography baseline, tilted Placido follow-up, axial maximum
    pair_a = move_both(KC, POSE_A)
    pose_a, residual_a = register(KC[0], pair_a[0])
    tilted = map_maxima(*pair_a)
    aligned_a = map_maxima(*move_both(pair_a, inverse(pose_a)))
    rmse_a, valley_a = height_difference(KC[0], pair_a[0], 32, 64)
    bias_a = base["axial"] - base["axial_two"]

    # B: steepening cone, Placido baseline, tilted tomography follow-up, principal maximum
    pair_b = move_both(KC_GROWN, POSE_B)
    pose_b, residual_b = register(KC[0], pair_b[0])
    tilted_b = map_maxima(*pair_b)
    aligned_b = map_maxima(*move_both(pair_b, inverse(pose_b)))
    rmse_b, _ = height_difference(KC[0], pair_b[0], 32, 64)
    return {
        "pose_a": pose_a, "residual_a": residual_a, "rmse_a": rmse_a, "valley_a": valley_a,
        "bias_a": bias_a, "shift_a": tilted["axial"] - base["axial"],
        "raw_a": tilted["axial"] - base["axial_two"], "r_raw_a": l_axial * rmse_a + FLOOR,
        "aligned_a": aligned_a["axial"] - base["axial"], "r_aligned_a": l_axial * residual_a + FLOOR,
        "residual_b": residual_b,
        "bias_b": tilted_b["principal"] - tilted_b["principal_two"],
        "true_b": grown["principal"] - base["principal"], "true_b_axial": grown["axial"] - base["axial"],
        "raw_b": tilted_b["principal_two"] - base["principal"], "r_raw_b": l_principal * rmse_b + FLOOR,
        "aligned_b": aligned_b["principal"] - base["principal"], "r_aligned_b": l_principal * residual_b + FLOOR,
        "aligned_b_axial": aligned_b["axial"] - base["axial"], "r_aligned_b_axial": l_axial * residual_b + FLOOR,
    }


@lru_cache(maxsize=None)
def sphere_study():
    """Posterior cone elevation on three grids, with the changes of scenarios B and C (micrometers)."""
    spheres = [best_fit_sphere(KC[1], *grid) for grid in POLAR_GRIDS]
    base = [cone_elevation(KC[1], sphere) for sphere in spheres]
    posterior = [cone_elevation(KC_POSTERIOR[1], best_fit_sphere(KC_POSTERIOR[1], *grid)) for grid in POLAR_GRIDS]
    return {
        "radius": [float(sphere[3]) for sphere in spheres],
        "base": base,
        "posterior": posterior,
        "jump": [after - before for after, before in zip(posterior, base)],
        "fixed_c": cone_elevation(KC_POSTERIOR[1], spheres[-1]) - base[-1],
        "refit_b": cone_elevation(KC_GROWN[1], best_fit_sphere(KC_GROWN[1], *POLAR_GRIDS[-1])) - base[-1],
        "fixed_b": cone_elevation(KC_GROWN[1], spheres[-1]) - base[-1],
    }


@lru_cache(maxsize=None)
def raster_study():
    """Fit RMSE (um), translation error (um), and rotation error (degrees) on three rasters."""
    target = moved(KC[0], POSE_A)
    rows = []
    for size in RASTERS:
        pose, rmse = register(KC[0], raster(target, size))
        trace = float(np.trace(rotation(pose[:3]).T @ rotation(POSE_A[:3])))
        angle = math.degrees(math.acos(min(1.0, max(-1.0, 0.5 * (trace - 1.0)))))
        rows.append((rmse, 1e3 * float(np.linalg.norm(pose[3:] - POSE_A[3:])), angle))
    return rows


# Receipt checks -----------------------------------------------------------------------------------------------------

def texts_convention():
    cone = at_cone(*KC)
    posterior = at_cone(*KC_POSTERIOR)
    base = map_maxima(*KC)
    radius = (N_K - 1.0) * 1e3 / cone["principal"]
    low, high = offset_interval(radius)
    normal_low, normal_high = offset_interval(7.75)
    texts = {
        "unobs_kc_Ra": f"{radius:.2f}",
        "unobs_kc_blo": f"{low:.2f}",
        "unobs_kc_bhi": f"{high:.2f}",
        "unobs_kc_width": f"{high - low:.2f}",
        "unobs_norm_width": f"{normal_high - normal_low:.2f}",
        "lasik_rho": f"{6.50 / 9.00:.3f}",
        "kc_P_simk_cone": f"{cone['principal']:.2f}",
        "kc_P_true_cone": f"{cone['principal_two']:.2f}",
        "kc_conv_bias_cone": f"{cone['principal'] - cone['principal_two']:.2f}",
        "kc_t_norm_um": f"{1e3 * cone['depth']:.1f}",
        "kc_axial_max": f"{base['axial']:.2f}",
        "kc_princ_max": f"{base['principal']:.2f}",
        "wp_cone_comeri_D": f"{posterior['principal_two'] - cone['principal_two']:+.2f}",
        "wp_cone_se_D": f"{posterior['equivalent'] - cone['equivalent']:+.2f}",
        "wp_apex_power_D": f"{gaussian(7.45, 5.85, 0.452) - gaussian(7.45, 6.10, 0.470):+.2f}",
        "wp_delta_simk": f"{simk(7.45) - simk(7.45):.2f}",
    }
    for front, back, depth, names in (
        (7.75, 6.50, 0.540, ("norm_P_simk", "norm_P_true", "norm_conv_bias")),
        (9.00, 6.50, 0.440, ("lasik_P_simk", "lasik_P_true", "lasik_conv_bias")),
        (7.45, 6.10, 0.470, ("kc_P_simk_apex", "kc_P_true_apex", "kc_conv_bias_apex")),
    ):
        values = (simk(front), gaussian(front, back, depth), simk(front) - gaussian(front, back, depth))
        texts.update({name: f"{value:.2f}" for name, value in zip(names, values)})
    return texts


def texts_convergence():
    study = sphere_study()
    axial = [polar_axial(KC[0], *grid) for grid in POLAR_GRIDS]
    order, extrapolate, index = convergence(*study["base"])
    texts = {
        "gci_bfs_f3": f"{study['base'][0]:.3f}",
        "gci_bfs_f2": f"{study['base'][1]:.3f}",
        "gci_bfs_f1": f"{study['base'][2]:.3f}",
        "gci_bfs_ext": f"{extrapolate:.3f}",
        "gci_bfs_p": f"{order:.3f}",
        "gci_bfs_pct": f"{index:.4f}",
        "gci_fd_vs_ana_D": f"{abs(axial[2][0] - map_maxima(*KC)['axial']):.4f}",
        "wp_base_cone_um": f"{study['base'][2]:.2f}",
        "wp_follow_cone_um": f"{study['posterior'][2]:.2f}",
        "wp_cone_refit_um": f"{study['jump'][2]:+.2f}",
        "wp_cone_fixed_um": f"{study['fixed_c']:+.2f}",
        "wm_post_cone_refit_um": f"{study['refit_b']:+.2f}",
        "wm_post_cone_fixed_um": f"{study['fixed_b']:+.2f}",
    }
    for name, values in (("w3", study["jump"]), ("rbfs", study["radius"]), ("kmax", [row[0] for row in axial]),
                         ("kmean", [row[1] for row in axial])):
        order, _, index = convergence(*values)
        texts[f"gci_{name}_p"] = f"{order:.3f}"
        texts[f"gci_{name}_pct"] = f"{index:.4f}"
    coarse, medium, fine = raster_study()
    texts.update({
        "dicp_25_rmse_um": f"{coarse[0]:.2f}",
        "dicp_49_rmse_um": f"{medium[0]:.2f}",
        "dicp_97_rmse_um": f"{fine[0]:.3f}",
        "dicp_97_trans_um": f"{fine[1]:.2f}",
        "dicp_97_rot_deg": f"{fine[2]:.3f}",
        "dicp_p_obs": f"{convergence(coarse[0], medium[0], fine[0])[0]:.2f}",
    })
    return texts


def texts_sweeps():
    tilt = {name: dict(zip(TILTS, values)) for name, values in tilt_sweep().items()}
    texts = {
        "tilt_3deg_kc_ax": f"{tilt['kc_axial'][3.0]:+.2f}",
        "tilt_5deg_kc_ax": f"{tilt['kc_axial'][5.0]:+.2f}",
        "tilt_3deg_norm_ax": f"{tilt['normal_axial'][3.0]:+.3f}",
        "tilt_3deg_kc_pr": f"{tilt['kc_principal'][3.0]:+.3f}",
    }
    for name, pair, radius in (("norm", NORMAL, 7.75), ("kc", KC, 7.45)):
        texts[f"dec_0p3_{name}_num"] = f"{decentration_bias(pair[0], 0.3):.1f}"
        texts[f"dec_0p3_{name}_lean"] = f"{1e3 * ZONE * 0.3 / radius:.1f}"
    return texts


def texts_scenarios():
    s = scenarios()
    l_axial, l_principal = sensitivities()
    raw_a, raw_b = s["r_raw_a"] + s["bias_a"], s["r_raw_b"] + s["bias_b"]
    return {
        "lip_ax_D_per_um": f"{l_axial:.4f}",
        "lip_pr_D_per_um": f"{max(l_principal, PRINCIPAL_FLOOR):.4f}",
        "reg_raw_rmse_um": f"{s['rmse_a']:.2f}",
        "reg_raw_p2v_um": f"{s['valley_a']:.1f}",
        "wf_raw_delta": f"{s['raw_a']:+.2f}",
        "wf_bconv": f"{s['bias_a']:.2f}",
        "wf_tilt_actual": f"{s['shift_a']:.2f}",
        "wf_ralign_obs": f"{s['r_raw_a']:.2f}",
        "wf_raw_B": f"{raw_a:.2f}",
        "wf_raw_margin": f"{TAU - raw_a:+.2f}",
        "wf_aligned_delta": f"{abs(s['aligned_a']):.4f}",
        "wf_aligned_r": f"{s['r_aligned_a']:.3f}",
        "wm_true_pr": f"{s['true_b']:+.2f}",
        "wm_true_ax": f"{s['true_b_axial']:+.2f}",
        "wm_raw_delta": f"{s['raw_b']:+.2f}",
        "wm_raw_bconv": f"{s['bias_b']:.2f}",
        "wm_raw_ralign": f"{s['r_raw_b']:.2f}",
        "wm_raw_B": f"{raw_b:.2f}",
        "wm_raw_margin": f"{TAU - raw_b:+.2f}",
        "wm_reg_rmse_um": f"{s['residual_b']:.2f}",
        "wm_aligned_pr": f"{s['aligned_b']:+.2f}",
        "wm_aligned_pr_r": f"{s['r_aligned_b']:.3f}",
        "wm_aligned_ax": f"{s['aligned_b_axial']:+.2f}",
        "wm_aligned_ax_r": f"{s['r_aligned_b_axial']:.3f}",
    }


def check_statements():
    """Statements in the text that no stored receipt covers."""
    s = scenarios()
    l_axial, l_principal = sensitivities()
    require(f"{l_axial:.5f}" == "0.02867", f"five-digit axial sensitivity {l_axial:.5f}")
    require(l_principal < PRINCIPAL_FLOOR, f"principal sensitivity {l_principal:.6f} lies below its floor")
    missed = s["true_b_axial"] - s["aligned_b_axial"]
    require(abs(missed - 0.35) < 0.01, f"axial residual of about 0.35 D ({missed:.4f})")
    tilt = tilt_sweep()
    require(tilt["kc_axial"][2] < TAU < tilt["kc_axial"][3], "keratoconic shift crosses 1.00 D between 2 and 3 degrees")
    largest = max(abs(value) for value in tilt["normal_axial"])
    require(tilt["normal_axial"][3] < largest < 0.02, f"largest normal shift {largest:.4f} D")
    rmse = [row[0] for row in raster_study()]
    slopes = math.log2(rmse[0] / rmse[1]), math.log2(rmse[1] / rmse[2])
    overall = 0.5 * math.log2(rmse[0] / rmse[2])
    require(f"{slopes[0]:.2f}" == "1.95" and f"{slopes[1]:.2f}" == "2.02" and f"{overall:.2f}" == "1.99",
            f"raster slopes {slopes}, overall {overall:.5f}")


def check_gates():
    require(receipt["all_passed"] and all(check["passed"] for check in receipt["checks"]), "all stored gates passed")
    require(len(receipt["checks"]) == 30, "thirty stored gates")
    require(checks["all_passed"] and checks["passed_count"] == checks["total_count"] == 28, "28 named checks")
    require(len(limits) == 22, "22 thresholds in expected.json")
    require(results == receipt["metrics"], "results.json equals the metrics of the replay receipt")
    s = scenarios()
    angle_gate = limits["registration_rot_recovery_deg"]["max_deg"]
    require(stored("reg_rot_err_deg") <= angle_gate, "stored rotation error")
    require(math.degrees(np.linalg.norm(s["pose_a"][:3] - POSE_A[:3])) <= angle_gate, "recomputed rotation error")
    shift_gate = limits["registration_trans_recovery_um"]["max_um"]
    require(max(stored("reg_trans_err_um"), 1e3 * np.linalg.norm(s["pose_a"][3:] - POSE_A[3:])) <= shift_gate,
            "translation error")
    rmse_gate = limits["registration_surface_rmse_after_um"]["max_um"]
    others = [register(pair[0], moved(pair[0], POSE_A))[1] for pair in (NORMAL, LASIK)]
    require(max(s["residual_a"], *others, stored("reg_post_rmse_um"), stored("reg_norm_rmse_um"),
                stored("reg_lasik_rmse_um")) <= rmse_gate, "registration residuals")
    for key, name in (("norm_conv_bias", "normal_conv_bias_exceeds_1D"), ("lasik_conv_bias", "post_lasik_conv_bias_D"),
                      ("kc_conv_bias_cone", "kc_conv_bias_D")):
        require(limits[name]["min_D"] <= stored(key) <= limits[name]["max_D"], name)
    order = limits["gci_bfs_post_elev_p_obs"]
    require(order["min_p"] <= stored("gci_bfs_p") <= order["max_p"], "order of the best-fit-sphere elevation")
    require(stored("gci_bfs_pct") <= limits["gci_bfs_post_elev_fine_pct"]["max_pct"], "best-fit-sphere index")
    require(stored("gci_kmax_pct") <= limits["gci_discrete_kmax_fine_pct"]["max_pct"], "axial maximum index")


def check_receipts():
    """Stop unless the port reproduces every simulated value in the receipts."""
    texts = {**texts_convention(), **texts_convergence(), **texts_sweeps(), **texts_scenarios()}
    wrong = [f"{key}: computed {text}, stored {results.get(key)}" for key, text in texts.items()
             if text != results.get(key)]
    require(not wrong, "\n  " + "\n  ".join(wrong))
    gates_only = {"reg_trans_err_um", "reg_rot_err_deg", "reg_post_rmse_um", "reg_norm_rmse_um", "reg_lasik_rmse_um"}
    formal = {"fg_static_theorems", "fg_static_axioms_audited", "wave3_tomo_theorems", "bridge_p08_theorems",
              "total_custom_theorems", "vendor_commit_short"}
    require(set(results) == set(texts) | gates_only | formal,
            f"every receipt is covered: {sorted(set(results) ^ (set(texts) | gates_only | formal))}")
    check_statements()
    check_gates()
    print(f"Receipts agree: {len(texts)} values recomputed")


# Figures ------------------------------------------------------------------------------------------------------------

def add_axes_inches(fig, left, bottom, width, height):
    """Add axes at a position given in inches."""
    fig_w, fig_h = fig.get_size_inches()
    return fig.add_axes([left / fig_w, bottom / fig_h, width / fig_w, height / fig_h])


def add_grid(ax, **kwargs):
    ax.grid(linestyle="--", linewidth=0.5, color=GRID, alpha=0.3, **kwargs)


def save(fig, name, write_png):
    """Write the vector PDF embedded in the paper and, on request, a 300-DPI PNG."""
    OUT.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT / f"{name}.pdf"
    fig.savefig(pdf_path, metadata={"CreationDate": None})
    print(f"Generated {pdf_path.relative_to(ROOT)}")
    if write_png:
        png_path = OUT / f"{name}.png"
        fig.savefig(png_path, dpi=300)
        print(f"Generated {png_path.relative_to(ROOT)}")
    plt.close(fig)


def fig1_comparability_map(write_png):
    fig = plt.figure(figsize=(WIDTH, 2.95))
    s = scenarios()
    cone = at_cone(*KC)
    cone_bias = cone["principal"] - cone["principal_two"]

    # (a) Regions of the symmetric error budget
    ax = add_axes_inches(fig, 0.45, 0.48, 2.65, 2.15)
    x_max, y_max = 2.4, 4.2
    ax.add_patch(Rectangle((0, 0), x_max, y_max, facecolor=TINTS[2], edgecolor="none", zorder=0))
    ax.fill([0, TAU, 0], [0, 0, TAU], facecolor=TINTS[1], edgecolor="none", zorder=0.1)
    ax.fill([0, TAU / 2, 0], [0, 0, TAU / 2], facecolor=TINTS[0], edgecolor="none", zorder=0.2)
    ax.plot([0, TAU], [TAU, 0], color=BLACK, linewidth=1.2, zorder=2)
    ax.plot([0, TAU / 2], [TAU / 2, 0], color=BLACK, linewidth=1.0, linestyle="--", zorder=2)
    biases = [simk(7.75) - gaussian(7.75, 6.50, 0.540), cone_bias, simk(9.00) - gaussian(9.00, 6.50, 0.440)]
    top = dict(linestyle="none", clip_on=False, zorder=5, **MARK)
    ax.plot(biases, [0, 0, 0], marker="o", markersize=5, color=BLUE, **top)
    ax.plot([s["bias_a"]], [s["r_raw_a"]], marker="^", markersize=6.5, color=VERMILLION, **top)
    ax.plot([s["bias_b"]], [s["r_raw_b"]], marker="D", markersize=5.5, color=PURPLE, **top)
    ax.plot([0, 0], [s["r_aligned_a"], s["r_aligned_b"]], marker="s", markersize=5, color=GREEN, **top)
    ax.text(s["bias_a"] - 0.09, s["r_raw_a"], "Scenario A, raw", ha="right", va="center")
    ax.text(x_max - 0.03, s["r_raw_b"] + 0.42, "Scenario B, raw", ha="right", va="center")
    ax.annotate("A and B, aligned", xy=(0.03, 0.09), xytext=(0.10, 1.32), ha="left", va="center",
                arrowprops=dict(arrowstyle="-|>", color=BLACK, linewidth=0.7, mutation_scale=7, shrinkA=1, shrinkB=2,
                                relpos=(0.05, 0.0)), zorder=4)
    handles = [
        Patch(facecolor=TINTS[0], edgecolor=BLACK, linewidth=0.4, label=r"$B < \tau/2$: two-way rule exists"),
        Patch(facecolor=TINTS[1], edgecolor=BLACK, linewidth=0.4, label=r"$\tau/2 \leq B < \tau$: abstention needed"),
        Patch(facecolor=TINTS[2], edgecolor=BLACK, linewidth=0.4, label=r"$B \geq \tau$: no stable call"),
        Line2D([], [], linestyle="none", marker="o", markersize=5, color=BLUE, label="Convention bias alone", **MARK),
    ]
    ax.legend(handles=handles, loc="center", bbox_to_anchor=(0.54, 0.595), **LEGEND)
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, y_max)
    ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_xlabel(r"Convention bias $b_\mathrm{conv}$ (D)")
    ax.set_ylabel(r"Alignment term $r_\mathrm{align}$ (D)")
    ax.set_title(r"(a) Error budget $B = r_\mathrm{align} + b_\mathrm{conv}$")

    # (b) Observations that two true changes can produce
    ax = add_axes_inches(fig, 4.28, 0.48, 2.42, 2.15)
    radius = (N_K - 1.0) * 1e3 / cone["principal"]
    rows = [(cone_bias - 0.20, cone_bias + 0.20), offset_interval(7.75), offset_interval(radius)]
    for y, (low, high) in zip((2, 1, 0), rows):
        for true, offset, color in ((0.0, 0.15, BLUE), (TAU, -0.15, VERMILLION)):
            ax.add_patch(Rectangle((low + true, y + offset - 0.11), high - low, 0.22, facecolor=color, edgecolor=BLACK,
                                   linewidth=0.4, zorder=3))
        if high > low + TAU:
            ax.add_patch(Rectangle((low + TAU, y - 0.32), high - low - TAU, 0.64, facecolor="#d9d9d9",
                                   edgecolor="none", zorder=2))
            note = "overlap"
        else:
            note = "separable"
        ax.text(0.5 * (low + TAU + high), y - 0.44, note, ha="center", va="center", zorder=4)
    handles = [Patch(facecolor=BLUE, edgecolor=BLACK, linewidth=0.4, label=r"$\Delta_\mathrm{true} = 0$"),
               Patch(facecolor=VERMILLION, edgecolor=BLACK, linewidth=0.4, label=r"$\Delta_\mathrm{true} = \tau$")]
    ax.legend(handles=handles, loc="upper center", ncol=2, **LEGEND)
    ax.set_xlim(0, 4.3)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_ylim(-0.62, 2.95)
    ax.set_yticks([2, 1, 0], ["Known offset,\n±0.20 D error", f"{7.75:.2f} mm radius,\nposterior unseen",
                              f"{radius:.2f} mm radius,\nposterior unseen"])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(r"Observed change $\Delta_\mathrm{obs}$ (D)")
    ax.set_title("(b) Possible observations")
    add_grid(ax, axis="x")
    save(fig, "fig1_comparability_map", write_png)


def fig2_tilt_decentration(write_png):
    fig = plt.figure(figsize=(WIDTH, 2.75))
    rows = tilt_sweep()

    # (a) Spurious change under tilt
    ax = add_axes_inches(fig, 0.52, 0.48, 2.72, 1.95)
    for name, label, color, marker, style in (
        ("kc_axial", "Keratoconus, axial", VERMILLION, "o", "-"),
        ("normal_axial", "Normal, axial", BLUE, "s", "-"),
        ("kc_principal", "Keratoconus, principal", GREEN, "^", "--"),
    ):
        ax.plot(TILTS, rows[name], linewidth=1.5, linestyle=style, color=color, marker=marker, markersize=4.5, zorder=4,
                label=label, **MARK)
    ax.axhline(TAU, linestyle="--", linewidth=0.9, color=BLACK, zorder=2)
    ax.text(5.1, TAU - 0.13, r"$\tau$ = 1.00 D", ha="right", va="center", bbox=MASK, zorder=3)
    ax.set_xlim(-0.15, 5.15)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_ylim(-0.12, 2.45)
    ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.set_xlabel("Tilt about the x axis (degrees)")
    ax.set_ylabel(r"Spurious change in $K_\mathrm{max}$ (D)")
    ax.set_title("(a) Tilt without disease change")
    add_grid(ax)
    ax.legend(loc="upper left", **LEGEND)

    # (b) Elevation bias under lateral decentration
    ax = add_axes_inches(fig, 3.95, 0.48, 2.72, 1.95)
    for pair, radius, color, marker in ((KC, 7.45, VERMILLION, "o"), (NORMAL, 7.75, BLUE, "s")):
        ax.plot(SHIFTS, [decentration_bias(pair[0], shift) for shift in SHIFTS], linewidth=1.5, color=color,
                marker=marker, markersize=4.5, zorder=4, **MARK)
        ax.plot([0, SHIFTS[-1]], [0, 1e3 * ZONE * SHIFTS[-1] / radius], linewidth=1.2, linestyle="--", color=color,
                zorder=3)
    threshold = expected["posterior_bfs_threshold_um"]
    ax.axhline(threshold, linestyle=":", linewidth=1.2, color=BLACK, zorder=2)
    ax.text(0.61, threshold + 21, f"{threshold:.0f} µm comparison value", ha="right", va="center", bbox=MASK, zorder=2.5)
    handles = [
        Line2D([], [], linewidth=1.5, color=VERMILLION, marker="o", markersize=4.5, label="Keratoconus", **MARK),
        Line2D([], [], linewidth=1.5, color=BLUE, marker="s", markersize=4.5, label="Normal", **MARK),
        Line2D([], [], linewidth=1.5, color=BLACK, label="3D surface"),
        Line2D([], [], linewidth=1.2, linestyle="--", color=BLACK, label=r"Paraboloid $a\delta/R$"),
    ]
    ax.set_xlim(-0.02, 0.62)
    ax.set_xticks([0, 0.2, 0.4, 0.6])
    ax.set_ylim(0, 430)
    ax.set_yticks([0, 100, 200, 300, 400])
    ax.set_xlabel(r"Lateral decentration $\delta$ (mm)")
    ax.set_ylabel("Elevation bias at 4.0 mm (µm)")
    ax.set_title("(b) Decentration without disease change")
    add_grid(ax)
    ax.legend(handles=handles, loc="upper left", **LEGEND)
    save(fig, "fig2_tilt_decentration", write_png)


def fig3_scenarios_grid(write_png):
    fig = plt.figure(figsize=(WIDTH, 3.20))
    s = scenarios()
    posterior = at_cone(*KC_POSTERIOR)["principal_two"] - at_cone(*KC)["principal_two"]

    # (a) Observed change, estimated error, and imposed change
    ax = add_axes_inches(fig, 1.42, 0.48, 2.98, 2.42)
    rows = [
        ("A, raw", s["raw_a"], s["r_raw_a"] + s["bias_a"], 0.0, VERMILLION),
        ("A, aligned", s["aligned_a"], s["r_aligned_a"], 0.0, GREEN),
        ("B, raw", s["raw_b"], s["r_raw_b"] + s["bias_b"], s["true_b"], VERMILLION),
        ("B, aligned, principal", s["aligned_b"], s["r_aligned_b"], s["true_b"], GREEN),
        ("B, aligned, axial", s["aligned_b_axial"], s["r_aligned_b_axial"], s["true_b_axial"], ORANGE),
        ("C, SimK", 0.0, None, None, BLUE),
        ("C, two-surface", posterior, None, None, BLUE),
    ]
    x_limit = 3.5
    ax.axvline(0.0, linewidth=0.6, color=GRID, zorder=1)
    ax.axvline(TAU, linestyle="--", linewidth=0.9, color=BLACK, zorder=1.5)
    for k, (_, observed, estimate, true, color) in enumerate(rows):
        y = len(rows) - 1 - k
        if estimate is not None:
            low, high = observed - estimate, observed + estimate
            ax.plot([max(low, -x_limit), min(high, x_limit)], [y, y], linewidth=2.4, color=color, solid_capstyle="butt",
                    zorder=3)
            if high > x_limit:
                ax.plot([x_limit - 0.05], [y], marker=">", markersize=6, color=color, linestyle="none", zorder=3)
                ax.text(x_limit, y + 0.37, f"to +{high:.2f}", ha="right", va="center", zorder=4)
        if true is not None:
            ax.plot([true], [y], marker="D", markersize=8.5, markerfacecolor="none", markeredgecolor=BLACK,
                    markeredgewidth=0.9, linestyle="none", zorder=5)
        ax.plot([observed], [y], marker="o", markersize=4.5, color=color, linestyle="none", zorder=6, **MARK)
        value = 0.0 if abs(observed) < 5e-3 else observed
        label = "0.00" if value == 0.0 else f"{value:+.2f}".replace("-", "−")
        ax.text(observed, y + 0.43, label, ha="center", va="center", bbox=dict(MASK, pad=0.4), zorder=2)
    handles = [
        Line2D([], [], linestyle="none", marker="o", markersize=4.5, color="white", label="Observed", **MARK),
        Line2D([], [], linewidth=2.4, color=GRID, label="Estimated error"),
        Line2D([], [], linestyle="none", marker="D", markersize=7, markerfacecolor="none", markeredgecolor=BLACK,
               markeredgewidth=0.9, label="Imposed"),
    ]
    ax.legend(handles=handles, loc="lower right", **LEGEND)
    ax.set_xlim(-x_limit, x_limit)
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3], ["−3", "−2", "−1", "0", "1", "2", "3"])
    ax.set_ylim(-0.55, 6.75)
    ax.set_yticks(range(len(rows) - 1, -1, -1), [row[0] for row in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Change in corneal power (D)")
    ax.set_title(r"(a) Scenarios with $\tau$ = 1.00 D (dashed)")

    # (b) Discretization errors at full precision
    ax = add_axes_inches(fig, 5.02, 0.48, 1.68, 2.42)
    raster_h = [2.0 * RASTER_HALF_SPAN / (size - 1) for size in RASTERS]
    polar_h = [ZONE / rings for rings, _ in POLAR_GRIDS]
    elevation = sphere_study()["base"]
    extrapolate = convergence(*elevation)[1]
    ax.loglog(raster_h, [row[0] for row in raster_study()], linewidth=1.5, color=VERMILLION, marker="s", markersize=4.5,
              zorder=4, label="Raster fit RMSE", **MARK)
    ax.loglog(polar_h, [abs(value - extrapolate) for value in elevation], linewidth=1.5, color=BLUE, marker="o",
              markersize=4.5, zorder=4, label="BFS elevation", **MARK)
    guide = np.array([0.06, 0.36])
    ax.loglog(guide, 20.0 * guide**2, linewidth=1.0, linestyle="--", color=BLACK, zorder=3, label="Slope 2")
    ax.set_xlim(0.05, 0.45)
    ax.set_ylim(0.01, 12)
    ax.set_xticks([0.05, 0.1, 0.2, 0.4], ["0.05", "0.1", "0.2", "0.4"])
    ax.set_yticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Grid spacing (mm)")
    ax.set_ylabel("Error (µm)", labelpad=1)
    ax.set_title("(b) Grid refinement")
    add_grid(ax)
    ax.legend(loc="upper left", **LEGEND)
    save(fig, "fig3_scenarios_grid", write_png)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check the receipts and draw the paper figures.")
    parser.add_argument("--png", action="store_true", help="also write 300-DPI PNG copies")
    png = parser.parse_args().png
    check_receipts()
    fig1_comparability_map(png)
    fig2_tilt_decentration(png)
    fig3_scenarios_grid(png)
