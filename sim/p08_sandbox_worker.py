"""Project P08 independent sandboxed float64 JAX 3D corneal surface & 6-DOF SE(3)
rigid registration solver (runs inside bwrap --unshare-net via sandbox-sim.sh).

Implements:
1. Exact 3D conicoid + localized asymmetric keratoconic cone anterior & posterior surfaces
   across 3 phenotypes: Normal prolate, Asymmetric Keratoconus (baseline, progressing,
   posterior-only ectasia), and Post-Myopic-LASIK oblate.
2. Exact nonlinear 3D rigid pose rendering (6-DOF SE(3) Rodrigues rotation + translation)
   via float64 Newton implicit ray-surface intersection.
3. Exact co-meridional 2x2 Weingarten thick-cornea Gaussian power matrix along the
   anterior surface normal ray (normal stromal thickness t_normal, shared principal
   meridian projection — zero unmatched principal-curvature pairing).
4. Exact coaxial specular-normal (Purkinje proxy: grad z = 0) axial curvature matching
   the full-gradient normalization identically between continuous autodiff and discrete
   2nd-order polar finite differences (both radial and azimuthal derivatives).
5. Independent 6-DOF SE(3) Levenberg-Marquardt point-to-surface registration on smooth
   surfaces and 3 discrete Cartesian raster densities (25x25 -> 49x49 -> 97x97, r = 2.0).
6. Uniform r = 2.0 3-grid polar Celik GCI verification (16x32 -> 32x64 -> 64x128) with
   strict monotonicity/positivity guards on baseline posterior BFS elevation, longitudinal
   cone-apex posterior BFS jump, and discrete FD axial Kmax.
7. Zero-oracle, strictly observable-only 3-zone Abstention Gate demonstrations on three
   physical witnesses (False Progression, Masked Progression, Posterior-Only Ectasia) plus
   the unobservable Placido posterior-ratio convention-width calculation (B1 dichotomy).
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

# Canonical Gullstrand corneal refractive indices (exact rationals matching Lean)
N_C = 1.376
N_A = 1.336
N_K = 1.3375
ZONE_R_MM = 4.0       # 8.0 mm diameter BFS clinical optical zone
ANNULUS_R_MIN = 0.5   # Inner radius outside central mire aperture
ANNULUS_R_MAX = 3.5   # Outer radius of clinical Kmax zone (7.0 mm diameter)
DISC_FLOOR_D = 0.01   # Conservative observable numerical discretization floor (>5x GCI)


@dataclass(frozen=True)
class CorneaParams:
    name: str
    Ra: float
    Qa: float
    Rp: float
    Qp: float
    t0: float
    Aa: float = 0.0
    Ap: float = 0.0
    xc: float = 0.85
    yc: float = -1.15
    sc: float = 1.45


def corneal_true_power_D(Ra_mm: float, Rp_mm: float, t_mm: float) -> float:
    Ra, Rp, tc = Ra_mm * 1e-3, Rp_mm * 1e-3, t_mm * 1e-3
    pa = (N_C - 1.0) / Ra
    pp = (N_A - N_C) / Rp
    return float(pa + pp - (tc / N_C) * pa * pp)


def corneal_simk_D(Ra_mm: float) -> float:
    return float((N_K - 1.0) / (Ra_mm * 1e-3))


def conic_sag(x, y, R, Q):
    r2 = x * x + y * y
    rad = jnp.sqrt(jnp.maximum(R * R - (1.0 + Q) * r2, 1e-12))
    return r2 / (R + rad)


def anterior_sag_fn(p: CorneaParams):
    c0 = -p.Aa * math.exp(-(p.xc * p.xc + p.yc * p.yc) / (2.0 * p.sc * p.sc)) if p.Aa != 0.0 else 0.0

    def z_fn(x, y):
        base = conic_sag(x, y, p.Ra, p.Qa)
        if p.Aa == 0.0:
            return base
        u2 = (x - p.xc) ** 2 + (y - p.yc) ** 2
        cone = -p.Aa * jnp.exp(-u2 / (2.0 * p.sc * p.sc)) - c0
        return base + cone

    return z_fn


def posterior_sag_fn(p: CorneaParams):
    c0 = -p.Ap * math.exp(-(p.xc * p.xc + p.yc * p.yc) / (2.0 * p.sc * p.sc)) if p.Ap != 0.0 else 0.0

    def z_fn(x, y):
        base = conic_sag(x, y, p.Rp, p.Qp)
        if p.Ap == 0.0:
            return p.t0 + base
        u2 = (x - p.xc) ** 2 + (y - p.yc) ** 2
        cone = -p.Ap * jnp.exp(-u2 / (2.0 * p.sc * p.sc)) - c0
        return p.t0 + base + cone

    return z_fn


def rodrigues_rot(omega):
    theta2 = jnp.dot(omega, omega)
    theta = jnp.sqrt(theta2 + 1e-30)
    wx, wy, wz = omega[0], omega[1], omega[2]
    K = jnp.array([[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]], dtype=jnp.float64)
    A = jnp.where(theta2 < 1e-12, 1.0 - theta2 / 6.0 + theta2 * theta2 / 120.0, jnp.sin(theta) / theta)
    B = jnp.where(theta2 < 1e-12, 0.5 - theta2 / 24.0 + theta2 * theta2 / 720.0, (1.0 - jnp.cos(theta)) / theta2)
    return jnp.eye(3, dtype=jnp.float64) + A * K + B * (K @ K)


def rot_to_axis_angle_deg(R_mat) -> float:
    tr = float(np.clip((np.trace(np.asarray(R_mat)) - 1.0) * 0.5, -1.0, 1.0))
    return float(math.degrees(math.acos(tr)))


def transformed_surface_z(z_base_fn, xi):
    """Exact implicit heightmap z_2(x_m, y_m) of rigid-transformed surface q = R(w)*p + t."""
    R = rodrigues_rot(xi[:3])
    t = xi[3:]
    Rt = R.T

    def z_eval(xm, ym):
        z = z_base_fn(xm - t[0], ym - t[1]) + t[2]

        def body(_, z_cur):
            dq = jnp.stack([xm - t[0], ym - t[1], z_cur - t[2]], axis=0)
            p_vec = Rt @ dq
            px, py, pz = p_vec[0], p_vec[1], p_vec[2]
            zb = z_base_fn(px, py)
            gx, gy = jax.grad(z_base_fn, argnums=(0, 1))(px, py)
            f = pz - zb
            df = Rt[2, 2] - gx * Rt[0, 2] - gy * Rt[1, 2]
            return z_cur - f / df

        return jax.lax.fori_loop(0, 8, body, z)

    return z_eval


def find_specular_vertex(z_fn) -> tuple[float, float]:
    """Find coaxial specular-normal vertex proxy (x_v, y_v) where grad z = (0, 0)."""
    g_fn = jax.jit(jax.grad(z_fn, argnums=(0, 1)))
    h_fn = jax.jit(jax.hessian(z_fn, argnums=(0, 1)))
    xy = np.array([0.0, 0.0], dtype=np.float64)
    for _ in range(12):
        gx, gy = g_fn(jnp.float64(xy[0]), jnp.float64(xy[1]))
        (hxx, hxy), (hyx, hyy) = h_fn(jnp.float64(xy[0]), jnp.float64(xy[1]))
        g = np.array([float(gx), float(gy)], dtype=np.float64)
        H = np.array([[float(hxx), float(hxy)], [float(hyx), float(hyy)]], dtype=np.float64)
        if np.linalg.norm(g) < 1e-13:
            break
        xy = xy + np.linalg.solve(H + 1e-12 * np.eye(2), -g)
    return float(xy[0]), float(xy[1])


def _weingarten_point(z_fn, x, y):
    """Exact 3D tangent frame, inward unit normal, and 2x2 symmetric Weingarten
    curvature operator S at point (x, y) on graph (x, y, z_fn(x, y))."""
    z = z_fn(x, y)
    p, q = jax.grad(z_fn, argnums=(0, 1))(x, y)
    (zxx, zxy), (_, zyy) = jax.hessian(z_fn, argnums=(0, 1))(x, y)

    W = jnp.sqrt(1.0 + p * p + q * q)
    n_vec = jnp.array([-p, -q, 1.0], dtype=jnp.float64) / W
    # Orthonormal basis in tangent plane via Gram-Schmidt on r_x = (1, 0, p), r_y = (0, 1, q)
    rx = jnp.array([1.0, 0.0, p], dtype=jnp.float64)
    ry = jnp.array([0.0, 1.0, q], dtype=jnp.float64)
    e1 = rx / jnp.linalg.norm(rx)
    ry_orth = ry - jnp.dot(ry, e1) * e1
    e2 = ry_orth / jnp.linalg.norm(ry_orth)

    # Second fundamental form in coordinate basis: II_ij = n . r_ij = z_ij / W
    II_coord = jnp.array([[zxx / W, zxy / W], [zxy / W, zyy / W]], dtype=jnp.float64)
    # Transformation matrix T mapping orthonormal coords (c1, c2) -> (du, dv) in xy-plane
    # Since c1*e1 + c2*e2 = du*rx + dv*ry, look at x,y components:
    # du = c1*e1[0] + c2*e2[0], dv = c1*e1[1] + c2*e2[1]
    T = jnp.array([[e1[0], e2[0]], [e1[1], e2[1]]], dtype=jnp.float64)
    S_orth = T.T @ II_coord @ T  # symmetric 2x2 Weingarten operator in (e1, e2)
    return z, p, q, W, n_vec, e1, e2, S_orth


def exact_comeri_two_surface_point(z_ant_fn, z_post_fn, x, y, x_origin, y_origin):
    """Exact co-meridional 2x2 Gaussian thick-cornea power along the anterior normal ray.
    Returns:
      - k_simk_ax_D: anterior axial SimK power (full-gradient normalized)
      - p_true_ax_D: co-radial axial two-surface thick-cornea power using normal ray thickness
      - k_simk_pr_max_D: anterior maximum principal SimK power
      - p_true_pr_steep_D: exact co-meridional two-surface power along anterior steepest meridian
      - p_true_mat_max_D: maximum eigenvalue of 2x2 Keating thick-cornea matrix P = Fa + Fp - (t/nc)Fa Fp
      - p_true_se_D: spherical equivalent 0.5 * tr(P)
      - t_normal_mm: exact normal-ray stromal thickness (mm)
    """
    za, pa, qa, Wa, na_vec, e1a, e2a, Sa = _weingarten_point(z_ant_fn, x, y)
    # Eigen-decomposition of anterior Weingarten operator Sa (symmetric 2x2)
    evals_a, evecs_a = jnp.linalg.eigh(Sa)  # ascending: index 1 is steepest principal meridian
    ka_min, ka_max = evals_a[0], evals_a[1]
    # 3D unit tangent vectors along anterior steepest (v1) and flattest (v2) principal meridians
    v1_3d = evecs_a[0, 1] * e1a + evecs_a[1, 1] * e2a
    v2_3d = evecs_a[0, 0] * e1a + evecs_a[1, 0] * e2a

    # Intersect anterior normal ray q(s) = (x, y, za) + s * na_vec with posterior surface z_post
    s0 = jnp.maximum(z_post_fn(x, y) - za, 0.1)

    def newton_body(_, s_cur):
        qx = x + s_cur * na_vec[0]
        qy = y + s_cur * na_vec[1]
        qz = za + s_cur * na_vec[2]
        zp_v = z_post_fn(qx, qy)
        gpx, gpy = jax.grad(z_post_fn, argnums=(0, 1))(qx, qy)
        f = qz - zp_v
        df = na_vec[2] - gpx * na_vec[0] - gpy * na_vec[1]
        return s_cur - f / df

    t_norm = jax.lax.fori_loop(0, 6, newton_body, s0)
    xp = x + t_norm * na_vec[0]
    yp = y + t_norm * na_vec[1]

    _, pp_x, pp_y, Wp, np_vec, e1p, e2p, Sp = _weingarten_point(z_post_fn, xp, yp)

    # Project anterior principal meridian directions (v1_3d, v2_3d) onto posterior tangent plane
    # so posterior curvature tensor is expressed in the EXACT SAME meridians!
    u1 = v1_3d - jnp.dot(v1_3d, np_vec) * np_vec
    u1 = u1 / jnp.linalg.norm(u1)
    u2 = v2_3d - jnp.dot(v2_3d, np_vec) * np_vec
    u2 = u2 - jnp.dot(u2, u1) * u1
    u2 = u2 / jnp.linalg.norm(u2)
    # Rotation matrix Q mapping (u1, u2) coords into posterior basis (e1p, e2p)
    Q = jnp.array(
        [[jnp.dot(e1p, u1), jnp.dot(e1p, u2)], [jnp.dot(e2p, u1), jnp.dot(e2p, u2)]],
        dtype=jnp.float64,
    )
    Sp_aligned = Q.T @ Sp @ Q  # posterior curvature tensor in anterior principal meridian basis!

    # 2x2 thick-cornea Gaussian dioptric power matrix (1/m = D)
    Fa_mat = jnp.diag(jnp.array([ka_max, ka_min], dtype=jnp.float64)) * ((N_C - 1.0) * 1000.0)
    Fp_mat = Sp_aligned * ((N_A - N_C) * 1000.0)
    P_mat = Fa_mat + Fp_mat - (t_norm * 1e-3 / N_C) * (Fa_mat @ Fp_mat)
    P_sym = 0.5 * (P_mat + P_mat.T)
    p_eigs = jnp.linalg.eigvalsh(P_sym)

    # Exact co-meridional steepest-meridian scalar Gaussian power along v1_3d:
    kp_along_v1 = Sp_aligned[0, 0]
    Fa_steep = (N_C - 1.0) * 1000.0 * ka_max
    Fp_steep = (N_A - N_C) * 1000.0 * kp_along_v1
    p_true_steep_D = Fa_steep + Fp_steep - (t_norm * 1e-3 / N_C) * Fa_steep * Fp_steep
    k_simk_pr_max_D = (N_K - 1.0) * 1000.0 * ka_max

    # Co-radial axial (sagittal) curvature around specular vertex (x_origin, y_origin)
    dx, dy = x - x_origin, y - y_origin
    r2 = dx * dx + dy * dy
    ka_ax = jnp.where(r2 > 1e-10, (dx * pa + dy * qa) / (jnp.where(r2 > 1e-10, r2, 1.0) * Wa), ka_max)
    dxp, dyp = xp - x_origin, yp - y_origin
    r2p = dxp * dxp + dyp * dyp
    kp_ax = jnp.where(r2p > 1e-10, (dxp * pp_x + dyp * pp_y) / (jnp.where(r2p > 1e-10, r2p, 1.0) * Wp), kp_along_v1)

    k_simk_ax_D = (N_K - 1.0) * 1000.0 * ka_ax
    Fa_ax = (N_C - 1.0) * 1000.0 * ka_ax
    Fp_ax = (N_A - N_C) * 1000.0 * kp_ax
    p_true_ax_D = Fa_ax + Fp_ax - (t_norm * 1e-3 / N_C) * Fa_ax * Fp_ax

    return (
        k_simk_ax_D,
        p_true_ax_D,
        k_simk_pr_max_D,
        p_true_steep_D,
        p_eigs[1],
        0.5 * jnp.trace(P_mat),
        t_norm,
    )


def make_polar_grid(nr: int, ntheta: int, r_max: float = ZONE_R_MM, r_min: float = 0.0,
                    x0: float = 0.0, y0: float = 0.0):
    dr = (r_max - r_min) / nr
    dtheta = 2.0 * math.pi / ntheta
    r_1d = np.linspace(r_min, r_max, nr + 1, dtype=np.float64)
    w_r = np.ones(nr + 1, dtype=np.float64) * dr
    w_r[0] = 0.5 * dr
    w_r[-1] = 0.5 * dr
    th_1d = np.linspace(0.0, 2.0 * math.pi, ntheta, endpoint=False, dtype=np.float64)

    if r_min == 0.0:
        RR, TT = np.meshgrid(r_1d[1:], th_1d, indexing="ij")
        WR = np.broadcast_to((w_r[1:] * r_1d[1:])[:, None] * dtheta, RR.shape)
        xs = np.concatenate([[x0], x0 + (RR * np.cos(TT)).ravel()])
        ys = np.concatenate([[y0], y0 + (RR * np.sin(TT)).ravel()])
        ws = np.concatenate([[0.0], WR.ravel()])
    else:
        RR, TT = np.meshgrid(r_1d, th_1d, indexing="ij")
        WR = np.broadcast_to((w_r * r_1d)[:, None] * dtheta, RR.shape)
        xs = x0 + (RR * np.cos(TT)).ravel()
        ys = y0 + (RR * np.sin(TT)).ravel()
        ws = WR.ravel()
    ws = ws / np.sum(ws)
    return r_1d, th_1d, jnp.asarray(xs), jnp.asarray(ys), jnp.asarray(ws)


def fit_bfs_elevation(z_fn, nr: int, ntheta: int, r_max: float = ZONE_R_MM,
                      cone_xy: tuple[float, float] = (0.85, -1.15)):
    """Area-weighted nonlinear least-squares Best-Fit Sphere (BFS) over r <= r_max.
    Reports BOTH matched cone-apex elevation and full-disk floating-BFS peak residual."""
    _, _, xs, ys, ws = make_polar_grid(nr, ntheta, r_max, 0.0)
    zs = jax.vmap(z_fn)(xs, ys)
    sw = jnp.sqrt(ws)

    z_apex = float(zs[0])
    params = jnp.array([0.0, 0.0, z_apex + 7.0, 7.0], dtype=jnp.float64)

    def residuals(par):
        x0, y0, z0, R = par[0], par[1], par[2], par[3]
        dist = jnp.sqrt((xs - x0) ** 2 + (ys - y0) ** 2 + (zs - z0) ** 2)
        return sw * (dist - R)

    jac_fn = jax.jit(jax.jacfwd(residuals))
    res_fn = jax.jit(residuals)

    for _ in range(20):
        r_vec = res_fn(params)
        J = jac_fn(params)
        H = J.T @ J + 1e-12 * jnp.eye(4, dtype=jnp.float64)
        step = jnp.linalg.solve(H, -J.T @ r_vec)
        params = params + step
        if float(jnp.linalg.norm(step)) < 1e-13:
            break

    x0, y0, z0, R = [float(v) for v in params]
    z_bfs = z0 - jnp.sqrt(jnp.maximum(R * R - (xs - x0) ** 2 - (ys - y0) ** 2, 1e-12))
    elev_um = (z_bfs - zs) * 1000.0
    idx_max = int(jnp.argmax(elev_um))

    xc, yc = cone_xy
    z_bfs_c = z0 - math.sqrt(max(R * R - (xc - x0) ** 2 - (yc - y0) ** 2, 1e-12))
    z_surf_c = float(z_fn(jnp.float64(xc), jnp.float64(yc)))
    cone_elev_um = (z_bfs_c - z_surf_c) * 1000.0

    # Central cone-zone peak (r <= 2.5 mm, excluding 4 mm outer rim sphere-refit artifacts)
    r_pts = np.sqrt(np.asarray(xs) ** 2 + np.asarray(ys) ** 2)
    central_peak_um = float(np.max(np.asarray(elev_um)[r_pts <= 2.5]))

    return {
        "x0": x0,
        "y0": y0,
        "z0": z0,
        "R_bfs": R,
        "cone_bfs_elev_um": float(cone_elev_um),
        "central_2p5mm_peak_um": central_peak_um,
        "full_disk_peak_um": float(elev_um[idx_max]),
        "full_disk_peak_r_mm": float(r_pts[idx_max]),
        "rms_elev_um": float(jnp.sqrt(jnp.sum(ws * elev_um * elev_um))),
    }


def eval_elevation_against_fixed_bfs(z_fn, bfs_ref: dict, xy: tuple[float, float]) -> float:
    """Matched-location elevation above a FIXED baseline BFS (anterior protrusion > 0)."""
    x, y = xy
    z_bfs = bfs_ref["z0"] - math.sqrt(
        max(bfs_ref["R_bfs"] ** 2 - (x - bfs_ref["x0"]) ** 2 - (y - bfs_ref["y0"]) ** 2, 1e-12)
    )
    z_surf = float(z_fn(jnp.float64(x), jnp.float64(y)))
    return float((z_bfs - z_surf) * 1000.0)


def discrete_polar_axial_kmax(z_fn, nr: int, ntheta: int, r_max: float = ZONE_R_MM) -> dict:
    """Discrete 2nd-order finite-difference axial curvature matching the exact full-gradient
    normalization W = sqrt(1 + (dz/dr)^2 + ((1/r) dz/dtheta)^2) (fixes B3)."""
    xv, yv = find_specular_vertex(z_fn)
    r_1d, th_1d, _, _, _ = make_polar_grid(nr, ntheta, r_max, 0.0, xv, yv)
    dr = r_max / nr
    dth = 2.0 * math.pi / ntheta
    RR, TT = np.meshgrid(r_1d, th_1d, indexing="ij")
    X = xv + RR * np.cos(TT)
    Y = yv + RR * np.sin(TT)
    Z = np.asarray(jax.vmap(z_fn)(jnp.asarray(X.ravel()), jnp.asarray(Y.ravel()))).reshape(nr + 1, ntheta)

    dz_dr = (Z[2:, :] - Z[:-2, :]) / (2.0 * dr)
    # Periodic 2nd-order centered azimuthal derivative on interior rings i = 1..nr-1
    Z_int = Z[1:-1, :]
    dz_dth = (np.roll(Z_int, -1, axis=1) - np.roll(Z_int, 1, axis=1)) / (2.0 * dth)
    r_int = r_1d[1:-1, None]
    W_fd = np.sqrt(1.0 + dz_dr * dz_dr + (dz_dth / r_int) ** 2)
    k_ax = dz_dr / (r_int * W_fd)
    K_ax_D = (N_K - 1.0) * 1000.0 * k_ax

    mask = (r_1d[1:-1] >= ANNULUS_R_MIN) & (r_1d[1:-1] <= ANNULUS_R_MAX)
    r_sub = r_1d[1:-1][mask]
    K_sub = K_ax_D[mask, :]
    w_r = np.ones(len(r_sub), dtype=np.float64) * dr
    w_r[0] = 0.5 * dr
    w_r[-1] = 0.5 * dr
    W = (w_r * r_sub)[:, None]
    W = W / np.sum(W)
    return {
        "mean_axial_K_D": float(np.sum(W * np.mean(K_sub, axis=1, keepdims=True))),
        "max_axial_K_D": float(np.max(K_sub)),
    }


def make_bilinear_grid_interpolator(z_fn, n_grid: int, half_span: float = 4.2):
    axis = np.linspace(-half_span, half_span, n_grid, dtype=np.float64)
    h = float(axis[1] - axis[0])
    XX, YY = np.meshgrid(axis, axis, indexing="ij")
    Z_grid = jnp.asarray(
        np.asarray(jax.vmap(z_fn)(jnp.asarray(XX.ravel()), jnp.asarray(YY.ravel()))).reshape(n_grid, n_grid)
    )

    def interp(x, y):
        u = jnp.clip((x + half_span) / h, 0.0, n_grid - 1.000001)
        v = jnp.clip((y + half_span) / h, 0.0, n_grid - 1.000001)
        i = jnp.floor(u).astype(jnp.int32)
        j = jnp.floor(v).astype(jnp.int32)
        fx = u - i
        fy = v - j
        return (
            (1.0 - fx) * (1.0 - fy) * Z_grid[i, j]
            + fx * (1.0 - fy) * Z_grid[i + 1, j]
            + (1.0 - fx) * fy * Z_grid[i, j + 1]
            + fx * fy * Z_grid[i + 1, j + 1]
        )

    return interp


def register_6dof_se3(z_ref_fn, z_mov_fn, nr: int = 24, ntheta: int = 48, r_reg: float = 3.2):
    _, _, xs, ys, _ = make_polar_grid(nr, ntheta, r_reg, 0.0)
    zs = jax.vmap(z_ref_fn)(xs, ys)
    pts = jnp.stack([xs, ys, zs], axis=1)
    z_mov_vmap = jax.vmap(z_mov_fn)

    def raw_residuals(xi):
        R = rodrigues_rot(xi[:3])
        t = xi[3:]
        q = pts @ R.T + t[None, :]
        zm = z_mov_vmap(q[:, 0], q[:, 1])
        return q[:, 2] - zm

    res_jit = jax.jit(raw_residuals)
    jac_jit = jax.jit(jax.jacfwd(raw_residuals))

    xi = jnp.zeros(6, dtype=jnp.float64)
    lam = 1e-4
    prev_cost = float(0.5 * jnp.sum(res_jit(xi) ** 2))

    for _ in range(40):
        r_vec = res_jit(xi)
        J = jac_jit(xi)
        H = J.T @ J + lam * jnp.eye(6, dtype=jnp.float64)
        g = J.T @ r_vec
        step = jnp.linalg.solve(H, -g)
        xi_cand = xi + step
        cost_cand = float(0.5 * jnp.sum(res_jit(xi_cand) ** 2))
        if cost_cand < prev_cost:
            xi = xi_cand
            prev_cost = cost_cand
            lam = max(lam * 0.25, 1e-12)
            if float(jnp.linalg.norm(step)) < 1e-12:
                break
        else:
            lam = min(lam * 5.0, 1e6)

    r_final = np.asarray(res_jit(xi))
    rmse_um = float(np.sqrt(np.mean(r_final ** 2)) * 1000.0)
    return xi, rmse_um


def celik_gci(f3: float, f2: float, f1: float, r: float = 2.0) -> dict:
    """Celik et al. (2008) 3-grid convergence indices with strict monotonicity & positivity
    guards (divergence / oscillatory triplets return valid=False and infinite GCI)."""
    e32 = f3 - f2
    e21 = f2 - f1
    if abs(e21) < 1e-15 or abs(e32) < 1e-15:
        return {
            "f3": float(f3), "f2": float(f2), "f1": float(f1),
            "e32": float(e32), "e21": float(e21), "p_obs": 0.0,
            "f_ext": float(f1), "gci_fine_pct": 0.0, "monotone": True, "valid": True,
        }
    ratio = e32 / e21
    monotone = bool(ratio > 1.0)
    p_obs = float(math.log(abs(ratio)) / math.log(r))
    if not monotone or p_obs <= 0.0:
        return {
            "f3": float(f3), "f2": float(f2), "f1": float(f1),
            "e32": float(e32), "e21": float(e21), "p_obs": p_obs,
            "f_ext": float("nan"), "gci_fine_pct": float("inf"),
            "monotone": False, "valid": False,
        }
    rp = r ** p_obs
    f_ext = float((rp * f1 - f2) / (rp - 1.0))
    ea21 = abs((f1 - f2) / f1) if abs(f1) > 1e-15 else 0.0
    gci_fine_pct = float(1.25 * ea21 / (rp - 1.0) * 100.0)
    return {
        "f3": float(f3),
        "f2": float(f2),
        "f1": float(f1),
        "e32": float(e32),
        "e21": float(e21),
        "p_obs": p_obs,
        "f_ext": f_ext,
        "gci_fine_pct": gci_fine_pct,
        "monotone": True,
        "valid": True,
    }


def three_zone_gate(delta_obs: float, r_align: float, b_conv: float, tau: float = 1.0) -> dict:
    from decimal import Decimal
    d_obs = Decimal.from_float(float(delta_obs))
    d_ral = Decimal.from_float(float(r_align))
    d_bcv = Decimal.from_float(float(b_conv))
    d_tau = Decimal.from_float(float(tau))
    B = d_ral + d_bcv
    margin = d_tau - B
    if B >= d_tau:
        decision = "CERTIFIED_PROGRESSION" if d_obs >= d_tau + B else "NOT_COMPARABLE"
    elif abs(d_obs) < d_tau - B:
        decision = "CERTIFIED_STABLE"
    elif d_obs >= d_tau + B:
        decision = "CERTIFIED_PROGRESSION"
    else:
        decision = "NOT_COMPARABLE"
    return {
        "delta_obs": float(delta_obs),
        "r_align": float(r_align),
        "b_conv": float(b_conv),
        "B_total": float(B),
        "tau": float(tau),
        "safe_margin": float(margin),
        "decision": decision,
    }


def eval_corneal_maps(z_ant_fn, z_post_fn, p: CorneaParams, nr: int = 32, ntheta: int = 96):
    """Evaluate exact coaxial specular-centered axial maps and exact co-meridional 2x2
    Weingarten thick-cornea Gaussian power maps (zero unmatched principal-curvature pairing)."""
    xv, yv = find_specular_vertex(z_ant_fn)
    _, _, xs, ys, _ = make_polar_grid(nr, ntheta, ANNULUS_R_MAX, ANNULUS_R_MIN, xv, yv)
    vmap_fn = jax.jit(jax.vmap(
        lambda x, y: exact_comeri_two_surface_point(z_ant_fn, z_post_fn, x, y, xv, yv)
    ))
    k_simk_ax, p_true_ax, k_simk_pr, p_true_steep, p_mat_max, p_se, t_norm = [
        np.asarray(arr) for arr in vmap_fn(xs, ys)
    ]

    # Evaluate exact co-meridional power at the anatomical cone apex (xc, yc) (or (0,0) if Aa=0)
    xc = p.xc if p.Aa > 0 else 0.0
    yc = p.yc if p.Aa > 0 else 0.0
    c_vals = exact_comeri_two_surface_point(
        anterior_sag_fn(p), posterior_sag_fn(p),
        jnp.float64(xc), jnp.float64(yc), jnp.float64(0.0), jnp.float64(0.0),
    )
    P_simk_cone = float(c_vals[2])
    P_true_cone_steep = float(c_vals[3])
    P_true_cone_mat_max = float(c_vals[4])
    P_true_cone_se = float(c_vals[5])
    t_norm_cone = float(c_vals[6])

    k_simk_ax_max = float(np.max(k_simk_ax))
    p_true_ax_max = float(np.max(p_true_ax))
    k_simk_pr_max = float(np.max(k_simk_pr))
    p_true_pr_max = float(np.max(p_true_steep))
    p_mat_max_peak = float(np.max(p_mat_max))

    return {
        "specular_vertex_mm": [xv, yv],
        "k_simk_axial_max_D": k_simk_ax_max,
        "p_true_axial_max_D": p_true_ax_max,
        "conv_bias_axial_max_D": float(k_simk_ax_max - p_true_ax_max),
        "k_simk_princ_max_D": k_simk_pr_max,
        "p_true_princ_steep_max_D": p_true_pr_max,
        "p_true_mat_max_D": p_mat_max_peak,
        "conv_bias_princ_max_D": float(k_simk_pr_max - p_true_pr_max),
        "P_simk_cone_D": P_simk_cone,
        "P_true_cone_steep_D": P_true_cone_steep,
        "P_true_cone_mat_max_D": P_true_cone_mat_max,
        "P_true_cone_se_D": P_true_cone_se,
        "t_normal_cone_mm": t_norm_cone,
        "conv_bias_cone_D": float(P_simk_cone - P_true_cone_steep),
    }


def calibrate_observable_alignment_lipschitz(z_ant_fn, z_post_fn, p: CorneaParams) -> dict:
    """Zero-oracle calibration of dioptric sensitivity per micron of surface elevation RMSE
    computed strictly from baseline scan S1 alone via canonical +/- 2.0 deg test tilts."""
    m0 = eval_corneal_maps(z_ant_fn, z_post_fn, p, nr=32, ntheta=96)
    _, _, xs_e, ys_e, _ = make_polar_grid(24, 48, 3.2, 0.0)
    z0 = np.asarray(jax.vmap(z_ant_fn)(xs_e, ys_e))
    L_ax_max = 0.0
    L_pr_max = 0.0
    for wx_deg, wy_deg in [(2.0, 0.0), (-2.0, 0.0), (0.0, 2.0), (0.0, -2.0)]:
        xi_t = jnp.array([math.radians(wx_deg), math.radians(wy_deg), 0.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
        za_t = transformed_surface_z(z_ant_fn, xi_t)
        zp_t = transformed_surface_z(z_post_fn, xi_t)
        zt = np.asarray(jax.vmap(za_t)(xs_e, ys_e))
        rmse_um = float(np.sqrt(np.mean((zt - z0) ** 2)) * 1000.0)
        mt = eval_corneal_maps(za_t, zp_t, p, nr=32, ntheta=96)
        d_ax = abs(mt["k_simk_axial_max_D"] - m0["k_simk_axial_max_D"])
        d_pr = abs(mt["k_simk_princ_max_D"] - m0["k_simk_princ_max_D"])
        L_ax_max = max(L_ax_max, d_ax / max(rmse_um, 1e-6))
        L_pr_max = max(L_pr_max, d_pr / max(rmse_um, 1e-6))
    # 1.5x conservative geometric safety margin (strictly observable from S1, zero oracle!)
    return {
        "L_axial_D_per_um": float(1.5 * L_ax_max),
        "L_princ_D_per_um": float(max(1.5 * L_pr_max, 0.002)),
    }


def run_all() -> dict:
    # Self-test B3 & B4 guards explicitly inside sandbox
    assert celik_gci(4.0, 3.0, 1.0)["valid"] is False and math.isinf(celik_gci(4.0, 3.0, 1.0)["gci_fine_pct"])

    normal = CorneaParams("normal_prolate", Ra=7.75, Qa=-0.26, Rp=6.50, Qp=-0.20, t0=0.540)
    post_lasik = CorneaParams("post_myopic_lasik", Ra=9.00, Qa=0.65, Rp=6.50, Qp=-0.20, t0=0.440)
    kc_base = CorneaParams(
        "kc_baseline", Ra=7.45, Qa=-0.35, Rp=6.10, Qp=-0.30, t0=0.470,
        Aa=0.080, Ap=0.105, xc=0.85, yc=-1.15, sc=1.45,
    )
    kc_prog = CorneaParams(
        "kc_progressing", Ra=7.45, Qa=-0.35, Rp=6.10, Qp=-0.30, t0=0.452,
        Aa=0.092, Ap=0.142, xc=0.85, yc=-1.15, sc=1.45,
    )
    kc_post_only = CorneaParams(
        "kc_posterior_only", Ra=7.45, Qa=-0.35, Rp=5.85, Qp=-0.30, t0=0.452,
        Aa=0.080, Ap=0.142, xc=0.85, yc=-1.15, sc=1.45,
    )

    # 1. Exact apical & co-meridional cone convention discrepancy across 3 phenotypes
    phenotypes_summary = {}
    for ph in [normal, post_lasik, kc_base]:
        p_true = corneal_true_power_D(ph.Ra, ph.Rp, ph.t0)
        p_simk = corneal_simk_D(ph.Ra)
        m_loc = eval_corneal_maps(anterior_sag_fn(ph), posterior_sag_fn(ph), ph)
        phenotypes_summary[ph.name] = {
            "Ra_mm": ph.Ra,
            "Rp_mm": ph.Rp,
            "rho": float(ph.Rp / ph.Ra),
            "t0_mm": ph.t0,
            "P_true_apex_D": p_true,
            "P_simk_apex_D": p_simk,
            "conv_bias_apex_D": float(p_simk - p_true),
            "P_true_cone_D": m_loc["P_true_cone_steep_D"],
            "P_true_cone_mat_max_D": m_loc["P_true_cone_mat_max_D"],
            "P_true_cone_se_D": m_loc["P_true_cone_se_D"],
            "t_normal_cone_mm": m_loc["t_normal_cone_mm"],
            "P_simk_cone_D": m_loc["P_simk_cone_D"],
            "conv_bias_cone_D": m_loc["conv_bias_cone_D"],
            "k_simk_axial_max_D": m_loc["k_simk_axial_max_D"],
            "p_true_axial_max_D": m_loc["p_true_axial_max_D"],
            "k_simk_princ_max_D": m_loc["k_simk_princ_max_D"],
            "p_true_princ_steep_max_D": m_loc["p_true_princ_steep_max_D"],
        }

    # Unobservable posterior-ratio convention width on Placido scan (B1 directional dichotomy!)
    # At keratoconic anterior cone radius Ra_cone = 0.3375 / (57.70 D) = 5.849 mm,
    # Placido cannot observe rho = Rp/Ra in [0.70, 0.88] or t in [0.38, 0.62] mm:
    Ra_kc_cone_mm = (N_K - 1.0) * 1000.0 / phenotypes_summary["kc_baseline"]["P_simk_cone_D"]
    b_lo_kc_unobs = corneal_simk_D(Ra_kc_cone_mm) - corneal_true_power_D(Ra_kc_cone_mm, 0.88 * Ra_kc_cone_mm, 0.62)
    b_hi_kc_unobs = corneal_simk_D(Ra_kc_cone_mm) - corneal_true_power_D(Ra_kc_cone_mm, 0.70 * Ra_kc_cone_mm, 0.38)
    b_width_kc_unobs = float(b_hi_kc_unobs - b_lo_kc_unobs)
    # Normal eye Ra = 7.75 mm unobservable width:
    b_lo_norm_unobs = corneal_simk_D(7.75) - corneal_true_power_D(7.75, 0.88 * 7.75, 0.62)
    b_hi_norm_unobs = corneal_simk_D(7.75) - corneal_true_power_D(7.75, 0.70 * 7.75, 0.38)
    b_width_norm_unobs = float(b_hi_norm_unobs - b_lo_norm_unobs)

    # 2. 6-DOF SE(3) Rigid Registration Benchmark (smooth + 3 discrete Cartesian raster grids!)
    rot_gt_deg = np.array([2.4, -1.8, 2.5], dtype=np.float64)
    omega_gt = jnp.asarray(np.deg2rad(rot_gt_deg))
    t_gt = jnp.array([0.28, -0.22, 0.06], dtype=jnp.float64)
    xi_gt = jnp.concatenate([omega_gt, t_gt])

    z_kc_base = anterior_sag_fn(kc_base)
    zp_kc_base = posterior_sag_fn(kc_base)
    z_kc_moved = transformed_surface_z(z_kc_base, xi_gt)
    zp_kc_moved = transformed_surface_z(zp_kc_base, xi_gt)

    _, _, xs_eval, ys_eval, _ = make_polar_grid(32, 64, 3.2, 0.0)
    z1_vals = np.asarray(jax.vmap(z_kc_base)(xs_eval, ys_eval))
    z2_vals = np.asarray(jax.vmap(z_kc_moved)(xs_eval, ys_eval))
    raw_elev_rmse_um = float(np.sqrt(np.mean((z2_vals - z1_vals) ** 2)) * 1000.0)
    raw_elev_p2v_um = float((np.max(z2_vals - z1_vals) - np.min(z2_vals - z1_vals)) * 1000.0)

    xi_hat, post_reg_rmse_um = register_6dof_se3(z_kc_base, z_kc_moved, nr=24, ntheta=48, r_reg=3.2)
    R_gt = rodrigues_rot(omega_gt)
    R_hat = rodrigues_rot(xi_hat[:3])
    rot_err_deg = rot_to_axis_angle_deg(R_hat.T @ R_gt)
    trans_err_um = float(np.linalg.norm(np.asarray(xi_hat[3:] - t_gt)) * 1000.0)

    discrete_icp_runs = []
    for ng in [25, 49, 97]:
        z_mov_raster = make_bilinear_grid_interpolator(z_kc_moved, ng, half_span=4.2)
        xi_d, rmse_d_um = register_6dof_se3(z_kc_base, z_mov_raster, nr=24, ntheta=48, r_reg=3.2)
        r_err_d = rot_to_axis_angle_deg(rodrigues_rot(xi_d[:3]).T @ R_gt)
        t_err_d = float(np.linalg.norm(np.asarray(xi_d[3:] - t_gt)) * 1000.0)
        discrete_icp_runs.append({
            "grid": f"{ng}x{ng}",
            "spacing_mm": float(8.4 / (ng - 1)),
            "rmse_um": rmse_d_um,
            "trans_err_um": t_err_d,
            "rot_err_deg": r_err_d,
        })

    z_norm_base = anterior_sag_fn(normal)
    z_norm_moved = transformed_surface_z(z_norm_base, xi_gt)
    _, norm_reg_rmse_um = register_6dof_se3(z_norm_base, z_norm_moved, nr=24, ntheta=48, r_reg=3.2)
    z_lasik_base = anterior_sag_fn(post_lasik)
    z_lasik_moved = transformed_surface_z(z_lasik_base, xi_gt)
    _, lasik_reg_rmse_um = register_6dof_se3(z_lasik_base, z_lasik_moved, nr=24, ntheta=48, r_reg=3.2)

    # 3. Uniform r = 2.0 3-Grid Polar Celik GCI Convergence (16x32 -> 32x64 -> 64x128)
    grids = [(16, 32), (32, 64), (64, 128)]
    zp_kc_post_only = posterior_sag_fn(kc_post_only)
    bfs_grid_runs = []
    bfs_w3_jump_runs = []
    kfd_grid_runs = []
    for nr, nt in grids:
        bfs_b = fit_bfs_elevation(zp_kc_base, nr, nt, ZONE_R_MM, (kc_base.xc, kc_base.yc))
        bfs_b["grid"] = f"{nr}x{nt}"
        bfs_grid_runs.append(bfs_b)

        bfs_w3 = fit_bfs_elevation(zp_kc_post_only, nr, nt, ZONE_R_MM, (kc_base.xc, kc_base.yc))
        bfs_w3_jump_runs.append({
            "grid": f"{nr}x{nt}",
            "delta_cone_refit_um": float(bfs_w3["cone_bfs_elev_um"] - bfs_b["cone_bfs_elev_um"]),
            "delta_cone_fixed_um": float(
                eval_elevation_against_fixed_bfs(zp_kc_post_only, bfs_b, (kc_base.xc, kc_base.yc))
                - bfs_b["cone_bfs_elev_um"]
            ),
        })

        kfd = discrete_polar_axial_kmax(z_kc_base, nr, nt, ZONE_R_MM)
        kfd["grid"] = f"{nr}x{nt}"
        kfd_grid_runs.append(kfd)

    gci_bfs_post = celik_gci(
        bfs_grid_runs[0]["cone_bfs_elev_um"],
        bfs_grid_runs[1]["cone_bfs_elev_um"],
        bfs_grid_runs[2]["cone_bfs_elev_um"],
        r=2.0,
    )
    gci_bfs_w3_jump = celik_gci(
        bfs_w3_jump_runs[0]["delta_cone_refit_um"],
        bfs_w3_jump_runs[1]["delta_cone_refit_um"],
        bfs_w3_jump_runs[2]["delta_cone_refit_um"],
        r=2.0,
    )
    gci_bfs_radius = celik_gci(
        bfs_grid_runs[0]["R_bfs"],
        bfs_grid_runs[1]["R_bfs"],
        bfs_grid_runs[2]["R_bfs"],
        r=2.0,
    )
    gci_kmean = celik_gci(
        kfd_grid_runs[0]["mean_axial_K_D"],
        kfd_grid_runs[1]["mean_axial_K_D"],
        kfd_grid_runs[2]["mean_axial_K_D"],
        r=2.0,
    )
    gci_kmax_fd = celik_gci(
        kfd_grid_runs[0]["max_axial_K_D"],
        kfd_grid_runs[1]["max_axial_K_D"],
        kfd_grid_runs[2]["max_axial_K_D"],
        r=2.0,
    )
    gci_discrete_icp_rmse = celik_gci(
        discrete_icp_runs[0]["rmse_um"],
        discrete_icp_runs[1]["rmse_um"],
        discrete_icp_runs[2]["rmse_um"],
        r=2.0,
    )

    # Verify exact B3 matching between fine discrete FD axial Kmax and continuous autodiff axial Kmax!
    m_kc_0 = eval_corneal_maps(z_kc_base, zp_kc_base, kc_base, nr=32, ntheta=96)
    fd_vs_analytic_kmax_diff_D = abs(kfd_grid_runs[2]["max_axial_K_D"] - m_kc_0["k_simk_axial_max_D"])

    # 4. Decentration & Ocular Tilt Sweeps
    deltas_mm = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    decentration_sweep = []
    for d in deltas_mm:
        xi_d = jnp.array([0.0, 0.0, 0.0, d, 0.0, 0.0], dtype=jnp.float64)
        z_kc_d = transformed_surface_z(z_kc_base, xi_d)
        z_norm_d = transformed_surface_z(z_norm_base, xi_d)
        e_norm_lean_um = (ZONE_R_MM * d / normal.Ra) * 1000.0
        e_kc_lean_um = (ZONE_R_MM * d / kc_base.Ra) * 1000.0
        e_norm_num_um = 0.5 * abs(
            float(z_norm_d(jnp.float64(-ZONE_R_MM), jnp.float64(0.0)) - z_norm_base(jnp.float64(-ZONE_R_MM), jnp.float64(0.0)))
            - float(z_norm_d(jnp.float64(ZONE_R_MM), jnp.float64(0.0)) - z_norm_base(jnp.float64(ZONE_R_MM), jnp.float64(0.0)))
        ) * 1000.0
        e_kc_num_um = 0.5 * abs(
            float(z_kc_d(jnp.float64(-ZONE_R_MM), jnp.float64(0.0)) - z_kc_base(jnp.float64(-ZONE_R_MM), jnp.float64(0.0)))
            - float(z_kc_d(jnp.float64(ZONE_R_MM), jnp.float64(0.0)) - z_kc_base(jnp.float64(ZONE_R_MM), jnp.float64(0.0)))
        ) * 1000.0
        decentration_sweep.append({
            "delta_mm": float(d),
            "norm_elev_lean_um": float(e_norm_lean_um),
            "norm_elev_num_um": float(e_norm_num_um),
            "kc_elev_lean_um": float(e_kc_lean_um),
            "kc_elev_num_um": float(e_kc_num_um),
        })

    m_norm_0 = eval_corneal_maps(z_norm_base, posterior_sag_fn(normal), normal, nr=32, ntheta=96)
    tilt_sweep = []
    for deg in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]:
        xi_t = jnp.array([math.radians(deg), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
        z_kc_t = transformed_surface_z(z_kc_base, xi_t)
        zp_kc_t = transformed_surface_z(zp_kc_base, xi_t)
        z_norm_t = transformed_surface_z(z_norm_base, xi_t)
        zp_norm_t = transformed_surface_z(posterior_sag_fn(normal), xi_t)
        m_kc_t = eval_corneal_maps(z_kc_t, zp_kc_t, kc_base, nr=32, ntheta=96)
        m_norm_t = eval_corneal_maps(z_norm_t, zp_norm_t, normal, nr=32, ntheta=96)
        tilt_sweep.append({
            "tilt_deg": float(deg),
            "kc_purkinje_axial_kmax_shift_D": float(m_kc_t["k_simk_axial_max_D"] - m_kc_0["k_simk_axial_max_D"]),
            "norm_purkinje_axial_kmax_shift_D": float(m_norm_t["k_simk_axial_max_D"] - m_norm_0["k_simk_axial_max_D"]),
            "kc_princ_kmax_shift_D": float(m_kc_t["k_simk_princ_max_D"] - m_kc_0["k_simk_princ_max_D"]),
        })

    # 5. Zero-Oracle Observable-Only Sensitivity Calibration (computed strictly from baseline S1!)
    lip_obs = calibrate_observable_alignment_lipschitz(z_kc_base, zp_kc_base, kc_base)
    L_ax = lip_obs["L_axial_D_per_um"]
    L_pr = lip_obs["L_princ_D_per_um"]

    # 6. Concrete Clinical Witnesses (Zero-Oracle Budgets + Consistent Endpoints!)
    z_kc_prog = anterior_sag_fn(kc_prog)
    zp_kc_prog = posterior_sag_fn(kc_prog)
    m_kc_base = m_kc_0
    m_kc_prog = eval_corneal_maps(z_kc_prog, zp_kc_prog, kc_prog, nr=32, ntheta=96)
    m_kc_moved = eval_corneal_maps(z_kc_moved, zp_kc_moved, kc_base, nr=32, ntheta=96)

    R_hat_inv = rodrigues_rot(xi_hat[:3]).T
    t_hat_inv = -(R_hat_inv @ xi_hat[3:])
    xi_inv = jnp.concatenate([-xi_hat[:3], t_hat_inv])
    z_kc_realigned = transformed_surface_z(z_kc_moved, xi_inv)
    zp_kc_realigned = transformed_surface_z(zp_kc_moved, xi_inv)
    m_kc_realigned = eval_corneal_maps(z_kc_realigned, zp_kc_realigned, kc_base, nr=32, ntheta=96)

    # --- Witness A: False-Progression Alarm (Stable KC eye, Endpoint = Anterior Axial Kmax) ---
    # Visit 1 (OCT): two-surface axial peak; Visit 2 (Placido, misaligned): axial SimK peak
    # Observable-only raw budget: b_conv from observable Visit 1 OCT anterior/posterior maps + L_ax * raw_elev_rmse_um
    b_conv_obs_A = float(m_kc_base["conv_bias_axial_max_D"])
    r_align_obs_A_raw = float(L_ax * raw_elev_rmse_um + DISC_FLOOR_D)
    raw_delta_A = float(m_kc_moved["k_simk_axial_max_D"] - m_kc_base["p_true_axial_max_D"])
    gate_A_raw = three_zone_gate(raw_delta_A, r_align=r_align_obs_A_raw, b_conv=b_conv_obs_A, tau=1.0)
    # Verify observable envelope soundness: |delta_obs - delta_true| <= B_obs (true = 0.0)
    envelope_A_raw_ok = abs(raw_delta_A - 0.0) <= gate_A_raw["B_total"]

    # After 6-DOF SE(3) registration + unified anterior axial SimK convention (SAME endpoint!):
    aligned_delta_A = float(m_kc_realigned["k_simk_axial_max_D"] - m_kc_base["k_simk_axial_max_D"])
    r_align_obs_A_post = float(L_ax * post_reg_rmse_um + DISC_FLOOR_D)
    gate_A_aligned = three_zone_gate(aligned_delta_A, r_align=r_align_obs_A_post, b_conv=0.0, tau=1.0)
    envelope_A_post_ok = abs(aligned_delta_A - 0.0) <= gate_A_aligned["B_total"]

    # --- Witness B: Masked-Progression Hazard (Truly Progressing KC eye, Endpoint = Intrinsic Principal/Tangential Kmax) ---
    # Visit 1 (Placido): anterior tangential/principal SimK Kmax;
    # Visit 2 (OCT, misaligned): exact co-meridional two-surface steepest-meridian thick-cornea power
    xi_prog_pose = jnp.array(
        [math.radians(-1.5), math.radians(1.0), math.radians(1.5), 0.18, -0.12, 0.04],
        dtype=jnp.float64,
    )
    z_kc_prog_moved = transformed_surface_z(z_kc_prog, xi_prog_pose)
    zp_kc_prog_moved = transformed_surface_z(zp_kc_prog, xi_prog_pose)
    m_kc_prog_moved = eval_corneal_maps(z_kc_prog_moved, zp_kc_prog_moved, kc_prog, nr=32, ntheta=96)

    # Observable raw elevation RMSE between Visit 1 and Visit 2 anterior surfaces:
    z2_prog_vals = np.asarray(jax.vmap(z_kc_prog_moved)(xs_eval, ys_eval))
    raw_elev_rmse_B_um = float(np.sqrt(np.mean((z2_prog_vals - z1_vals) ** 2)) * 1000.0)

    xi_prog_hat, prog_reg_rmse_um = register_6dof_se3(z_kc_base, z_kc_prog_moved, nr=24, ntheta=48, r_reg=3.2)
    R_p_inv = rodrigues_rot(xi_prog_hat[:3]).T
    t_p_inv = -(R_p_inv @ xi_prog_hat[3:])
    xi_p_inv = jnp.concatenate([-xi_prog_hat[:3], t_p_inv])
    z_kc_prog_realigned = transformed_surface_z(z_kc_prog_moved, xi_p_inv)
    zp_kc_prog_realigned = transformed_surface_z(zp_kc_prog_moved, xi_p_inv)
    m_kc_prog_realigned = eval_corneal_maps(z_kc_prog_realigned, zp_kc_prog_realigned, kc_prog, nr=32, ntheta=96)

    true_prog_princ_D = float(m_kc_prog["k_simk_princ_max_D"] - m_kc_base["k_simk_princ_max_D"])
    true_prog_axial_D = float(m_kc_prog["k_simk_axial_max_D"] - m_kc_base["k_simk_axial_max_D"])

    # Same tangential/principal endpoint BEFORE and AFTER alignment + convention unification!
    raw_delta_B = float(m_kc_prog_moved["p_true_princ_steep_max_D"] - m_kc_base["k_simk_princ_max_D"])
    # Observable-only b_conv from Visit 2 OCT's own anterior+posterior maps (ZERO oracle!)
    b_conv_obs_B = float(m_kc_prog_moved["conv_bias_princ_max_D"])
    r_align_obs_B_raw = float(L_pr * raw_elev_rmse_B_um + DISC_FLOOR_D)
    gate_B_raw = three_zone_gate(raw_delta_B, r_align=r_align_obs_B_raw, b_conv=b_conv_obs_B, tau=1.0)
    envelope_B_raw_ok = abs(raw_delta_B - true_prog_princ_D) <= gate_B_raw["B_total"]

    # After 6-DOF SE(3) registration + unified anterior tangential SimK convention (SAME endpoint!):
    aligned_delta_B_pr = float(m_kc_prog_realigned["k_simk_princ_max_D"] - m_kc_base["k_simk_princ_max_D"])
    r_align_obs_B_post_pr = float(L_pr * prog_reg_rmse_um + DISC_FLOOR_D)
    gate_B_aligned_pr = three_zone_gate(aligned_delta_B_pr, r_align=r_align_obs_B_post_pr, b_conv=0.0, tau=1.0)
    envelope_B_post_ok = abs(aligned_delta_B_pr - true_prog_princ_D) <= gate_B_aligned_pr["B_total"]

    # Also report extrinsic axial endpoint transparently for comparison:
    aligned_delta_B_ax = float(m_kc_prog_realigned["k_simk_axial_max_D"] - m_kc_base["k_simk_axial_max_D"])
    r_align_obs_B_post_ax = float(L_ax * prog_reg_rmse_um + DISC_FLOOR_D)
    gate_B_aligned_ax = three_zone_gate(aligned_delta_B_ax, r_align=r_align_obs_B_post_ax, b_conv=0.0, tau=1.0)

    # Matched cone-apex posterior BFS elevation (fixed baseline BFS AND refit floating BFS!)
    bfs_base_64 = bfs_grid_runs[2]
    bfs_prog_64 = fit_bfs_elevation(zp_kc_prog, 64, 128, ZONE_R_MM, (kc_base.xc, kc_base.yc))
    prog_post_bfs_cone_refit_um = float(bfs_prog_64["cone_bfs_elev_um"] - bfs_base_64["cone_bfs_elev_um"])
    prog_post_bfs_cone_fixed_um = float(
        eval_elevation_against_fixed_bfs(zp_kc_prog, bfs_base_64, (kc_base.xc, kc_base.yc))
        - bfs_base_64["cone_bfs_elev_um"]
    )

    # --- Witness C: Subclinical Posterior-Only Ectasia (kc_base -> kc_post_only) ---
    z_kc_post_ant = anterior_sag_fn(kc_post_only)
    m_kc_post_only = eval_corneal_maps(z_kc_post_ant, zp_kc_post_only, kc_post_only, nr=32, ntheta=96)
    bfs_post_only_64 = fit_bfs_elevation(zp_kc_post_only, 64, 128, ZONE_R_MM, (kc_base.xc, kc_base.yc))
    post_only_delta_simk_D = float(corneal_simk_D(kc_post_only.Ra) - corneal_simk_D(kc_base.Ra))
    post_only_delta_kmax_ant_D = float(m_kc_post_only["k_simk_axial_max_D"] - m_kc_base["k_simk_axial_max_D"])
    post_only_cone_refit_jump_um = float(bfs_post_only_64["cone_bfs_elev_um"] - bfs_base_64["cone_bfs_elev_um"])
    post_only_cone_fixed_jump_um = float(
        eval_elevation_against_fixed_bfs(zp_kc_post_only, bfs_base_64, (kc_base.xc, kc_base.yc))
        - bfs_base_64["cone_bfs_elev_um"]
    )
    post_only_power_apex_D = float(
        corneal_true_power_D(kc_post_only.Ra, kc_post_only.Rp, kc_post_only.t0)
        - corneal_true_power_D(kc_base.Ra, kc_base.Rp, kc_base.t0)
    )
    post_only_power_cone_comeri_D = float(
        m_kc_post_only["P_true_cone_steep_D"] - m_kc_base["P_true_cone_steep_D"]
    )
    post_only_power_cone_se_D = float(m_kc_post_only["P_true_cone_se_D"] - m_kc_base["P_true_cone_se_D"])

    return {
        "phenotypes": phenotypes_summary,
        "unobservable_posterior_ratio_width": {
            "kc_cone_Ra_mm": float(Ra_kc_cone_mm),
            "kc_b_lo_D": float(b_lo_kc_unobs),
            "kc_b_hi_D": float(b_hi_kc_unobs),
            "kc_width_D": b_width_kc_unobs,
            "normal_Ra_mm": 7.75,
            "normal_b_lo_D": float(b_lo_norm_unobs),
            "normal_b_hi_D": float(b_hi_norm_unobs),
            "normal_width_D": b_width_norm_unobs,
        },
        "observable_lipschitz_calibration": lip_obs,
        "registration_6dof": {
            "ground_truth_rot_deg": rot_gt_deg.tolist(),
            "ground_truth_trans_mm": [float(v) for v in t_gt],
            "recovered_rot_deg": [float(math.degrees(v)) for v in xi_hat[:3]],
            "recovered_trans_mm": [float(v) for v in xi_hat[3:]],
            "raw_elev_rmse_um": raw_elev_rmse_um,
            "raw_elev_p2v_um": raw_elev_p2v_um,
            "post_reg_rmse_um": post_reg_rmse_um,
            "trans_err_um": trans_err_um,
            "rot_err_deg": rot_err_deg,
            "normal_reg_rmse_um": norm_reg_rmse_um,
            "post_lasik_reg_rmse_um": lasik_reg_rmse_um,
            "discrete_raster_icp_3grid": discrete_icp_runs,
            "gci_discrete_icp_rmse_um": gci_discrete_icp_rmse,
        },
        "gci_3grid": {
            "grids": ["16x32", "32x64", "64x128"],
            "refinement_ratio": 2.0,
            "bfs_runs": bfs_grid_runs,
            "bfs_w3_jump_runs": bfs_w3_jump_runs,
            "kfd_runs": kfd_grid_runs,
            "gci_bfs_post_cone_elev_um": gci_bfs_post,
            "gci_bfs_w3_cone_jump_um": gci_bfs_w3_jump,
            "gci_bfs_radius_mm": gci_bfs_radius,
            "gci_mean_axial_K_D": gci_kmean,
            "gci_max_axial_K_D": gci_kmax_fd,
            "fd_vs_analytic_kmax_diff_D": float(fd_vs_analytic_kmax_diff_D),
        },
        "decentration_sweep": decentration_sweep,
        "tilt_sweep": tilt_sweep,
        "witness_false_progression": {
            "endpoint": "anterior_axial_Kmax",
            "true_change_D": 0.0,
            "convention_bias_obs_D": b_conv_obs_A,
            "actual_axial_tilt_shift_D": float(m_kc_moved["k_simk_axial_max_D"] - m_kc_base["k_simk_axial_max_D"]),
            "raw_delta_obs_D": raw_delta_A,
            "raw_elev_rmse_um": raw_elev_rmse_um,
            "raw_gate": gate_A_raw,
            "raw_envelope_sound": bool(envelope_A_raw_ok),
            "aligned_delta_obs_D": aligned_delta_A,
            "aligned_elev_rmse_um": post_reg_rmse_um,
            "aligned_gate": gate_A_aligned,
            "aligned_envelope_sound": bool(envelope_A_post_ok),
        },
        "witness_masked_progression": {
            "endpoint": "intrinsic_principal_tangential_Kmax",
            "true_prog_princ_max_D": true_prog_princ_D,
            "true_prog_axial_max_D": true_prog_axial_D,
            "true_post_bfs_cone_refit_jump_um": prog_post_bfs_cone_refit_um,
            "true_post_bfs_cone_fixed_jump_um": prog_post_bfs_cone_fixed_um,
            "raw_elev_rmse_um": raw_elev_rmse_B_um,
            "raw_delta_obs_D": raw_delta_B,
            "raw_gate": gate_B_raw,
            "raw_envelope_sound": bool(envelope_B_raw_ok),
            "reg_rmse_um": prog_reg_rmse_um,
            "aligned_delta_princ_D": aligned_delta_B_pr,
            "aligned_gate_princ": gate_B_aligned_pr,
            "aligned_envelope_sound": bool(envelope_B_post_ok),
            "aligned_delta_axial_D": aligned_delta_B_ax,
            "aligned_gate_axial": gate_B_aligned_ax,
        },
        "witness_posterior_only_ectasia": {
            "delta_simk_apex_D": post_only_delta_simk_D,
            "delta_kmax_anterior_D": post_only_delta_kmax_ant_D,
            "baseline_cone_bfs_um": bfs_base_64["cone_bfs_elev_um"],
            "followup_cone_bfs_refit_um": bfs_post_only_64["cone_bfs_elev_um"],
            "delta_cone_bfs_refit_um": post_only_cone_refit_jump_um,
            "delta_cone_bfs_fixed_um": post_only_cone_fixed_jump_um,
            "delta_true_power_apex_D": post_only_power_apex_D,
            "delta_true_power_cone_comeri_D": post_only_power_cone_comeri_D,
            "delta_true_power_cone_se_D": post_only_power_cone_se_D,
        },
    }


if __name__ == "__main__":
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/p08_sim_out.json")
    data = run_all()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"P08_SANDBOX_SIM_OK -> {out_path}")
