"""Track-agnostic self-calibration: the floor homography that makes the lane CONSTANT WIDTH.

Works on any DeepRacer-style track (no layout knowledge): the two white edge lines are a pair of
curves at a constant distance W apart on the floor. We look for the rectifying homography
H (image -> floor, metres) under which every left-edge point is exactly W from the right edge
(and vice versa), and the dash centroids sit W/2 from both. H is fixed only up to a similarity of
the floor (rotation, translation, and a reflection we exclude), so it is parametrised as

    H = S(scale) @ A(alpha, beta) @ P(l1, l2)        (Hartley & Zisserman's stratification)

with P carrying the vanishing line (projective part), A the affine part (2 DOF) and the scale
set by W. The constraint needs edge directions that vary: a curve spanning a wide range of
headings pins down perspective + affine; straights alone leave the vanishing line along them
undetermined. `fit` reports the Jacobian's singular values/condition number and the parameter
covariance, and warns when the visible lane spans < 45 degrees of heading.

W is the distance between the two white lines' CENTRES (the skeleton of the line mask); for the
lab track's design it is 0.66 m asphalt + one 0.04 m line = 0.70 m (pass it from TrackSpec).
This is a CROSS-CHECK in realtrack, not the primary calibration: the self-calibrated homography
need not be consistent with a square-pixel pinhole (then no camera height comes out of it, and the
LED-height correction is impossible), and on some views it lands in a local minimum.
"""
from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from . import features as feat
from .geometry import Camera, camera_from_homography, focal_from_homography


# --------------------------------------------------------------------------------------
# Image-space centre path and left/right edge labelling
# --------------------------------------------------------------------------------------


def skeleton_path(mask: np.ndarray) -> np.ndarray:
    """Longest simple path through the mask's skeleton (double BFS on the pixel graph); ported
    from the 2026-10-17 tracker. Returns ordered (N,2) (x, y)."""
    skel = cv2.ximgproc.thinning(mask, thinningType=cv2.ximgproc.THINNING_GUOHALL)
    ys, xs = np.nonzero(skel)
    pts = set(zip(ys.tolist(), xs.tolist()))
    if len(pts) < 10:
        raise RuntimeError("road skeleton too small")

    def nb(p):
        y, x = p
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                q = (y + dy, x + dx)
                if (dy or dx) and q in pts:
                    yield q

    def far(start):
        seen = {start: None}
        dq = deque([start])
        last = start
        while dq:
            c = dq.popleft()
            last = c
            for n in nb(c):
                if n not in seen:
                    seen[n] = c
                    dq.append(n)
        return last, seen

    a, _ = far(next(iter(pts)))
    b, seen = far(a)
    path = []
    c = b
    while c is not None:
        path.append(c)
        c = seen[c]
    arr = np.array([(x, y) for y, x in path[::-1]], float)
    # light smoothing
    k = 15
    if len(arr) > 3 * k:
        ker = np.ones(k) / k
        sm = np.column_stack([np.convolve(arr[:, 0], ker, "same"), np.convolve(arr[:, 1], ker, "same")])
        sm[:k], sm[-k:] = arr[:k], arr[-k:]
        arr = sm
    return arr


def label_edges(F: feat.TrackFeatures, end_trim: float = 0.03):
    """Split the border-line pixels into the LEFT and RIGHT edge of the image-space centre path
    (road-mask skeleton). Drops pixels that sit past the path's ends (e.g. a line across the
    track at a wall) or far from it."""
    path = skeleton_path(F.road)
    tree = cKDTree(path)
    dist, i = tree.query(F.border_px)
    n = len(path)
    i0 = np.clip(i - 3, 0, n - 1)
    i1 = np.clip(i + 3, 0, n - 1)
    tan = path[i1] - path[i0]
    rel = F.border_px - path[i]
    cross = tan[:, 0] * rel[:, 1] - tan[:, 1] * rel[:, 0]
    # local road half-width in px from the distance transform along the path
    dt = cv2.distanceTransform(F.road, cv2.DIST_L2, 5)
    pi = np.clip(path.round().astype(int), 0, [F.road.shape[1] - 1, F.road.shape[0] - 1])
    half = dt[pi[:, 1], pi[:, 0]]
    ok = (i > end_trim * n) & (i < (1 - end_trim) * n) & (dist < 1.8 * np.maximum(half[i], 5) + 10)
    left = F.border_px[ok & (cross < 0)]
    right = F.border_px[ok & (cross > 0)]
    return left, right, path


# --------------------------------------------------------------------------------------
# Homography parametrisation
# --------------------------------------------------------------------------------------


def _norm_T(w: int, h: int) -> np.ndarray:
    s = 1.0 / max(w, h)
    return np.array([[s, 0, -0.5 * w * s], [0, s, -0.5 * h * s], [0, 0, 1.0]])


def H_from_params(p: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Image (pixels) -> floor (metres). p = (l1, l2, alpha, beta, log_scale), in normalised
    image coordinates (centred, divided by the larger image side)."""
    l1, l2, alpha, beta, ls = p
    P = np.array([[1, 0, 0], [0, 1, 0], [l1, l2, 1.0]])
    A = np.array([[1 / beta, -alpha / beta, 0], [0, 1, 0], [0, 0, 1.0]])
    S = np.diag([math.exp(ls), math.exp(ls), 1.0])
    return S @ A @ P @ T


def apply(H: np.ndarray, px: np.ndarray) -> np.ndarray:
    q = np.column_stack([px, np.ones(len(px))]) @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return q[:, :2] / q[:, 2:3]


def _dist_to_curve(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Distance from each point of P to the polyline-ish point cloud Q (nearest point, refined to
    the segment between Q's nearest point and its nearest neighbour)."""
    tree = cKDTree(Q)
    _, idx = tree.query(P, k=2)
    a, b = Q[idx[:, 0]], Q[idx[:, 1]]
    v = b - a
    L2 = np.maximum((v ** 2).sum(1), 1e-18)
    t = np.clip(((P - a) * v).sum(1) / L2, 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * v), axis=1)


def _residuals(p, T, left, right, dash, W):
    H = H_from_params(p, T)
    L = apply(H, left)
    R = apply(H, right)
    if not (np.isfinite(L).all() and np.isfinite(R).all()):
        return np.full(len(left) + len(right) + 2 * len(dash), 1.0)
    r = [_dist_to_curve(L, R) - W, _dist_to_curve(R, L) - W]
    if len(dash):
        D = apply(H, dash)
        if np.isfinite(D).all():
            r += [_dist_to_curve(D, L) - W / 2, _dist_to_curve(D, R) - W / 2]
    # forbid the vanishing line from crossing the lane (points must map with the same sign)
    q = np.column_stack([np.r_[left, right], np.ones(len(left) + len(right))]) @ (H_from_params(p, T)).T
    neg = np.minimum(q[:, 2], 0)
    return np.concatenate(r + [10 * neg])


def heading_span_deg(path_floor: np.ndarray) -> float:
    d = np.diff(path_floor, axis=0)
    ang = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    return float(np.degrees(np.ptp(ang)))


def fit(F: feat.TrackFeatures, W: float = 0.70, init_cam: Camera | None = None, log=print) -> dict:
    """Constant-width self-calibration. Returns a dict with H (image->floor), the implied camera,
    residual statistics (near vs far), conditioning and the recovered geometry."""
    h, w = F.shape
    T = _norm_T(w, h)
    left, right, path = label_edges(F)
    if len(left) < 50 or len(right) < 50:
        raise RuntimeError(f"self-calibration: too few edge pixels (left {len(left)}, right {len(right)})")
    rng = np.random.default_rng(0)
    sub_l = left[rng.choice(len(left), min(len(left), 900), replace=False)]
    sub_r = right[rng.choice(len(right), min(len(right), 900), replace=False)]
    dash = F.dash_centroids
    inits = []
    if init_cam is not None:
        inits.append(_params_from_camera(init_cam, T))
    # physical-camera grid init: f, tilt (from looking straight down), roll
    for fr in (0.55, 0.75, 1.0, 1.3):
        for tilt in np.radians(np.arange(10, 80, 7.5)):
            for roll in np.radians((-10, 0, 10)):
                cam = _camera_tilted(fr * w, tilt, roll, w, h)
                p = _params_from_camera(cam, T)
                if p is not None:
                    inits.append(p)
    best = None
    for p0 in inits:
        if p0 is None:
            continue
        r0 = _residuals(p0, T, sub_l[::4], sub_r[::4], dash, W)
        c0 = float(np.mean(np.minimum(np.abs(r0), 0.3)))
        if best is None or c0 < best[0]:
            best = (c0, p0)
    # refine the best few coarse candidates fully
    cands = sorted(((float(np.mean(np.minimum(np.abs(_residuals(p0, T, sub_l[::4], sub_r[::4], dash, W)), 0.3))), i)
                    for i, p0 in enumerate(inits) if p0 is not None))[:6]
    results = []
    for _, i in cands:
        sol = least_squares(_residuals, inits[i], args=(T, sub_l, sub_r, dash, W), loss="soft_l1",
                            f_scale=0.01, x_scale="jac", max_nfev=300)
        results.append(sol)
    sol = min(results, key=lambda s: s.cost)
    H = H_from_params(sol.x, T)
    # statistics on ALL edge pixels
    L = apply(H, left)
    Rr = apply(H, right)
    wl = _dist_to_curve(L, Rr)
    wr = _dist_to_curve(Rr, L)
    # conditioning: singular values of the (unrobust) Jacobian at the solution
    J = sol.jac
    sv = np.linalg.svd(J, compute_uv=False)
    cond = float(sv[0] / max(sv[-1], 1e-15))
    resid = sol.fun[: len(sub_l) + len(sub_r)]
    s2 = float(np.median(np.abs(resid)) / 0.6745) ** 2
    cov = np.linalg.pinv(J.T @ J) * s2
    sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    # implied pinhole camera
    Hinv = np.linalg.inv(H)  # floor -> image
    f, fest = focal_from_homography(Hinv, w / 2, h / 2)
    cam = None
    if f:
        cam = camera_from_homography(Hinv, f, w / 2, h / 2, w, h)
        if cam.center[2] < 0:
            # reflected floor frame: flip y on the floor side
            Fl = np.diag([1, -1, 1.0])
            H = Fl @ H
            Hinv = np.linalg.inv(H)
            f, fest = focal_from_homography(Hinv, w / 2, h / 2)
            cam = camera_from_homography(Hinv, f, w / 2, h / 2, w, h)
            L = apply(H, left)
            Rr = apply(H, right)
    # near / far split by distance to the camera's ground point (or by image row)
    allp = np.r_[L, Rr]
    allw = np.r_[wl, wr]
    if cam is not None:
        dcam = np.linalg.norm(allp - cam.center[None, :2], axis=1)
    else:
        dcam = -np.r_[left[:, 1], right[:, 1]]
    med = np.median(dcam)
    path_floor = apply(H, path[:: max(1, len(path) // 300)])
    span = heading_span_deg(path_floor)
    out = dict(
        H=H, camera=cam, f_px=f, f_estimates=fest, W=W,
        width_residual=dict(
            median_m=float(np.median(allw)), sd_m=float(np.std(allw)),
            robust_sd_m=float(1.4826 * np.median(np.abs(allw - np.median(allw)))),
            near_median_m=float(np.median(allw[dcam <= med])), far_median_m=float(np.median(allw[dcam > med])),
            near_sd_m=float(np.std(allw[dcam <= med])), far_sd_m=float(np.std(allw[dcam > med])),
            n=int(len(allw))),
        conditioning=dict(cond=cond, singular_values=[float(v) for v in sv],
                          param_sd=dict(zip(["l1", "l2", "alpha", "beta", "log_scale"], [float(v) for v in sd]))),
        heading_span_deg=span,
        warnings=[],
        params=sol.x, left_floor=L, right_floor=Rr, left_px=left, right_px=right, path_px=path,
    )
    if span < 45:
        out["warnings"].append(f"the visible lane spans only {span:.0f} deg of heading: perspective is poorly "
                               "constrained by constant width (straights only)")
    if cond > 1e4:
        out["warnings"].append(f"ill-conditioned fit (condition number {cond:.0f})")
    if fest and all(fest.values()):
        a, b = fest["orthogonality"], fest["equal_norm"]
        out["pinhole_consistency"] = dict(f_orthogonality=a, f_equal_norm=b, rel_diff=abs(a - b) / max(a, b))
    return out


def _camera_tilted(f, tilt, roll, w, h) -> Camera:
    """A camera 1 m above the floor origin, pitched `tilt` down from horizontal, rolled."""
    # camera looking along world +y, then pitched down and rolled
    Rx = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])  # world->camera for a horizontal camera along +y
    ct, st = math.cos(tilt), math.sin(tilt)
    pitch = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])
    cr, sr = math.cos(roll), math.sin(roll)
    rollm = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1.0]])
    R = rollm @ pitch.T @ Rx
    C = np.array([0, 0, 1.0])
    return Camera(f, w / 2, h / 2, R, -R @ C, w, h)


def _params_from_camera(cam: Camera, T: np.ndarray):
    """Express a camera's image->floor homography in the (l1, l2, alpha, beta, log_scale)
    parametrisation, up to a floor similarity (decompose the normalised homography)."""
    Hif = np.linalg.inv(cam.H_floor())  # image -> floor
    M = Hif @ np.linalg.inv(T)          # normalised image -> floor
    M = M / M[2, 2]
    l1, l2 = M[2, 0], M[2, 1]
    P = np.array([[1, 0, 0], [0, 1, 0], [l1, l2, 1.0]])
    Aff = M @ np.linalg.inv(P)  # = S @ A, upper-left 2x2 = similarity * affine
    B = Aff[:2, :2]
    # B = s * Rot * [[1/beta, -alpha/beta], [0, 1]]: QR-like decomposition
    Q, U = np.linalg.qr(B)
    if U[1, 1] < 0:
        Q[:, 1] *= -1
        U[1, :] *= -1
    if U[0, 0] < 0:
        Q[:, 0] *= -1
        U[0, :] *= -1
    s = U[1, 1]
    if s <= 0:
        return None
    Un = U / s
    beta = 1 / Un[0, 0]
    alpha = -Un[0, 1] * beta
    if not (np.isfinite([l1, l2, alpha, beta]).all() and beta > 0):
        return None
    return np.array([l1, l2, alpha, beta, math.log(s)])


def recovered_centreline(out: dict, step: float = 0.02) -> np.ndarray:
    """Floor-plane centreline from the rectified edges: for every left-edge point, the midpoint to
    the nearest right-edge point; ordered along the rectified image centre path, resampled."""
    L, R = out["left_floor"], out["right_floor"]
    tree = cKDTree(R)
    _, j = tree.query(L)
    mid = 0.5 * (L + R[j])
    path = apply(out["H"], out["path_px"])
    ptree = cKDTree(path)
    _, k = ptree.query(mid)
    order = np.argsort(k + 1e-6 * np.arange(len(k)))
    mid = mid[order]
    kk = k[order]
    # average midpoints per path index bin, then resample by arc length
    bins = np.unique(kk // 5)
    pts = np.array([mid[(kk // 5) == b].mean(0) for b in bins])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    s = np.arange(0, d[-1], step)
    return np.column_stack([np.interp(s, d, pts[:, 0]), np.interp(s, d, pts[:, 1])])


def compare_to_design(cl: np.ndarray, spec, s_range: tuple | None = None) -> dict:
    """Rigidly align the self-calibrated centreline (its own floor frame) to the design's
    centreline (rotation, translation, and a reflection if needed: the self-calibration's frame
    handedness is arbitrary) and report the residual: the agreement between the track-agnostic
    geometry and the known layout, per 0.25 m station."""
    from .trackmodel import quarter_nearest, quarter_point

    s_range = s_range or (spec.s_min, 0.0)
    ref = quarter_point(np.linspace(*s_range, 300), spec.R, 0.0, spec.straight)
    best = None
    for refl in (1, -1):
        P = cl * np.array([1, refl])
        for th0 in np.radians(np.arange(0, 360, 10)):
            def res(q):
                c, s = math.cos(q[0]), math.sin(q[0])
                Q = P @ np.array([[c, s], [-s, c]]) + q[1:3]
                _, _, off = quarter_nearest(Q, spec.R, spec.straight, spec.R)
                return off
            c, s = math.cos(th0), math.sin(th0)
            Q0 = P @ np.array([[c, s], [-s, c]])
            q0 = np.array([th0, *(ref.mean(0) - Q0.mean(0))])
            r0 = res(q0)
            if best is not None and np.mean(np.abs(r0)) > 3 * best[0]:
                continue
            sol = least_squares(res, q0, loss="soft_l1", f_scale=0.01)
            cost = float(np.mean(np.abs(sol.fun)))
            if best is None or cost < best[0]:
                best = (cost, sol.x, refl)
    cost, q, refl = best
    c, s = math.cos(q[0]), math.sin(q[0])
    Q = (cl * np.array([1, refl])) @ np.array([[c, s], [-s, c]]) + q[1:3]
    _, s_d, off = quarter_nearest(Q, spec.R, spec.straight, spec.R)
    rows = []
    for s0 in np.arange(math.ceil(s_d.min() * 4) / 4, s_d.max(), 0.25):
        m = np.abs(s_d - s0) < 0.125
        if m.sum() >= 3:
            rows.append(dict(s=round(float(s0), 2), lateral_dev_m=float(np.median(off[m]))))
    # radius the self-calibrated arc implies (circle fit to the points on the design's arc)
    arc = (s_d > -spec.arc_len + 0.1) & (s_d < -0.05)
    R_fit = None
    if arc.sum() > 10:
        x, y = Q[arc, 0], Q[arc, 1]
        A = np.c_[2 * x, 2 * y, np.ones(arc.sum())]
        cx, cy, k = np.linalg.lstsq(A, x * x + y * y, rcond=None)[0]
        R_fit = float(np.sqrt(k + cx * cx + cy * cy))
    return dict(rms_m=float(np.sqrt(np.mean(off ** 2))), max_abs_m=float(np.max(np.abs(off))),
                reflected=bool(refl < 0), stations=rows, arc_radius_m=R_fit, design_R_m=spec.R,
                s_covered=[float(s_d.min()), float(s_d.max())])
