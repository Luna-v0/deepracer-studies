"""Geometry on top of the network: dense (pixel -> track-plane point) correspondences -> camera.

1. keep label pixels classified road / line / dash (the margin carries no marking, its coordinates
   come from context only), optionally only those with a small predicted Laplace scale b;
2. robust plane homography (OpenCV RANSAC, threshold in reference pixels);
3. focal length from the homography (square pixels, principal point at the image centre:
   realtrack.geometry.focal_from_homography) and the pose (camera_from_homography); a camera below
   the floor (a mirrored solution) is refused;
4. robust least squares on the inliers for f, pose and radial k1 (realtrack's Camera model);
5. quality numbers for the refusal rule.
The output is a realtrack Camera, so everything after realtrack's calibration is unchanged.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import least_squares

from . import synth as S
from realtrack.geometry import Camera, camera_from_homography, focal_from_homography

TRACK_CLASSES = (2, 3, 4)


def correspondences(seg_logits, coord, L, lb: S.Letterbox, classes=TRACK_CLASSES, logb_max=None):
    """seg_logits (5, h, w), coord (3, h, w) = normalised x, y, log b of this layout's head."""
    cls = np.argmax(seg_logits, 0)
    u, v, inside = lb.label_grid_ref()
    m = np.isin(cls, classes) & inside
    if logb_max is not None:
        m &= coord[2] < logb_max
    xy = L.denorm(np.stack([coord[0], coord[1]], -1))
    return u[m], v[m], xy[m], coord[2][m]


def _fail(reason, **kw):
    return dict(ok=False, camera=None, reason=reason, **kw)


def solve(u, v, xy, logb, W, H, thr_px=12.0, min_pts=40, fit_k1=True, max_pts=4000, seed=0):
    n = len(u)
    if n < min_pts:
        return _fail("too few track pixels", n=n)
    rng = np.random.default_rng(seed)
    if n > max_pts:
        k = rng.choice(n, max_pts, replace=False)
        u, v, xy, logb = u[k], v[k], xy[k], logb[k]
    src = np.ascontiguousarray(xy, np.float64)
    dst = np.ascontiguousarray(np.column_stack([u, v]), np.float64)
    method = cv2.RANSAC          # the USAC variants return None in this OpenCV 5.0 build
    Hm, mask = cv2.findHomography(src, dst, method, thr_px, maxIters=10000, confidence=0.9999)
    if Hm is None:
        return _fail("no homography", n=n)
    inl = mask.ravel().astype(bool)
    cx, cy = W / 2.0, H / 2.0
    Lr = max(W, H)
    f, _ = focal_from_homography(Hm, cx, cy)
    f_from_h = f is not None and 0.3 * Lr < f < 4 * Lr
    if not f_from_h:
        f = 0.85 * Lr
    cam0 = camera_from_homography(Hm, f, cx, cy, W, H)
    if cam0.center[2] < 0.1:
        return _fail("camera below the floor (mirrored)", n=n)

    def fit(cam_init, sel):
        P, Q = src[sel], dst[sel]
        p0 = np.r_[cam_init.params(), cam_init.k1]

        def res(p):
            cam = Camera.from_params(p[:7], cx, cy, W, H, k1=(p[7] if fit_k1 else 0.0))
            r = cam.project(P) - Q
            r[~np.isfinite(r)] = 50.0
            C = cam.center
            return np.r_[r.ravel(), max(0.0, 0.1 - C[2]) * 1e3]
        lo = np.r_[np.full(7, -np.inf), -0.5]
        hi = np.r_[np.full(7, np.inf), 0.5]
        x0 = p0 if fit_k1 else p0
        if not fit_k1:
            lo[7], hi[7] = -1e-9, 1e-9
            x0 = p0.copy()
            x0[7] = 0.0
        sol = least_squares(res, x0, loss="soft_l1", f_scale=4.0, x_scale="jac", bounds=(lo, hi), max_nfev=200)
        return Camera.from_params(sol.x[:7], cx, cy, W, H, k1=(sol.x[7] if fit_k1 else 0.0))

    try:
        cam = fit(cam0, inl)
        r = np.linalg.norm(cam.project(src) - dst, axis=1)
        inl2 = np.isfinite(r) & (r < thr_px)
        if inl2.sum() >= min_pts:
            cam = fit(cam, inl2)
            r = np.linalg.norm(cam.project(src) - dst, axis=1)
            inl = np.isfinite(r) & (r < thr_px)
    except Exception as ex:  # noqa: BLE001
        return _fail(f"least squares failed: {ex}", n=n)
    ok_geom = cam.center[2] > 0.2 and 0.3 * Lr < cam.f < 4 * Lr
    P = src[inl]
    ext = float(np.linalg.norm(np.ptp(P, axis=0))) if len(P) else 0.0
    stats = dict(n=int(n), n_inl=int(inl.sum()), inl_frac=float(inl.mean()), res_med_px=float(np.median(r[inl])) if inl.any() else np.inf,
                 extent_m=ext, logb_med=float(np.median(logb)), f_from_h=bool(f_from_h), f=float(cam.f), k1=float(cam.k1),
                 height_m=float(cam.center[2]))
    return dict(ok=bool(ok_geom), camera=cam, reason="" if ok_geom else "implausible camera", **stats)


def accept(st: dict, rule: dict) -> bool:
    """Refusal rule (thresholds fixed on synthetic validation frames, see evaluate.py)."""
    if not st.get("ok"):
        return False
    return (st["n_inl"] >= rule["min_inl"] and st["inl_frac"] >= rule["min_frac"]
            and st["res_med_px"] <= rule["max_res"] and st["extent_m"] >= rule["min_extent"])


DEFAULT_RULE = dict(min_inl=150, min_frac=0.5, max_res=6.0, min_extent=1.0)
