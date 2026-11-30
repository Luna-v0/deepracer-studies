"""Registration of one video's camera to the DESIGN of the lab track (trackmodel.py).

Primary path, per video, no clicks: model-based registration. The design's white lines (centres
at d = -+0.35 m) and its yellow dash pattern (8 dashes per quarter, centres every 0.386 m from the
U-bend apex) are projected through a pinhole camera (focal length f, pose R|t; square pixels,
principal point at the image centre) and fitted, with a robust (soft-L1) loss so that small
as-built deviations of the hand-laid print do not bias the projection, to:
  * the skeletons of the detected white lines (each pixel to the nearer design line), and
  * the detected dash centroids (each to the nearest design dash centre: this pins the
    along-track position, which the lines of a straight cannot).
The coarse initialisation uses the one long straight visible in every placement: the vanishing
point of its two edge lines, a grid over the focal length / roll about the straight / position
of the straight-arc joint, the camera height following from the 0.70 m line spacing.
Then `ecc.py` refines the homography by direct image registration against a rendered top-down
template of the design, and the two are compared.

Fallbacks (both kept, both used as cross-checks): `selfcal.py` (track-agnostic constant-width
self-calibration) and `realtrack pick` (clicked labelled lines and/or tape crosses at measured
floor spots).
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import os
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import least_squares

from . import features as feat
from .geometry import (Camera, camera_from_homography, fit_line_tls, focal_from_homography,
                       homography_dlt)
from .trackmodel import TrackSpec, quarter_nearest, quarter_point

REF_WIDTH = 1920  # calibrations are solved and stored at this image width (the LONG side, see ref_width)


def ref_width(w: int, h: int) -> int:
    """Width a background of size (w, h) is registered at: the long side is REF_WIDTH, so a portrait
    clip (the 2026-10-17 15:00-15:09 videos) has the same pixel scale as a landscape one (every
    kernel and threshold here is tuned per 1920-px landscape width)."""
    return REF_WIDTH if w >= h else int(round(REF_WIDTH * w / h))


# --------------------------------------------------------------------------------------
# Calibration record
# --------------------------------------------------------------------------------------


@dataclass
class Calibration:
    placement_id: str
    camera: Camera
    spec: TrackSpec
    method: str
    ref_image: str = ""            # background PNG this was solved on (relative to the json)
    source_video: str = ""
    created: str = ""
    residuals: dict = field(default_factory=dict)
    validation: dict = field(default_factory=dict)
    monitor_quad: list | None = None  # 4 image points (ref width) of the side monitor's screen
    notes: list = field(default_factory=list)

    def camera_for(self, width: int, height: int) -> Camera:
        s = width / self.camera.width
        if abs(height / self.camera.height - s) > 0.01:
            raise ValueError(f"aspect ratio differs from the calibration ({width}x{height} vs "
                             f"{self.camera.width}x{self.camera.height})")
        return self.camera.scaled(s)

    def to_dict(self) -> dict:
        return dict(placement_id=self.placement_id, method=self.method, created=self.created,
                    source_video=self.source_video, ref_image=self.ref_image,
                    camera=self.camera.to_dict(), track=self.spec.to_dict(), residuals=self.residuals,
                    validation=self.validation, monitor_quad=self.monitor_quad, notes=self.notes)

    def save(self, calib_dir: str) -> str:
        os.makedirs(calib_dir, exist_ok=True)
        path = os.path.join(calib_dir, f"{self.placement_id}.json")
        with open(path, "w") as f:
            json.dump(_jsonable(self.to_dict()), f, indent=2)
        return path

    @classmethod
    def load(cls, path: str) -> "Calibration":
        with open(path) as f:
            d = json.load(f)
        return cls(d["placement_id"], Camera.from_dict(d["camera"]), TrackSpec.from_dict(d["track"]),
                   d.get("method", ""), d.get("ref_image", ""), d.get("source_video", ""),
                   d.get("created", ""), d.get("residuals", {}), d.get("validation", {}),
                   d.get("monitor_quad"), d.get("notes", []))


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def load_all(calib_dir: str) -> list[Calibration]:
    out = []
    if not os.path.isdir(calib_dir):
        return out
    for fn in sorted(os.listdir(calib_dir)):
        if fn.endswith(".json") and not fn.endswith(".clicks.json"):
            try:
                out.append(Calibration.load(os.path.join(calib_dir, fn)))
            except (KeyError, json.JSONDecodeError):
                continue
    return out


# --------------------------------------------------------------------------------------
# Model residuals
# --------------------------------------------------------------------------------------


# Parameter vector of `refine`: [f, rvec(3), tvec(3), R, k1, k2, dcx, dcy]. The last four are fixed
# at the initial camera's values unless asked for (fit_k1 / fit_k2 / free_pp); dcx, dcy are offsets (px)
# from the initial camera's principal point.
PARAM_NAMES = ["f", "rx", "ry", "rz", "tx", "ty", "tz", "R", "k1", "k2", "dcx", "dcy"]
K_BOUND = 0.5            # |k1|, |k2| limit (a phone lens that was NOT corrected is ~0.05-0.3)
PP_BOUND_FRAC = 0.05     # principal point within 5 % of the width / height of the initial camera's (a phone: < 2 %)


def _unpack(p, cx, cy, w, h):
    cam = Camera.from_params(p[:7], cx + (p[10] if len(p) > 10 else 0.0), cy + (p[11] if len(p) > 11 else 0.0),
                             w, h, k1=(p[8] if len(p) > 8 else 0.0), k2=(p[9] if len(p) > 9 else 0.0))
    return cam, float(p[7])


def _distortion_monotonic(cam: Camera) -> bool:
    """r -> r (1 + k1 r^2 + k2 r^4) is increasing up to the image corner (with 20 % margin): the
    distorted-to-ideal mapping is then one-to-one over the image."""
    if not cam.has_distortion:
        return True
    rmax = 1.2 * math.hypot(cam.width / 2, cam.height / 2) / cam.f
    r = np.linspace(0.0, rmax, 60)
    return bool(np.all(1 + 3 * cam.k1 * r ** 2 + 5 * cam.k2 * r ** 4 > 0.05))


def _line_points(cam: Camera, X: np.ndarray, r: float, spec: TrackSpec, R: float):
    near, _, _ = quarter_nearest(X, r, spec.straight, R)
    return cam.project(near)


def model_residuals(cam: Camera, R: float, spec: TrackSpec, border_px: np.ndarray | None,
                    dash_px: np.ndarray | None, labelled: dict | None = None, w_dash: float = 3.0,
                    edge_set: tuple = ("inner", "outer"), dash_pattern: bool = True):
    """Image-space residuals (px) of detected features against the projected design.
    border_px: white-line skeleton pixels, each matched to the nearer design line.
    dash_px:   dash centroids; with dash_pattern each goes to the nearest DESIGN dash centre
               (fixes the along-track position), else to the centreline.
    labelled:  clicked points {"outer"|"inner"|"centre": (N,2)}."""
    e = spec.e
    radius = {"inner": R - e, "outer": R + e, "centre": R}
    res = []

    def _res_to(px, key):
        X = cam.backproject(px)
        ok = np.all(np.isfinite(X), axis=1)
        rr = np.full((len(px), 2), 50.0)
        if ok.any():
            r = _line_points(cam, X[ok], radius[key], spec, R) - px[ok]
            r[~np.all(np.isfinite(r), axis=1)] = 50.0
            rr[ok] = r
        return rr

    if border_px is not None and len(border_px):
        cand = np.stack([_res_to(border_px, k) for k in edge_set])
        k = np.argmin((cand ** 2).sum(2), axis=0)
        res.append(cand[k, np.arange(cand.shape[1])].ravel())
    if dash_px is not None and len(dash_px):
        if dash_pattern:
            X = cam.backproject(dash_px)
            ok = np.all(np.isfinite(X), axis=1)
            rr = np.full((len(dash_px), 2), 50.0)
            if ok.any():
                _, s_, _ = quarter_nearest(X[ok], R, spec.straight, R)
                centres = spec.dash_centres_s() * (R / spec.R)
                sk = centres[np.argmin(np.abs(s_[:, None] - centres[None, :]), axis=1)]
                r = cam.project(quarter_point(sk, R, 0.0, spec.straight)) - dash_px[ok]
                r[~np.all(np.isfinite(r), axis=1)] = 50.0
                rr[ok] = r
            res.append(w_dash * rr.ravel())
        else:
            res.append(w_dash * _res_to(dash_px, "centre").ravel())
    if labelled:
        for key, pts in labelled.items():
            pts = np.asarray(pts, float).reshape(-1, 2)
            if len(pts):
                res.append(3.0 * _res_to(pts, key).ravel())
    return np.concatenate(res) if res else np.zeros(0)


def refine(cam0: Camera, R0: float, spec: TrackSpec, border_px=None, dash_px=None, labelled=None,
           fix_f: float | None = None, fix_R: bool = True, f_scale_px: float = 3.0, max_border: int = 4000,
           seed: int = 0, measured_points: list | None = None, edge_set: tuple = ("inner", "outer"),
           dash_pattern: bool = True, fit_k1: bool = False, fit_k2: bool = False, free_pp: bool = False,
           _pp_anchor: tuple | None = None):
    """Robust least squares on the camera (f, rvec, tvec) and optionally the radius R.
    fix_R=True registers to the design (R = spec.R); fix_R=False also fits R (as-built check).
    OPTIONAL extras (all off by default = the pinhole fit, unchanged): fit_k1 / fit_k2 fit the radial
    distortion coefficients (started at cam0's, normally 0), free_pp fits the principal point
    (started at cam0's). Without them cam0's k1, k2 and principal point are kept as they are."""
    if fit_k2 and fit_k1 and not cam0.k2 and not cam0.k1:
        # staged: k1 alone first (k1 and k2 together from zero can stall in a bad minimum)
        _pp_anchor = (cam0.cx, cam0.cy)
        cam0, R0, _ = refine(cam0, R0, spec, border_px, dash_px, labelled, fix_f, fix_R, f_scale_px, max_border,
                             seed, measured_points, edge_set, dash_pattern, fit_k1=True, fit_k2=False,
                             free_pp=free_pp)
    rng = np.random.default_rng(seed)
    bp = border_px
    if bp is not None and len(bp) > max_border:
        bp = bp[rng.choice(len(bp), max_border, replace=False)]
    cx, cy, w, h = cam0.cx, cam0.cy, cam0.width, cam0.height
    p0 = np.concatenate([cam0.params(), [R0, cam0.k1, cam0.k2, 0.0, 0.0]])
    free = np.ones(12, bool)
    free[8:] = [fit_k1, fit_k2, free_pp, free_pp]
    if fit_k2 and not fit_k1:
        raise ValueError("fit_k2 needs fit_k1")
    if fix_f is not None:
        p0[0] = fix_f
        free[0] = False
    if fix_R:
        p0[7] = spec.R
        free[7] = False
    else:
        dash_pattern = False  # the design dash spacing assumes the design R; use d = 0 only
    mp = measured_points or []

    def full(q):
        p = p0.copy()
        p[free] = q
        return p

    def fun(q):
        cam, R = _unpack(full(q), cx, cy, w, h)
        r = model_residuals(cam, R, spec, bp, dash_px, labelled, edge_set=edge_set, dash_pattern=dash_pattern)
        if mp:
            # tape crosses at measured floor spots, in the design frame
            W = np.array([m["world"] for m in mp], float)
            P = np.array([m["px"] for m in mp], float)
            rp = cam.project(W) - P
            rp[~np.isfinite(rp)] = 50.0
            r = np.concatenate([r, 5.0 * rp.ravel()])
        C = cam.center
        pen = [max(0.0, 0.2 - C[2]) * 1e3, max(0.0, 0.3 - R) * 1e3]
        if free[8:].any():
            pen.append(0.0 if _distortion_monotonic(cam) else 1e3)
        return np.concatenate([r, pen])

    lo = np.full(12, -np.inf)
    hi = np.full(12, np.inf)
    lo[8:10], hi[8:10] = -K_BOUND, K_BOUND
    ax, ay = (_pp_anchor[0] - cx, _pp_anchor[1] - cy) if _pp_anchor else (0.0, 0.0)  # bound about the ORIGINAL pp
    lo[10], hi[10] = ax - PP_BOUND_FRAC * w, ax + PP_BOUND_FRAC * w
    lo[11], hi[11] = ay - PP_BOUND_FRAC * h, ay + PP_BOUND_FRAC * h
    x0 = p0[free]
    kw = {}
    if free[8:].any():  # bounds only when the extras are fitted (the default call is the old one)
        kw["bounds"] = (lo[free], hi[free])
        x0 = np.clip(x0, lo[free] + 1e-9, hi[free] - 1e-9)
    sol = least_squares(fun, x0, loss="soft_l1", f_scale=f_scale_px, x_scale="jac", max_nfev=400, **kw)
    cam, R = _unpack(full(sol.x), cx, cy, w, h)
    info = dict(cost=float(sol.cost), nfev=int(sol.nfev), success=bool(sol.success),
                free=[n for n, f in zip(PARAM_NAMES, free) if f])
    if free[8:].any():
        info["distortion"] = dict(k1=float(cam.k1), k2=float(cam.k2), cx=float(cam.cx), cy=float(cam.cy))
    try:
        J = sol.jac
        s2 = float(np.median(np.abs(sol.fun)) / 0.6745) ** 2
        JTJ = J.T @ J
        cov = np.linalg.pinv(JTJ) * s2
        sv = np.linalg.svd(J, compute_uv=False)
        info["param_sd"] = dict(zip(info["free"], [float(v) for v in np.sqrt(np.clip(np.diag(cov), 0, None))]))
        info["cond"] = float(sv[0] / max(sv[-1], 1e-15))
    except Exception as ex:  # noqa: BLE001
        info["param_sd_error"] = str(ex)
    return cam, R, info


def inlier_border(cam: Camera, R: float, spec: TrackSpec, border_px: np.ndarray, gate_px: float = 6.0) -> np.ndarray:
    """Border pixels within `gate_px` of the projected design under `cam` (the rest are not white
    lines of the tile: wall, monitor, glare). Used to fit the optional lens model on clean data: a
    free k1 would otherwise bend to the outliers (video 20261017_121318: 17 % of the pixels)."""
    if border_px is None or not len(border_px):
        return border_px
    r = model_residuals(cam, R, spec, border_px, None).reshape(-1, 2)
    return border_px[np.linalg.norm(r, axis=1) < gate_px]


def residual_stats(cam: Camera, R: float, spec: TrackSpec, F: feat.TrackFeatures) -> dict:
    rb = model_residuals(cam, R, spec, F.border_px, None).reshape(-1, 2)
    nb = np.linalg.norm(rb, axis=1)
    rd = model_residuals(cam, R, spec, None, F.dash_centroids, w_dash=1.0).reshape(-1, 2)
    nd = np.linalg.norm(rd, axis=1)
    return dict(
        border_px_n=int(len(nb)),
        border_median_px=float(np.median(nb)) if len(nb) else None,
        border_p90_px=float(np.percentile(nb, 90)) if len(nb) else None,
        border_inlier_frac_3px=float(np.mean(nb < 3)) if len(nb) else None,
        dash_n=int(len(nd)),
        dash_median_px=float(np.median(nd)) if len(nd) else None,
        dash_max_px=float(np.max(nd)) if len(nd) else None,
        dash_inliers_4px=int(np.sum(nd < 4.0)),
        road_iou=road_iou(cam, R, spec, F),
    )


def road_iou(cam: Camera, R: float, spec: TrackSpec, F: feat.TrackFeatures) -> float:
    """IoU of the projected design asphalt with the segmented road mask (inside the image)."""
    h, w = F.shape
    m = np.zeros((h, w), np.uint8)
    s = np.linspace(spec.s_min, 0.0, 300)
    poly = np.vstack([quarter_point(s, R, spec.road / 2, spec.straight),
                      quarter_point(s[::-1], R, -spec.road / 2, spec.straight)])
    px = cam.project(poly)
    if not np.isfinite(px).all():
        return float("nan")
    cv2.fillPoly(m, [np.clip(px, -10 * w, 10 * w).astype(np.int32)], 255)
    road = F.road > 0
    mm = m > 0
    union = (road | mm).sum()
    return float((road & mm).sum() / union) if union else float("nan")


# --------------------------------------------------------------------------------------
# Coarse initialisation from the straight's two edge lines
# --------------------------------------------------------------------------------------


def ransac_lines(px: np.ndarray, n_lines: int = 8, tol: float = 1.5, min_span: float = 140.0,
                 max_gap: float = 45.0, iters: int = 1500, seed: int = 0) -> list[dict]:
    """Sequential RANSAC for long straight runs of (skeleton) border pixels."""
    rng = np.random.default_rng(seed)
    rem = px.copy()
    out = []
    for _ in range(n_lines * 3):
        if len(out) >= n_lines or len(rem) < 50:
            break
        best = None
        for _ in range(iters):
            i, j = rng.integers(0, len(rem), 2)
            p, q = rem[i], rem[j]
            v = q - p
            L = math.hypot(*v)
            if L < min_span / 3:
                continue
            nrm = np.array([-v[1], v[0]]) / L
            inl = np.abs((rem - p) @ nrm) < tol
            c = int(inl.sum())
            if best is None or c > best[0]:
                best = (c, inl)
        if best is None:
            break
        ln = fit_line_tls(rem[best[1]])
        inl = np.abs(rem @ ln[:2] + ln[2]) < tol * 1.6
        P = rem[inl]
        direction = np.array([-ln[1], ln[0]])
        tpos = P @ direction
        order = np.argsort(tpos)
        ts = tpos[order]
        cuts = np.where(np.diff(ts) > max_gap)[0]
        starts, ends = np.r_[0, cuts + 1], np.r_[cuts, len(ts) - 1]
        k = int(np.argmax(ts[ends] - ts[starts]))
        run = order[starts[k]:ends[k] + 1]
        span = ts[ends[k]] - ts[starts[k]]
        rem = rem[~inl]
        if span < min_span:
            continue
        Pr = P[run]
        ln = fit_line_tls(Pr)
        rms = float(np.sqrt(np.mean((Pr @ ln[:2] + ln[2]) ** 2)))
        out.append(dict(line=ln, pts=Pr, span=float(span), rms=rms,
                        p0=Pr[np.argmin(Pr @ direction)], p1=Pr[np.argmax(Pr @ direction)]))
    return out


def _pair_score(L1, L2, dashes, dash_axes):
    """Plausibility that L1, L2 are the two edge lines of one straight (dashes between them,
    parallel to them, overlapping spans)."""
    d1 = np.array([-L1["line"][1], L1["line"][0]])
    d2 = np.array([-L2["line"][1], L2["line"][0]])
    ang = math.degrees(math.acos(min(1.0, abs(float(d1 @ d2)))))
    if ang > 35:
        return None
    m1, m2 = (L1["p0"] + L1["p1"]) / 2, (L2["p0"] + L2["p1"]) / 2
    sep = abs(float(m2 @ L1["line"][:2] + L1["line"][2]))
    if sep < 40 or sep > 900:
        return None
    dm = d1 if d1 @ d2 > 0 else -d1
    a0, a1 = sorted([L1["p0"] @ dm, L1["p1"] @ dm])
    b0, b1 = sorted([L2["p0"] @ dm, L2["p1"] @ dm])
    overlap = min(a1, b1) - max(a0, b0)
    if overlap < 0.3 * min(a1 - a0, b1 - b0):
        return None
    n_dash = 0
    side1 = np.sign(m2 @ L1["line"][:2] + L1["line"][2])
    side2 = np.sign(m1 @ L2["line"][:2] + L2["line"][2])
    for c, ax in zip(dashes, dash_axes):
        between = (np.sign(c @ L1["line"][:2] + L1["line"][2]) == side1) and \
                  (np.sign(c @ L2["line"][:2] + L2["line"][2]) == side2)
        if between and abs(float(ax @ dm)) > math.cos(math.radians(20)):
            if min(a0, b0) - 30 <= c @ dm <= max(a1, b1) + 30:
                n_dash += 1
    if n_dash < 1:
        return None
    return dict(ang=ang, sep=sep, overlap=overlap, n_dash=n_dash, score=n_dash * 1000 + overlap)


def find_straight_pairs(lines, F: feat.TrackFeatures):
    cand = []
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            sc = _pair_score(lines[i], lines[j], F.dash_centroids, F.dash_axes)
            if sc:
                cand.append((i, j, sc))
    cand.sort(key=lambda c: -c[2]["score"])
    chosen, used = [], set()
    for i, j, sc in cand:
        if i in used or j in used:
            continue
        chosen.append((i, j, sc))
        used |= {i, j}
    return chosen


def _init_cost(cam: Camera, R: float, spec: TrackSpec, border_sub: np.ndarray, dash: np.ndarray) -> float:
    e = spec.e
    X = cam.backproject(border_sub)
    X = X[np.all(np.isfinite(X), axis=1)]
    if len(X) < 0.5 * len(border_sub):
        return 1.0
    _, _, oi = quarter_nearest(X, R - e, spec.straight, R)
    _, _, oo = quarter_nearest(X, R + e, spec.straight, R)
    c = float(np.mean(np.minimum(np.minimum(np.abs(oi + e), np.abs(oo - e)), 0.05)))
    if len(dash):
        Xd = cam.backproject(dash)
        Xd = Xd[np.all(np.isfinite(Xd), axis=1)]
        if len(Xd):
            _, sd, od = quarter_nearest(Xd, R, spec.straight, R)
            centres = spec.dash_centres_s()
            ds = np.min(np.abs(sd[:, None] - centres[None, :]), axis=1)
            c += float(np.mean(np.minimum(np.abs(od), 0.05))) + 0.5 * float(np.mean(np.minimum(ds, 0.1)))
    return c


def init_straight(pair, lines, spec: TrackSpec, F: feat.TrackFeatures, w: int, h: int, f_values):
    """Coarse camera candidates from the straight's two edge lines (design frame: the straight runs
    along +x at y = R, lines at y = R -+ e, the joint with the arc at x = 0)."""
    e, R = spec.e, spec.R
    cx, cy = w / 2, h / 2
    vp = np.cross(lines[pair[0]]["line"], lines[pair[1]]["line"])
    sub = F.border_px[:: max(1, len(F.border_px) // 1500)]
    dash = F.dash_centroids
    out = []
    for f in f_values:
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
        a0 = np.linalg.inv(K) @ vp
        a0 /= np.linalg.norm(a0)
        for sgn in (1, -1):
            xw = sgn * a0                              # world +x (along the straight) in camera coords
            tmp = np.array([0, 0, 1.0]) if abs(xw[2]) < 0.9 else np.array([1.0, 0, 0])
            b1 = np.cross(xw, tmp)
            b1 /= np.linalg.norm(b1)
            b2 = np.cross(xw, b1)
            for psi in np.radians(np.arange(0, 360, 4)):
                zw = math.cos(psi) * b1 + math.sin(psi) * b2   # world up
                if zw[2] > -0.15:
                    continue
                yw = np.cross(zw, xw)
                Rwc = np.column_stack([xw, yw, zw])
                cam_u = Camera(f, cx, cy, Rwc, -Rwc @ np.array([0, 0, 1.0]), w, h)
                P1 = cam_u.backproject(lines[pair[0]]["pts"][::10])
                P2 = cam_u.backproject(lines[pair[1]]["pts"][::10])
                if not (np.isfinite(P1).all() and np.isfinite(P2).all()):
                    continue
                y1, y2 = float(np.median(P1[:, 1])), float(np.median(P2[:, 1]))
                if abs(y1 - y2) < 1e-6:
                    continue
                Hc = 2 * e / abs(y1 - y2)
                Cy = R + e - max(y1, y2) * Hc        # the outer line (away from C) has the larger y
                xs = np.r_[P1[:, 0], P2[:, 0]] * Hc
                for x_joint in np.linspace(xs.min() - 2.0, xs.max(), 26):
                    C = np.array([-x_joint, Cy, Hc])
                    cam = Camera(f, cx, cy, Rwc, -Rwc @ C, w, h)
                    out.append(dict(cam=cam, R=R, init_cost=_init_cost(cam, R, spec, sub, dash), f0=f))
    out.sort(key=lambda c: c["init_cost"])
    keep = []
    for c in out:
        if all(np.linalg.norm(c["cam"].center - k["cam"].center) > 0.15 or abs(c["f0"] - k["f0"]) > 1 for k in keep):
            keep.append(c)
        if len(keep) >= 6:
            break
    return keep


def _fits_well(st: dict) -> bool:
    """The 'good' registration thresholds (pipeline.QUALITY_GOOD without the road IoU)."""
    return bool((st.get("border_median_px") or 99) <= 1.5 and (st.get("border_inlier_frac_3px") or 0) >= 0.70
                and st.get("dash_inliers_4px", 0) >= 3)


def register(bg: np.ndarray, spec: TrackSpec | None = None, init_cams: list | None = None,
             f_hint: float | None = None, log=print, fit_opts: dict | None = None):
    """Register a background image to the design. `init_cams` (e.g. the calibrations of known
    placements, scaled to REF_WIDTH) are tried first; the coarse straight-line search runs when
    none of them fits. Returns (camera, features, stats, extra).
    `fit_opts` (OPTIONAL, default None = unchanged): {"fit_k1": .., "fit_k2": .., "free_pp": ..}.
    The pinhole registration above is done first; then one more `refine` with those extras starts
    from it. The extended camera replaces it when it is valid (camera above the floor, f in range,
    invertible distortion) and does not fit worse; `extra["distortion"]` records the pinhole fit,
    the extended fit and which one was kept."""
    spec = spec or TrackSpec()
    rw = ref_width(bg.shape[1], bg.shape[0])
    if bg.shape[1] != rw:
        bg = cv2.resize(bg, (rw, int(round(bg.shape[0] * rw / bg.shape[1]))), interpolation=cv2.INTER_AREA)
    h, w = bg.shape[:2]
    F = feat.extract(bg)
    tried = []
    best = None

    def consider(cam0, mode, init_cost=None):
        nonlocal best
        try:
            cam, R, info = refine(cam0, spec.R, spec, F.border_px, F.dash_centroids)
        except Exception as ex:  # noqa: BLE001
            tried.append(dict(mode=mode, error=str(ex)))
            return None
        st = residual_stats(cam, R, spec, F)
        ok = cam.center[2] > 0.3 and 0.3 * w < cam.f < 4 * w
        score = (st["border_median_px"] or 99) + 0.5 * (st["dash_median_px"] or 99) + (0 if ok else 1e3)
        tried.append(dict(mode=mode, init_cost=init_cost, f=cam.f, score=score,
                          border_median_px=st["border_median_px"], dash_median_px=st["dash_median_px"],
                          border_inlier_frac_3px=st["border_inlier_frac_3px"]))
        if best is None or score < best[0]:
            best = (score, cam, info, st, mode)
        return score

    for i, c in enumerate(init_cams or []):
        consider(c, f"init from known placement #{i}")
        # the init itself, unrefined: when the robust refine slides into a worse minimum (seen on the
        # 2026-10-17 15:03 portrait clip: the camera rose to 2.8 m) and the placement's camera
        # still fits this video well, the placement's camera is kept
        st0 = residual_stats(c, spec.R, spec, F)
        tried.append(dict(mode=f"known placement #{i} unrefined", f=c.f, border_median_px=st0["border_median_px"],
                          dash_median_px=st0["dash_median_px"], border_inlier_frac_3px=st0["border_inlier_frac_3px"]))
        if _fits_well(st0) and not (best is not None and _fits_well(best[3])):
            score0 = (st0["border_median_px"] or 99) + 0.5 * (st0["dash_median_px"] or 99)
            best = (score0, c, dict(note="unrefined init"), st0, f"known placement #{i} (unrefined)")
    # an init from a placement of another orientation (e.g. a portrait clip) projects the design
    # outside the image: no residuals (None), so it is not "good"
    good = (best is not None and (best[3]["border_median_px"] or 99.0) < 2.0
            and (best[3]["border_inlier_frac_3px"] or 0.0) > 0.6)
    n_lines = n_pairs = 0
    if not good:
        lines = ransac_lines(F.border_px)
        pairs = find_straight_pairs(lines, F)
        n_lines, n_pairs = len(lines), len(pairs)
        log(f"[register] {len(F.border_px)} line px, {len(F.dash_centroids)} dashes, {n_lines} lines, "
            f"{n_pairs} straight pair(s)")
        if pairs:
            pairs.sort(key=lambda p: -(lines[p[0]]["span"] + lines[p[1]]["span"]))
            f_values = [f_hint] if f_hint else list(np.linspace(0.55, 1.5, 12) * w)
            for c in init_straight(pairs[0][:2], lines, spec, F, w, h, f_values):
                consider(c["cam"], "coarse straight-line search", c["init_cost"])
    if best is None:
        raise RuntimeError("registration failed: no straight edge-line pair and no usable placement init")
    score, cam, info, st, mode = best
    extra = dict(mode=mode, fit=info, candidates=tried, n_lines=n_lines, n_pairs=n_pairs)
    if fit_opts and any(fit_opts.get(k) for k in ("fit_k1", "fit_k2", "free_pp")):
        try:
            cam_x, _, info_x = refine(cam, spec.R, spec, inlier_border(cam, spec.R, spec, F.border_px),
                                      F.dash_centroids, **fit_opts)
            st_x = residual_stats(cam_x, spec.R, spec, F)
            ok = (cam_x.center[2] > 0.3 and 0.3 * w < cam_x.f < 4 * w and _distortion_monotonic(cam_x)
                  and (st_x["border_median_px"] or 99) <= (st["border_median_px"] or 99) + 0.05)
            extra["distortion"] = dict(
                opts=dict(fit_opts), kept=bool(ok), pinhole=dict(camera=cam.to_dict(), residuals=st),
                extended=dict(camera=cam_x.to_dict(), residuals=st_x, fit=info_x))
            if ok:
                cam, st, extra["fit"] = cam_x, st_x, info_x
                extra["mode"] = mode + " + " + "/".join(n for n in info_x["free"] if n in ("k1", "k2", "dcx", "dcy"))
        except Exception as ex:  # noqa: BLE001
            extra["distortion"] = dict(opts=dict(fit_opts), kept=False, error=str(ex))
    return cam, F, st, extra


# --------------------------------------------------------------------------------------
# MANUAL fallback: labelled clicks and tape crosses
# --------------------------------------------------------------------------------------

CLICK_LABELS = ("straight_outer", "straight_inner", "arc_outer", "arc_inner", "dash")


def solve_clicks(clicks: dict, spec: TrackSpec | None = None, init_cam: Camera | None = None,
                 f_hint: float | None = None):
    """Solve a camera from `realtrack pick` output: labelled points on the design's white lines /
    dash centres and/or tape crosses at measured floor spots ("measured_points": [{"px": [u, v],
    "world": [x, y]}] in the design frame, metres). >= 4 tape crosses give a direct homography;
    labelled lines alone need an init (a known placement or the coarse search)."""
    spec = spec or TrackSpec()
    w, h = int(clicks["width"]), int(clicks["height"])
    L = {k: np.asarray(clicks.get("labels", {}).get(k, []), float).reshape(-1, 2) for k in CLICK_LABELS}
    mp = clicks.get("measured_points", [])
    cx, cy = w / 2, h / 2
    cam0 = init_cam
    if len(mp) >= 4:
        W = np.array([m["world"] for m in mp], float)
        P = np.array([m["px"] for m in mp], float)
        H = homography_dlt(W, P)
        f, _ = focal_from_homography(H, cx, cy)
        cam0 = camera_from_homography(H, f or f_hint or 0.8 * w, cx, cy, w, h)
    lab = dict(outer=np.vstack([L["straight_outer"], L["arc_outer"]]),
               inner=np.vstack([L["straight_inner"], L["arc_inner"]]), centre=L["dash"])
    if cam0 is None and len(L["straight_outer"]) >= 2 and len(L["straight_inner"]) >= 2:
        # the same coarse search as the automatic path, seeded by the clicked straight lines
        lines = [dict(line=fit_line_tls(L[k]), pts=L[k]) for k in ("straight_outer", "straight_inner")]
        allp = np.vstack([L[k] for k in CLICK_LABELS if k != "dash" and len(L[k])])
        Fc = feat.TrackFeatures(np.zeros((h, w), np.uint8), allp, np.zeros((h, w), np.uint8), L["dash"],
                                np.zeros_like(L["dash"]), [], (h, w))
        best = None
        for c in init_straight((0, 1), lines, spec, Fc, w, h, list(np.linspace(0.55, 1.5, 12) * w)):
            camc, _, infoc = refine(c["cam"], spec.R, spec, None, None, lab, measured_points=mp)
            r = model_residuals(camc, spec.R, spec, None, None, lab)
            sc = float(np.median(np.abs(r)))
            if best is None or sc < best[0]:
                best = (sc, camc)
        cam0 = best[1] if best else None
    if cam0 is None:
        raise ValueError("clicks: need >= 2 clicks on each straight edge line, or >= 4 tape crosses, or an initial camera")
    cam, R, info = refine(cam0, spec.R, spec, None, None, lab, measured_points=mp)
    return cam, info


# --------------------------------------------------------------------------------------
# Validation and the as-built deviation map
# --------------------------------------------------------------------------------------


def classify_border(cam: Camera, R: float, spec: TrackSpec, px: np.ndarray):
    X = cam.backproject(px)
    ok = np.all(np.isfinite(X), axis=1)
    s = np.full(len(X), np.nan)
    d = np.full(len(X), np.nan)
    _, s[ok], d[ok] = quarter_nearest(X[ok], R, spec.straight, R)
    return X, s, d, np.where(d > 0, "inner", "outer")


def validate(cam: Camera, R: float, spec: TrackSpec, F: feat.TrackFeatures, holdout_refit: bool = True,
             fit_opts: dict | None = None) -> dict:
    """Calibration tests measured from the DETECTED features in metric space.
    1. lane width per station, near vs far: white-line centre to centre (design 0.70 m) and the
       outer edges from the thick line mask (design 0.74 m); beside it what the 2026-10-17
       tracker's single global scale would read at the same station;
    2. straightness of the straight's edge lines after rectification (rms, mm);
    3. hold-out: refit WITHOUT the inner line; where does the inner line land? (design d = +0.35);
    4. as-built deviation map: per station, each line's lateral offset from its design position,
       and each dash's along-track offset from its design centre (the print is hand-laid).
    `fit_opts` (default None): the extras (fit_k1 / fit_k2 / free_pp) the hold-out refit also fits.
    """
    e = spec.e
    X, s, d, side = classify_border(cam, R, spec, F.border_px)
    ok = np.isfinite(s) & (np.abs(np.abs(d) - e) < 0.07)
    C = cam.center
    dist_cam = np.linalg.norm(X - C[None, :2], axis=1)
    ys, xs = np.nonzero(F.border_mask)
    thick = np.column_stack([xs, ys]).astype(float)[:: max(1, len(xs) // 60000)]
    Xt, st, dt, sidet = classify_border(cam, R, spec, thick)
    okt = np.isfinite(st) & (np.abs(np.abs(dt) - e) < 0.07)
    a = spec.arc_len
    rows = []
    if ok.sum() > 10:
        s_lo, s_hi = np.nanpercentile(s[ok], 1), np.nanpercentile(s[ok], 99)
        for s0 in np.arange(math.ceil(s_lo * 10) / 10, s_hi, 0.10):
            sel = ok & (np.abs(s - s0) < 0.03)
            din, dout = d[sel & (side == "inner")], d[sel & (side == "outer")]
            if len(din) < 3 or len(dout) < 3:
                continue
            selt = okt & (np.abs(st - s0) < 0.03)
            tin, tout = dt[selt & (sidet == "inner")], dt[selt & (sidet == "outer")]
            edges = (np.percentile(tin, 98) - np.percentile(tout, 2)) if len(tin) > 5 and len(tout) > 5 else float("nan")
            pin = cam.project(quarter_point([s0], R, float(np.median(din)), spec.straight))[0]
            pout = cam.project(quarter_point([s0], R, float(np.median(dout)), spec.straight))[0]
            rows.append(dict(s=round(float(s0), 2), part="straight" if s0 < -a else "arc",
                             dist_to_camera_m=float(np.median(dist_cam[sel])),
                             line_centres_m=float(np.median(din) - np.median(dout)),
                             inner_dev_m=float(np.median(din) - e), outer_dev_m=float(np.median(dout) + e),
                             width_outer_edges_m=float(edges), image_px=float(np.linalg.norm(pin - pout))))
    out = dict(width_table=rows)
    if rows:
        px = np.array([r["image_px"] for r in rows])
        old_scale = 2 * e / np.median(px)
        for r in rows:
            r["old_global_scale_m"] = float(r["image_px"] * old_scale)
        wc = np.array([r["line_centres_m"] for r in rows])
        wo = np.array([r["old_global_scale_m"] for r in rows])
        we = np.array([r["width_outer_edges_m"] for r in rows])
        dv = np.array([r["dist_to_camera_m"] for r in rows])
        near, far = dv <= np.median(dv), dv > np.median(dv)
        out["width_summary"] = dict(
            design_line_centres_m=2 * e, line_centres_mean_m=float(wc.mean()), line_centres_sd_m=float(wc.std()),
            line_centres_min_m=float(wc.min()), line_centres_max_m=float(wc.max()),
            line_centres_near_m=float(wc[near].mean()), line_centres_far_m=float(wc[far].mean()),
            design_outer_edges_m=2 * spec.half_width, outer_edges_mean_m=float(np.nanmean(we)),
            outer_edges_near_m=float(np.nanmean(we[near])), outer_edges_far_m=float(np.nanmean(we[far])),
            old_global_near_m=float(wo[near].mean()), old_global_far_m=float(wo[far].mean()),
            old_global_min_m=float(wo.min()), old_global_max_m=float(wo.max()),
            dist_near_m=float(dv[near].mean()), dist_far_m=float(dv[far].mean()), n=len(rows))
    straight = {}
    for sd in ("inner", "outer"):
        sel = ok & (s < -a - 0.05) & (side == sd)
        if sel.sum() < 30:
            continue
        P = X[sel]
        ln = fit_line_tls(P)
        r = P @ ln[:2] + ln[2]
        r95 = np.abs(r) <= np.percentile(np.abs(r), 95)
        straight[f"straight_{sd}"] = dict(n=int(sel.sum()), rms_mm=float(np.sqrt(np.mean(r[r95] ** 2)) * 1000),
                                          max_mm=float(np.max(np.abs(r)) * 1000),
                                          length_m=float(np.ptp(P @ np.array([-ln[1], ln[0]]))))
    out["straightness"] = straight
    if holdout_refit and ok.sum() > 50:
        cam_h, _, _ = refine(cam, R, spec, F.border_px[ok & (side == "outer")], F.dash_centroids,
                             edge_set=("outer",), **(fit_opts or {}))
        Xh = cam_h.backproject(F.border_px[ok & (side == "inner")])
        okh = np.all(np.isfinite(Xh), axis=1)
        _, _, d_h = quarter_nearest(Xh[okh], R, spec.straight, R)
        dist_h = np.linalg.norm(Xh[okh] - cam_h.center[None, :2], axis=1)
        med = np.median(dist_h)
        out["holdout_inner_line"] = dict(
            design_d_m=float(e), measured_d_median_m=float(np.median(d_h)),
            near_d_median_m=float(np.median(d_h[dist_h <= med])), far_d_median_m=float(np.median(d_h[dist_h > med])),
            f_refit_px=float(cam_h.f), height_refit_m=float(cam_h.center[2]),
            max_shift_m=float(compare_cameras(cam, cam_h, R, spec)["max_m"]))
    dashes = []
    centres = spec.dash_centres_s()
    for P in F.dash_px:
        Xd = cam.backproject(P[:: max(1, len(P) // 200)])
        Xd = Xd[np.all(np.isfinite(Xd), axis=1)]
        if len(Xd) < 5:
            continue
        _, sd_, dd_ = quarter_nearest(Xd, R, spec.straight, R)
        sm = float(np.mean(sd_))
        k = int(np.argmin(np.abs(centres - sm)))
        dashes.append(dict(s_mid=sm, design_s=float(centres[k]), along_dev_m=sm - float(centres[k]),
                           lateral_dev_m=float(np.median(dd_)),
                           length_m=float(np.percentile(sd_, 99) - np.percentile(sd_, 1)),
                           width_m=float(np.percentile(dd_, 99) - np.percentile(dd_, 1)),
                           dist_to_camera_m=float(np.median(np.linalg.norm(Xd - cam.center[None, :2], axis=1)))))
    dashes.sort(key=lambda r: r["s_mid"])
    for a_, b_ in zip(dashes, dashes[1:]):
        a_["period_to_next_m"] = b_["s_mid"] - a_["s_mid"]
    out["dashes"] = dashes
    per = [r["period_to_next_m"] for r in dashes if 0.25 < r.get("period_to_next_m", 0) < 0.5]
    if per:
        out["dash_period_summary"] = dict(mean_m=float(np.mean(per)), sd_m=float(np.std(per)), n=len(per),
                                          design_m=spec.dash_period())
    return out


def compare_cameras(cam_a: Camera, cam_b: Camera, R: float, spec: TrackSpec, s_range=None, d_max=None) -> dict:
    """Metric disagreement of two cameras over the track: points (s, d) on the visible tile are
    projected with cam_a and back-projected with cam_b."""
    s_range = s_range or (spec.s_min, 0.0)
    d_max = d_max if d_max is not None else spec.half_width
    S, D = np.meshgrid(np.linspace(*s_range, 60), np.linspace(-d_max, d_max, 7))
    P = quarter_point(S.ravel(), R, D.ravel(), spec.straight)
    px = cam_a.project(P)
    ok = np.all(np.isfinite(px), axis=1) & (px[:, 0] >= 0) & (px[:, 0] < cam_a.width) & (px[:, 1] >= 0) & (px[:, 1] < cam_a.height)
    if not ok.any():
        return dict(mean_m=float("nan"), max_m=float("nan"), n=0)
    Q = cam_b.backproject(px[ok] * (cam_b.width / cam_a.width))
    dd = np.linalg.norm(Q - P[ok], axis=1)
    return dict(mean_m=float(np.nanmean(dd)), p95_m=float(np.nanpercentile(dd, 95)), max_m=float(np.nanmax(dd)),
                n=int(ok.sum()))


def visible_s_range(cam: Camera, spec: TrackSpec, R: float | None = None) -> tuple[float, float]:
    """Part of the tile whose centreline projects inside the image."""
    R = R or spec.R
    s = np.linspace(spec.s_min - 0.3, 0.3, 400)
    px = cam.project(quarter_point(s, R, 0.0, spec.straight))
    ok = np.all(np.isfinite(px), axis=1) & (px[:, 0] >= 0) & (px[:, 0] < cam.width) & (px[:, 1] >= 0) & (px[:, 1] < cam.height)
    if not ok.any():
        return (float("nan"), float("nan"))
    return float(s[ok].min()), float(s[ok].max())


def new_calibration(placement_id: str, cam: Camera, spec: TrackSpec, method: str, source_video: str,
                    residuals: dict, validation: dict, notes=None) -> Calibration:
    return Calibration(placement_id, cam, TrackSpec.from_dict(spec.to_dict()), method, f"{placement_id}.jpg",
                       source_video, _dt.datetime.now().isoformat(timespec="seconds"), residuals, validation,
                       None, notes or [])


def model_overlay(bg: np.ndarray, cam: Camera, spec: TrackSpec, R: float | None = None, s_ticks: bool = True) -> np.ndarray:
    """Projected design over an image: white-line centres (cyan), outer edges (yellow-ish),
    centreline (orange), design dash centres (red), s ticks every 0.5 m."""
    R = R or spec.R
    img = bg.copy()
    sc = img.shape[1] / cam.width
    camx = cam.scaled(sc) if abs(sc - 1) > 1e-6 else cam
    s = np.linspace(spec.s_min - 0.1, 0.25, 900)
    for dd, col, th in ((spec.e, (255, 255, 0), 2), (-spec.e, (255, 255, 0), 2), (0.0, (0, 140, 255), 1),
                        (spec.half_width, (0, 255, 255), 1), (-spec.half_width, (0, 255, 255), 1)):
        P = camx.project(quarter_point(s, R, dd, spec.straight))
        ok = np.all(np.isfinite(P), axis=1) & (np.abs(P) < 20000).all(axis=1)
        if ok.sum() > 1:
            cv2.polylines(img, [P[ok].astype(np.int32)], False, col, th, cv2.LINE_AA)
    for sc_ in spec.dash_centres_s():
        p = camx.project(quarter_point([sc_], R, 0.0, spec.straight))[0]
        if np.all(np.isfinite(p)):
            cv2.circle(img, tuple(p.astype(int)), 6, (0, 0, 255), 2, cv2.LINE_AA)
    if s_ticks:
        for s0 in np.arange(-3.0, 0.01, 0.5):
            a_, b_ = camx.project(quarter_point([s0, s0], R, [-spec.half_width, spec.half_width], spec.straight))
            if np.all(np.isfinite([a_, b_])) and np.abs([a_, b_]).max() < 20000:
                cv2.line(img, tuple(a_.astype(int)), tuple(b_.astype(int)), (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(img, f"s={s0:+.1f}", tuple((a_ + [4, 0]).astype(int)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5 * max(1, img.shape[1] / 1920), (255, 255, 255), 1, cv2.LINE_AA)
    return img
