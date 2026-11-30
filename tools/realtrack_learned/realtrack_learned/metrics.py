"""Error measures between an estimated camera and a reference (ground-truth or oracle) camera.

All pixel errors are at the reference resolution of the cameras (long side 1920 px for every
synthetic frame and for realtrack's stored calibrations). Symmetric layouts (the oval) are scored
modulo their symmetry group: an estimate expressed in the rotated copy of the frame counts as right.
"""
from __future__ import annotations

import numpy as np

from . import _paths  # noqa: F401
from realtrack.geometry import H_LED_M, Camera

# Height of the car's LED above the floor (m): the one place this package takes it from. It is realtrack's
# constant (realtrack.geometry.H_LED_M = 0.09, the user's ruler measurement of 2026-11-09; whether that is the
# LED's centre or its top is to be confirmed; 0.12 was assumed before). Used for the LED-height errors below and
# for the LED the synthetic renderer draws on the car in NEW frames (synth.LED_HEIGHT_M).
H_LED = H_LED_M


def _in_img(p, W, H):
    return np.isfinite(p).all(1) & (p[:, 0] >= 0) & (p[:, 0] < W) & (p[:, 1] >= 0) & (p[:, 1] < H)


def _T(Tm, P):
    return P @ Tm[:2, :2].T + Tm[:2, 2]


def reproj(cam_est: Camera, cam_ref: Camera, P: np.ndarray, group=(np.eye(3),)) -> dict:
    """Pixel distance between the two cameras' projections of plane points P. `vis_*` = only the
    points the reference camera sees inside the image; `all_med` = all finite points (the
    dash-sequence report's err_ref_med when P is its 248 points). The best symmetry is used."""
    W, H = cam_ref.width, cam_ref.height
    pr = cam_ref.project(P)
    vis = _in_img(pr, W, H)
    best = None
    for k, Tm in enumerate(group):
        pe = cam_est.project(_T(Tm, P))
        e = np.linalg.norm(pe - pr, axis=1)
        fin = np.isfinite(e)
        ev = e[vis & fin]
        r = dict(vis_med=float(np.median(ev)) if len(ev) else np.inf, vis_p90=float(np.percentile(ev, 90)) if len(ev) else np.inf,
                 vis_max=float(np.max(ev)) if len(ev) else np.inf, all_med=float(np.median(e[fin])) if fin.any() else np.inf,
                 n_vis=int(vis.sum()), sym=k)
        if best is None or r["vis_med"] < best["vis_med"]:
            best = r
    return best


def ground(cam_est: Camera, cam_ref: Camera, P: np.ndarray, z: float = 0.0, group=(np.eye(3),), sym=None) -> dict:
    """Metric error on the plane z: points P (x, y) at height z are imaged by the reference camera;
    those pixels are back-projected through the estimated camera onto z; distance in cm. With z =
    H_LED this is the error of the car's LED position."""
    W, H = cam_ref.width, cam_ref.height
    P3 = np.column_stack([P, np.full(len(P), z)])
    pr = cam_ref.project(P3)
    vis = _in_img(pr, W, H)
    if not vis.any():
        return dict(med_cm=np.nan, p90_cm=np.nan, max_cm=np.nan, n=0)
    Q = cam_est.backproject(pr[vis], z=z)
    best = None
    groups = list(enumerate(group)) if sym is None else [(sym, group[sym])]
    for k, Tm in groups:
        d = np.linalg.norm(Q - _T(Tm, P[vis]), axis=1) * 100
        d = np.where(np.isfinite(d), d, 1e4)
        r = dict(med_cm=float(np.median(d)), p90_cm=float(np.percentile(d, 90)), max_cm=float(np.max(d)), n=int(vis.sum()), sym=k)
        if best is None or r["med_cm"] < best["med_cm"]:
            best = r
    return best


def err248(cam_est: Camera | None, cam_gt: Camera, P248: np.ndarray) -> dict:
    """Exactly the dash-sequence experiment's measure (common.err248): median px over the 248 design
    points (all finite), median over those inside the image, median ground error (cm) of the
    in-image points back-projected through the estimate."""
    if cam_est is None:
        return dict(med=None, p90=None, med_in=None, ground_cm=None)
    a, b = cam_est.project(P248), cam_gt.project(P248)
    e = np.linalg.norm(a - b, axis=1)
    W, H = cam_gt.width, cam_gt.height
    inimg = (b[:, 0] >= 0) & (b[:, 0] < W) & (b[:, 1] >= 0) & (b[:, 1] < H)
    fin = np.isfinite(e)
    k = fin & inimg
    X = cam_est.backproject(b[inimg])
    g = np.linalg.norm(X - P248[inimg], axis=1)
    g = g[np.isfinite(g)]
    return dict(med=float(np.median(e[fin])) if fin.any() else None, p90=float(np.percentile(e[fin], 90)) if fin.any() else None,
                med_in=float(np.median(e[k])) if k.any() else None, ground_cm=float(np.median(g) * 100) if len(g) else None)


def lateral(cam_est: Camera, cam_ref: Camera, P: np.ndarray, centreline, z: float = H_LED, group=(np.eye(3),), sym=0) -> dict:
    """Error of the lateral offset d (cm) of road points at the LED height: what decides on/off track."""
    W, H = cam_ref.width, cam_ref.height
    P3 = np.column_stack([P, np.full(len(P), z)])
    pr = cam_ref.project(P3)
    vis = _in_img(pr, W, H)
    if not vis.any():
        return dict(med_cm=np.nan, p90_cm=np.nan, n=0)
    Q = cam_est.backproject(pr[vis], z=z)
    Tinv = np.linalg.inv(group[sym])
    Q = _T(Tinv, Q)
    _, d_true, _ = centreline.project(P[vis])
    _, d_est, _ = centreline.project(Q)
    e = np.abs(d_est - d_true) * 100
    e = np.where(np.isfinite(e), e, 1e4)
    return dict(med_cm=float(np.median(e)), p90_cm=float(np.percentile(e, 90)), n=int(vis.sum()))
