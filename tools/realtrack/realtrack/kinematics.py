"""Speed, heading, yaw rate and path curvature from the per-frame metric positions.

Two versions of every quantity are written per frame:
  * RAW: central finite differences of the raw positions (velocity from the neighbours i-1, i+1;
    acceleration from the second difference). Noisy: the LED centroid jitters by ~0.3 px.
  * SMOOTHED: a local polynomial fitted in TIME (works on the phone's variable frame rate and
    across single-frame gaps), evaluated at each frame -- a Savitzky-Golay filter generalised to
    non-uniform samples, zero phase (symmetric window), so it adds no delay:
        position / speed / heading: cubic over +-WIN_POS s  (default 0.15 s, ~9 frames)
        yaw rate / curvature:       cubic over +-WIN_CURV s (default 0.25 s, ~15 frames)
    curvature kappa = (vx*ay - vy*ax) / |v|^3 (1/m, > 0 = turning left), yaw rate = kappa * |v|.
    Below MIN_SPEED (0.15 m/s) heading/curvature are NaN (undefined at rest).
Windows never cross an attempt boundary (each attempt is processed on its own).
"""
from __future__ import annotations

import numpy as np

WIN_POS = 0.15
WIN_CURV = 0.25
MIN_SPEED = 0.15


def _local_poly(t: np.ndarray, x: np.ndarray, y: np.ndarray, half: float, deg: int = 3):
    """Per-sample local polynomial fit; returns (x, y, vx, vy, ax, ay, jx, jy) at every t."""
    n = len(t)
    out = np.full((n, 8), np.nan)
    for i in range(n):
        m = np.abs(t - t[i]) <= half + 1e-9
        if m.sum() < deg + 2:
            continue
        tt = t[m] - t[i]
        dg = min(deg, m.sum() - 2)
        A = np.vander(tt, dg + 1, increasing=True)
        cx, *_ = np.linalg.lstsq(A, x[m], rcond=None)
        cy, *_ = np.linalg.lstsq(A, y[m], rcond=None)
        out[i, 0], out[i, 1] = cx[0], cy[0]
        out[i, 2], out[i, 3] = (cx[1], cy[1]) if dg >= 1 else (np.nan, np.nan)
        out[i, 4], out[i, 5] = (2 * cx[2], 2 * cy[2]) if dg >= 2 else (np.nan, np.nan)
        out[i, 6], out[i, 7] = (6 * cx[3], 6 * cy[3]) if dg >= 3 else (np.nan, np.nan)
    return out


def kinematics(t: np.ndarray, x: np.ndarray, y: np.ndarray, win_pos=WIN_POS, win_curv=WIN_CURV) -> dict:
    """t, x, y of ONE attempt's valid frames (sorted). Returns per-sample arrays."""
    t, x, y = (np.asarray(a, float) for a in (t, x, y))
    n = len(t)
    res = {k: np.full(n, np.nan) for k in (
        "x_s", "y_s", "speed_raw", "heading_raw", "yaw_rate_raw", "curvature_raw",
        "speed", "heading", "yaw_rate", "curvature", "accel_long", "accel_lat", "jerk")}
    if n < 5:
        return res
    # raw central differences
    vx = np.full(n, np.nan)
    vy = np.full(n, np.nan)
    dt = t[2:] - t[:-2]
    vx[1:-1] = (x[2:] - x[:-2]) / dt
    vy[1:-1] = (y[2:] - y[:-2]) / dt
    sp = np.hypot(vx, vy)
    hd = np.arctan2(vy, vx)
    res["speed_raw"] = sp
    res["heading_raw"] = np.where(sp > MIN_SPEED, hd, np.nan)
    hu = hd.copy()
    ok = np.isfinite(hu)
    hu[ok] = np.unwrap(hu[ok])
    yr = np.full(n, np.nan)
    yr[2:-2] = (hu[3:-1] - hu[1:-3]) / (t[3:-1] - t[1:-3])
    res["yaw_rate_raw"] = np.where(sp > MIN_SPEED, yr, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        res["curvature_raw"] = np.where(sp > MIN_SPEED, yr / sp, np.nan)
    # smoothed
    p = _local_poly(t, x, y, win_pos)
    res["x_s"], res["y_s"] = p[:, 0], p[:, 1]
    sp_s = np.hypot(p[:, 2], p[:, 3])
    res["speed"] = sp_s
    res["heading"] = np.where(sp_s > MIN_SPEED, np.arctan2(p[:, 3], p[:, 2]), np.nan)
    q = _local_poly(t, x, y, win_curv)
    v = np.hypot(q[:, 2], q[:, 3])
    with np.errstate(divide="ignore", invalid="ignore"):
        k = (q[:, 2] * q[:, 5] - q[:, 3] * q[:, 4]) / v ** 3
        res["curvature"] = np.where(v > MIN_SPEED, k, np.nan)
        res["yaw_rate"] = np.where(v > MIN_SPEED, k * v, np.nan)
        res["accel_long"] = np.where(v > MIN_SPEED, (q[:, 2] * q[:, 4] + q[:, 3] * q[:, 5]) / v, np.nan)
        res["accel_lat"] = np.where(v > MIN_SPEED, k * v * v, np.nan)
    res["jerk"] = np.hypot(q[:, 6], q[:, 7])
    return res
