"""Camera placements: did the camera move between two videos?

Two car-free backgrounds are aligned directly (ECC, homography, on gradient-magnitude images at
reduced resolution, restricted to the track's neighbourhood). The displacement that alignment
implies at the track pixels is the movement. Under ~1.5 px (at 1920 width) the videos share a
placement: the same calibration applies, and a calibration solved on another video is not
stale. Above it the camera moved, and that video gets its own registration.
"""
from __future__ import annotations

import cv2
import numpy as np


def _grad(img: np.ndarray, width: int) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h = int(round(g.shape[0] * width / g.shape[1]))
    g = cv2.resize(g, (width, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    g = cv2.GaussianBlur(g, (5, 5), 1.2)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    m = cv2.magnitude(gx, gy)
    return m / (m.max() + 1e-6)


def movement_px(bg_ref: np.ndarray, bg_new: np.ndarray, track_mask: np.ndarray | None = None,
                work_w: int = 640, ref_w: int = 1920) -> dict:
    """Median / max displacement (px at ref_w) of the track region between two backgrounds.
    If the aspect ratios differ (a different video mode), the camera is treated as moved."""
    if abs(bg_ref.shape[0] / bg_ref.shape[1] - bg_new.shape[0] / bg_new.shape[1]) > 0.01:
        return dict(ok=False, moved=True, reason="different aspect ratio")
    a = _grad(bg_ref, work_w)
    b = _grad(bg_new, work_w)
    W = np.eye(3, dtype=np.float32)
    mask = None
    if track_mask is not None:
        m = cv2.resize(track_mask, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST)
        mask = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    try:
        rho, W = cv2.findTransformECC(a, b, W, cv2.MOTION_HOMOGRAPHY,
                                      (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), mask, 5)
    except cv2.error:
        return dict(ok=False, moved=True, reason="ECC did not converge")
    if track_mask is not None:
        ys, xs = np.nonzero(cv2.resize(track_mask, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST))
        P = np.column_stack([xs, ys]).astype(np.float64)[:: max(1, len(xs) // 3000)]
    else:
        yy, xx = np.mgrid[0:a.shape[0]:20, 0:a.shape[1]:20]
        P = np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float64)
    Q = np.column_stack([P, np.ones(len(P))]) @ W.astype(np.float64).T
    Q = Q[:, :2] / Q[:, 2:3]
    d = np.linalg.norm(Q - P, axis=1) * (ref_w / work_w)
    return dict(ok=True, rho=float(rho), median_px=float(np.median(d)), max_px=float(np.max(d)),
                moved=bool(np.median(d) > 1.5 or np.percentile(d, 95) > 3.0))
