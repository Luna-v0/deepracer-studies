"""Solve each deck photo's camera pose: PnP on manual picks, then refine against the white-PLA mask (IoU).

Usage: uv run python measure/fit_deck.py <stem> [...]   -> writes out/poses.yaml and SCRATCH/overlay_<stem>.jpg
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np
import yaml
from scipy.optimize import minimize

from common import (F_PX_PRIOR, SCRATCH, camera_center, deck_triangles, intrinsics, load_photo,
                    pose_from_points, project, render_mask, white_mask)
from landmarks import LANDMARKS

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out")


def iou(a, b):
    inter = np.count_nonzero(a & b); union = np.count_nonzero(a | b)
    return inter / max(union, 1)


# per-photo white threshold (V min): #4 (170240) has the plate half in shadow
V_MIN = {"20261018_170240": 95}


def fit(stem: str, f_px: float = F_PX_PRIOR, scale: int = 4, refine: bool = True):
    picks = yaml.safe_load(open(os.path.join(HERE, "picks.yaml")))[stem]
    names = [n for n in picks if n in LANDMARKS]
    obj = np.array([LANDMARKS[n] for n in names]); img_pts = np.array([picks[n] for n in names], float)
    full = load_photo(stem); H, W = full.shape[:2]
    K = intrinsics(W, H, f_px)
    rvec, tvec = pose_from_points(obj, img_pts, K)
    pp = project(obj, rvec, tvec, K); res = np.linalg.norm(pp - img_pts, axis=1)
    print(f"{stem}: PnP on {len(names)} picks, reproj rms {np.sqrt((res**2).mean()):.1f} px, max {res.max():.1f} px ({names[res.argmax()]})")
    small = load_photo(stem, scale); wm = white_mask(small, v_min=V_MIN.get(stem, 150)) > 0
    tris = deck_triangles()
    m0 = render_mask(tris, rvec, tvec, K, (H, W), scale) > 0
    print(f"  IoU before refine {iou(m0, wm):.3f}")
    if refine:
        x0 = np.r_[rvec, tvec]
        sc = np.r_[0.01, 0.01, 0.01, 2.0, 2.0, 2.0]   # natural step sizes (rad, mm)
        def cost(x):
            m = render_mask(tris, x[:3], x[3:], K, (H, W), scale) > 0
            return 1 - iou(m, wm)
        r = minimize(lambda z: cost(x0 + z * sc), np.zeros(6), method="Powell",
                     options={"xtol": 1e-3, "ftol": 1e-5, "maxfev": 3000})
        x = x0 + r.x * sc; rvec, tvec = x[:3], x[3:]
        m1 = render_mask(tris, rvec, tvec, K, (H, W), scale) > 0
        print(f"  IoU after refine {iou(m1, wm):.3f} ({r.nfev} evals)")
        pp = project(obj, rvec, tvec, K); res2 = np.linalg.norm(pp - img_pts, axis=1)
        print(f"  picks reproj after refine rms {np.sqrt((res2**2).mean()):.1f} px, max {res2.max():.1f} px ({names[res2.argmax()]})")
        if np.sqrt((res2**2).mean()) > 1.6 * np.sqrt((res**2).mean()) + 10:
            print("  WARNING: mask refinement drifted away from the picks; keeping the PnP pose")
            rvec, tvec = x0[:3], x0[3:]
    # overlay for inspection: rendered-mask edge in green, photo white mask edge in magenta, picks as circles
    m = render_mask(tris, rvec, tvec, K, (H, W), scale)
    ov = small.copy()
    e1 = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    e2 = cv2.morphologyEx(wm.astype(np.uint8) * 255, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    ov[e2] = (255, 0, 255); ov[e1] = (0, 255, 0)
    for n, p in zip(names, project(obj, rvec, tvec, K)):
        cv2.circle(ov, tuple(np.round(p / scale).astype(int)), 6, (0, 255, 255), 1)
        cv2.circle(ov, tuple(np.round(np.array(picks[n]) / scale).astype(int)), 3, (255, 128, 0), -1)
    cv2.imwrite(os.path.join(SCRATCH, f"overlay_deck_{stem}.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 88])
    C = camera_center(rvec, tvec)
    print(f"  camera centre in bar frame (mm): {C.round(1)}  distance to plate centre {np.linalg.norm(C - [0, 62.9, 8]):.0f} mm")
    return {"rvec": [float(v) for v in rvec], "tvec": [float(v) for v in tvec], "f_px": float(f_px), "iou": float(iou(m > 0, wm))}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    pf = os.path.join(OUT, "poses.yaml")
    poses = yaml.safe_load(open(pf)) if os.path.exists(pf) else {}
    for stem in sys.argv[1:]:
        poses[stem] = fit(stem)
    yaml.safe_dump(poses, open(pf, "w"))
