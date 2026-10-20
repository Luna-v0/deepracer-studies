"""Fit the car geometry from the nadir bare-chassis photo #9 (20261018_170653).

Scale comes from two independent sources: the tape's mm ticks on the ground plane and the two body pins, whose
centre spacing (125.8 mm) the user measured with calipers. Unknowns: wheelbase, tracks, tyre R/W, the pins' position
in the car frame and height, the camera pose, the tape line. Car frame as in fit_car (x forward, y left, z up, origin at
the rear axle on the ground). Usage: uv run python measure/fit_top.py  -> out/fit_top.yaml
"""
from __future__ import annotations

import os

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares

from common import F_PX_PRIOR, F_PX_SIGMA, SCRATCH, intrinsics, load_photo
from tape import find_mm_ticks

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "out")
STEM = "20261018_170653"; W_IMG, H_IMG = 6936, 9248
PIN_PITCH = 125.8   # caliper, PiMount-Adapter-R7buggy.md
# picks (full-res px): the pin tops (centre of the 4 mm pin) and the tyre silhouette extremes; rear of the car is at the top
PINS = {"rear": (3278, 2888), "front": (3392, 6300)}
# rear of the car at the image top, nadir view -> the car's LEFT side is on the image RIGHT
EXT = [("RR", "left", 985), ("RR", "right", 1830), ("RR", "top", 2000), ("RR", "bottom", 3620),
       ("RL", "left", 4830), ("RL", "right", 5650), ("RL", "top", 1890), ("RL", "bottom", 3440),
       ("FR", "left", 1005), ("FR", "right", 1875), ("FR", "top", 5985), ("FR", "bottom", 7565),
       ("FL", "left", 4870), ("FL", "right", 5765), ("FL", "top", 5900), ("FL", "bottom", 7450)]
SIG = {"ext": 25.0, "pin": 10.0, "tape": 3.0}
DIRS = {"left": (-1, 0), "right": (1, 0), "top": (0, -1), "bottom": (0, 1)}
_ang = np.linspace(0, 2 * np.pi, 90, endpoint=False)


def wheel_centre(w, p):
    x = p["wheelbase"] if w[0] == "F" else 0.0; t = p["track_f"] if w[0] == "F" else p["track_r"]
    return np.array([x, t / 2 if w[1] == "L" else -t / 2, p["R"]])


def wheel_rims(w, p):
    c = wheel_centre(w, p); ring = np.stack([p["R"] * np.cos(_ang), np.zeros_like(_ang), p["R"] * np.sin(_ang)], 1)
    return np.concatenate([ring + c + [0, p["W"] / 2, 0], ring + c + [0, -p["W"] / 2, 0]], 0)


def proj(pts, pose, K):
    R, _ = cv2.Rodrigues(pose[:3]); cam = pts @ R.T + pose[3:6]
    return cam[:, :2] / cam[:, 2:3] * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])


def main():
    runs = [r for r in find_mm_ticks(STEM, [1300, 2000], [5200, 1990], 189.0, debug=False) if len(r[1]) >= 12]
    names = ["wheelbase", "track_f", "track_r", "R", "W", "pin_x", "pin_y", "pin_z", "f"]
    x0 = [155.0, 140.0, 140.0, 28.0, 30.0, 5.0, 0.0, 45.0, F_PX_PRIOR]
    # initial pose: camera ~320 mm above the car, looking down, image +y = car -x (rear at the top), image +x = car -y
    # cam axes: x_cam = +y_car, y_cam = +x_car, z_cam = -z_car (proper rotation, det +1)
    R0 = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float); rv0, _ = cv2.Rodrigues(R0)
    C0 = np.array([80.0, 0.0, 320.0]); t0 = -R0 @ C0
    pose_i = len(x0); x0 += list(rv0.ravel()) + list(t0)
    tape_i = len(x0); x0 += [0.0, 0.0] + [0.0] * len(runs)
    x0 = np.array(x0)

    def unpack(x):
        return {n: x[i] for i, n in enumerate(names)}

    def residuals(x, verbose=False):
        p = unpack(x); K = intrinsics(W_IMG, H_IMG, p["f"]); pose = x[pose_i:pose_i + 6]; res = [np.array([(p["f"] - F_PX_PRIOR) / F_PX_SIGMA])]
        pins = np.array([[p["pin_x"], p["pin_y"], p["pin_z"]], [p["pin_x"] + PIN_PITCH, p["pin_y"], p["pin_z"] + 2.0]])   # front pin 2 mm taller
        pr = proj(pins, pose, K); r = ((pr - np.array([PINS["rear"], PINS["front"]])) / SIG["pin"]).ravel(); res.append(r)
        if verbose: print(f"  pins rms {np.sqrt((r**2).mean()):.2f} sigma")
        ext = []
        for w, dn, val in EXT:
            d = np.array(DIRS[dn], float); pts = proj(wheel_rims(w, p), pose, K); pred = (pts @ d).max()
            ext.append((pred - (val if d.sum() > 0 else -val)) / SIG["ext"])
            if verbose and abs(ext[-1]) > 2: print(f"    ext {w} {dn}: {ext[-1]*SIG['ext']:+.0f} px")
        res.append(np.array(ext))
        if verbose: print(f"  ext rms {np.sqrt((np.array(ext)**2).mean()):.2f} sigma")
        rho, th = x[tape_i], x[tape_i + 1]; u = np.array([np.cos(th), np.sin(th)]); nrm = np.array([-np.sin(th), np.cos(th)]); tr = []
        for k, (xy, idx) in enumerate(runs):
            sv = x[tape_i + 2 + k] + idx; g = rho * nrm[None] + sv[:, None] * u[None]
            pr = proj(np.c_[g, np.zeros(len(g))], pose, K); tr.append(((pr - xy) / SIG["tape"]).ravel())
        tr = np.concatenate(tr); res.append(tr)
        if verbose: print(f"  tape rms {np.sqrt((tr**2).mean()):.2f} sigma over {len(tr)//2} ticks")
        return np.concatenate(res)

    # initialise the tape line from back-projection with the initial pose
    p = unpack(x0); K = intrinsics(W_IMG, H_IMG, p["f"]); pose = x0[pose_i:pose_i + 6]; R, _ = cv2.Rodrigues(pose[:3]); C = -R.T @ pose[3:6]
    g = []
    for xy, idx in runs:
        for q in (xy[0], xy[-1]):
            ray = R.T @ np.array([(q[0] - K[0, 2]) / K[0, 0], (q[1] - K[1, 2]) / K[1, 1], 1.0]); g.append(C + (-C[2] / ray[2]) * ray)
    g = np.array(g)[:, :2]; dv = g[-1] - g[0]; th = np.arctan2(dv[1], dv[0]); u = np.array([np.cos(th), np.sin(th)]); nrm = np.array([-np.sin(th), np.cos(th)])
    x0[tape_i] = g.mean(0) @ nrm; x0[tape_i + 1] = th
    for k in range(len(runs)): x0[tape_i + 2 + k] = g[2 * k] @ u
    print("initial:"); residuals(x0, True)
    r = least_squares(residuals, x0, method="trf", x_scale="jac", max_nfev=3000)
    print("final:"); residuals(r.x, True)
    J = r.jac; dof = max(len(r.fun) - len(r.x), 1); s2 = (r.fun ** 2).sum() / dof
    sd = np.sqrt(np.diag(np.linalg.inv(J.T @ J) * s2)); p = unpack(r.x)
    print(f"  reduced chi2 {s2:.2f}")
    out = {"params": {}, "pose": [float(v) for v in r.x[pose_i:pose_i + 6]]}
    for i, n in enumerate(names):
        print(f"  {n:9s} = {p[n]:8.2f} +- {sd[i]:.2f}"); out["params"][n] = {"value": float(p[n]), "sd": float(sd[i])}
    pose = r.x[pose_i:pose_i + 6]; R, _ = cv2.Rodrigues(pose[:3]); C = -R.T @ pose[3:6]; print("  camera centre (car frame mm):", C.round(0))
    yaml.safe_dump(out, open(os.path.join(OUT, "fit_top.yaml"), "w"))
    # overlay
    img = load_photo(STEM, 4); K = intrinsics(W_IMG, H_IMG, p["f"])
    for w in ("FL", "FR", "RL", "RR"):
        pts = proj(wheel_rims(w, p), pose, K) / 4
        for i in range(2): cv2.polylines(img, [pts[i * 90:(i + 1) * 90].astype(np.int32)], True, (0, 200, 255) if i == 0 else (255, 120, 0), 2)
    pins = np.array([[p["pin_x"], p["pin_y"], p["pin_z"]], [p["pin_x"] + PIN_PITCH, p["pin_y"], p["pin_z"] + 2.0]])
    for q in proj(pins, pose, K) / 4: cv2.circle(img, tuple(q.astype(int)), 8, (0, 0, 255), 2)
    for gx in range(-60, 241, 20):
        q = proj(np.array([[gx, -120, 0], [gx, 120, 0]], float), pose, K) / 4; cv2.line(img, tuple(q[0].astype(int)), tuple(q[1].astype(int)), (120, 120, 120), 1)
    for gy in range(-120, 121, 20):
        q = proj(np.array([[-60, gy, 0], [240, gy, 0]], float), pose, K) / 4; cv2.line(img, tuple(q[0].astype(int)), tuple(q[1].astype(int)), (120, 120, 120), 1)
    cv2.imwrite(os.path.join(SCRATCH, f"overlay_top_{STEM}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
