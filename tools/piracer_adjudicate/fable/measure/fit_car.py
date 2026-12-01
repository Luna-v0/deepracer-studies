"""Global least-squares fit of the car's dimensions from the deck poses, the tyre silhouettes, the hubs and the tape.

Frames: car frame = ROS/URDF convention (x forward, y left, z up), origin at the rear-axle centre projected on the ground.
Bar frame (deck CAD) = x right, y forward, z up. A bar point maps to the car frame through the deck offset (dx, dy, dz, pitch).
Usage: uv run python measure/fit_car.py   -> writes out/fit.yaml and prints the parameter table.
"""
from __future__ import annotations

import os

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares

from common import F_PX_PRIOR, F_PX_SIGMA, intrinsics, load_photo
from landmarks import LANDMARKS
from tape import find_mm_ticks

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "out")
W_IMG, H_IMG = 6936, 9248   # all car photos are portrait after the EXIF transpose
DIRS = {"left": (-1, 0), "right": (1, 0), "top": (0, -1), "bottom": (0, 1)}
WHEELS = ["FL", "FR", "RL", "RR"]

# car parameters: name -> initial (mm / rad)
P0 = {"wheelbase": 165.0, "track_f": 160.0, "track_r": 160.0, "R": 33.0, "W": 30.0,
      "deck_dx": 10.0, "deck_dy": 0.0, "deck_dz": 55.0, "deck_pitch": 0.0}
import sys
USE_TAPE = "--tape" in sys.argv
SIG = {"ext": 30.0, "hub": 15.0, "deck": float(os.environ.get("DECK_SIG", 4.0)), "tape": 3.0}
# weak priors that break the track/width degeneracy (only the outer sidewalls are seen in most views)
PRIORS = {"W": (26.0, 4.0), "R": (28.0, 5.0)}


def bar_to_car(p_bar, prm):
    """(..., 3) bar-frame mm -> car-frame mm."""
    xb, yb, zb = p_bar[..., 0], p_bar[..., 1], p_bar[..., 2]
    cp, sp = np.cos(prm["deck_pitch"]), np.sin(prm["deck_pitch"])
    x = prm["deck_dx"] + yb * cp + zb * sp
    z = prm["deck_dz"] - yb * sp + zb * cp
    y = prm["deck_dy"] - xb
    return np.stack([x, y, z], -1)


def wheel_centre(w, prm):
    x = prm["wheelbase"] if w[0] == "F" else 0.0
    t = prm["track_f"] if w[0] == "F" else prm["track_r"]
    y = t / 2 if w[1] == "L" else -t / 2
    return np.array([x, y, prm["R"]])


_ang = np.linspace(0, 2 * np.pi, 90, endpoint=False)


def wheel_rims(w, prm):
    """Points on the two rim circles (outer & inner sidewall) of a wheel, car frame (n,3)."""
    c = wheel_centre(w, prm); R = prm["R"]; hw = prm["W"] / 2
    ring = np.stack([R * np.cos(_ang), np.zeros_like(_ang), R * np.sin(_ang)], 1)
    return np.concatenate([ring + c + [0, hw, 0], ring + c + [0, -hw, 0]], 0)


def wheel_hub(w, prm):
    c = wheel_centre(w, prm); s = 1 if w[1] == "L" else -1
    return c + np.array([0, s * prm["W"] / 2, 0])


def project_car(pts_car, pose, prm, K):
    """Car-frame points -> pixels through the photo's camera (pose is of the BAR frame: rvec, tvec)."""
    # invert bar_to_car for the camera: easier to express the pose of the car frame: bar = car->bar
    # p_bar = inverse of bar_to_car; build the 4x4 once
    T = np.eye(4); cp, sp = np.cos(prm["deck_pitch"]), np.sin(prm["deck_pitch"])
    # bar_to_car as matrix: [x;y;z] = A [xb;yb;zb] + d
    A = np.array([[0, cp, sp], [-1, 0, 0], [0, -sp, cp]]); d = np.array([prm["deck_dx"], prm["deck_dy"], prm["deck_dz"]])
    pb = (pts_car - d) @ np.linalg.inv(A).T
    R, _ = cv2.Rodrigues(np.asarray(pose[:3], float)); cam = pb @ R.T + np.asarray(pose[3:6], float)
    return cam[:, :2] / cam[:, 2:3] * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])


def main():
    poses = yaml.safe_load(open(os.path.join(OUT, "poses.yaml")))
    picks = yaml.safe_load(open(os.path.join(HERE, "picks.yaml")))
    wp = yaml.safe_load(open(os.path.join(HERE, "wheel_picks.yaml")))
    tp = yaml.safe_load(open(os.path.join(HERE, "tape_picks.yaml")))
    stems = [s for s in poses if s in wp or s in tp]
    # pseudo-observations of the deck landmarks from the IoU-refined poses
    deck_obs = {}
    for s in stems:
        K = intrinsics(W_IMG, H_IMG, poses[s]["f_px"]); names = list(LANDMARKS)
        P = np.array([LANDMARKS[n] for n in names]); r, t = np.array(poses[s]["rvec"]), np.array(poses[s]["tvec"])
        p, _ = cv2.projectPoints(P, r, t, K, None); deck_obs[s] = (P, p.reshape(-1, 2))
    tape_runs = {}
    for s in stems:
        if s in tp:
            c = tp[s]; runs = find_mm_ticks(s, c["p0"], c["p1"], c.get("px_per_cm", 180.0), debug=False)
            tape_runs[s] = [(xy, idx) for xy, idx in runs if len(idx) >= 12]
    # parameter vector layout
    names = list(P0); x0 = [P0[n] for n in names]; x0.append(F_PX_PRIOR)
    pose_idx = {}
    for s in stems:
        pose_idx[s] = len(x0); x0 += list(poses[s]["rvec"]) + list(poses[s]["tvec"])
    tape_idx = {}
    for s in stems:
        if s in tape_runs and tape_runs[s]:
            # initial tape line: rho, theta, then one offset per run; initialise by back-projecting the first/last tick to z=0
            tape_idx[s] = len(x0); x0 += [0.0, 0.0] + [0.0] * len(tape_runs[s])
    x0 = np.array(x0, float)

    def unpack(x):
        prm = {n: x[i] for i, n in enumerate(names)}; f = x[len(names)]
        return prm, f

    def residuals(x, verbose=False):
        prm, f = unpack(x); K = intrinsics(W_IMG, H_IMG, f); res = [np.array([(f - F_PX_PRIOR) / F_PX_SIGMA] + [(prm[k] - m) / sdv for k, (m, sdv) in PRIORS.items()])]; parts = {}
        for s in stems:
            pose = x[pose_idx[s]: pose_idx[s] + 6]
            P, obs = deck_obs[s]; R, _ = cv2.Rodrigues(pose[:3]); cam = P @ R.T + pose[3:6]
            pr = cam[:, :2] / cam[:, 2:3] * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])
            r = ((pr - obs) / SIG["deck"]).ravel(); res.append(r); parts.setdefault("deck", []).append(r)
            if s in wp:
                for w, dname, val in wp[s].get("ext", []):
                    d = np.array(DIRS[dname], float); pts = project_car(wheel_rims(w, prm), pose, prm, K)
                    pred = (pts @ d).max(); obs_v = val * abs(d).sum()   # obs along d: left -> -x
                    r = np.array([(pred - (val if d.sum() > 0 else -val)) / SIG["ext"]]); res.append(r); parts.setdefault("ext", []).append(r)
                    if verbose and abs(r[0]) > 2: print(f"    ext outlier {s} {w} {dname}: {r[0]*SIG['ext']:+.0f} px")
                for w, (u, v) in wp[s].get("hub", {}).items():
                    pr = project_car(wheel_hub(w, prm)[None], pose, prm, K)[0]
                    r = (pr - [u, v]) / SIG["hub"]; res.append(r); parts.setdefault("hub", []).append(r)
            if s in tape_idx and USE_TAPE:
                base = tape_idx[s]; rho, th = x[base], x[base + 1]; nrm = np.array([-np.sin(th), np.cos(th)]); u = np.array([np.cos(th), np.sin(th)])
                for k, (xy, idx) in enumerate(tape_runs[s]):
                    s0 = x[base + 2 + k]; sv = s0 + idx * 1.0
                    g = rho * nrm[None] + sv[:, None] * u[None]; pts = np.concatenate([g, np.zeros((len(g), 1))], 1)
                    pr = project_car(pts, pose, prm, K); r = ((pr - xy) / SIG["tape"]).ravel(); res.append(r); parts.setdefault("tape", []).append(r)
        if verbose:
            for k, v in parts.items():
                v = np.concatenate(v); print(f"  {k:5s}: n={len(v):4d} rms={np.sqrt((v**2).mean()):.2f} sigma-units, max {np.abs(v).max():.1f}")
        return np.concatenate(res)

    # initialise the tape lines by back-projecting the ticks onto z=0 with the initial params
    for s in tape_idx:
        prm, f = unpack(x0); K = intrinsics(W_IMG, H_IMG, f); pose = x0[pose_idx[s]: pose_idx[s] + 6]
        R, _ = cv2.Rodrigues(pose[:3]); A = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]); d = np.array([prm["deck_dx"], prm["deck_dy"], prm["deck_dz"]])
        Cb = -R.T @ pose[3:6]; Cc = A @ Cb + d                    # camera centre, car frame
        gpts = []
        for xy, idx in tape_runs[s]:
            for q in (xy[0], xy[-1]):
                ray_b = R.T @ np.array([(q[0] - K[0, 2]) / K[0, 0], (q[1] - K[1, 2]) / K[1, 1], 1.0]); ray_c = A @ ray_b
                tt = -Cc[2] / ray_c[2]; gpts.append(Cc + tt * ray_c)
        gpts = np.array(gpts)[:, :2]; dirv = gpts[-1] - gpts[0]; th = np.arctan2(dirv[1], dirv[0]); u = np.array([np.cos(th), np.sin(th)]); nrm = np.array([-np.sin(th), np.cos(th)])
        base = tape_idx[s]; x0[base] = gpts.mean(0) @ nrm; x0[base + 1] = th
        for k in range(len(tape_runs[s])):
            x0[base + 2 + k] = gpts[2 * k] @ u
    print("initial residuals:"); residuals(x0, True)
    r = least_squares(residuals, x0, method="trf", x_scale="jac", max_nfev=2000)
    print("final residuals:"); residuals(r.x, True)
    prm, f = unpack(r.x)
    # covariance from the Jacobian (sigma-normalised residuals -> unit weight)
    J = r.jac; dof = max(len(r.fun) - len(r.x), 1); s2 = (r.fun ** 2).sum() / dof
    try:
        cov = np.linalg.inv(J.T @ J) * s2; sd = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        sd = np.full(len(r.x), np.nan)
    print(f"\n  f_px = {f:.0f} +- {sd[len(names)]:.0f}  (reduced chi2 {s2:.2f})")
    out = {"f_px": float(f), "f_px_sd": float(sd[len(names)]), "reduced_chi2": float(s2), "params": {}}
    for i, n in enumerate(names):
        print(f"  {n:11s} = {prm[n]:9.3f} +- {sd[i]:.3f}")
        out["params"][n] = {"value": float(prm[n]), "sd": float(sd[i])}
    out["poses"] = {s: {"rvec": [float(v) for v in r.x[pose_idx[s]: pose_idx[s] + 3]], "tvec": [float(v) for v in r.x[pose_idx[s] + 3: pose_idx[s] + 6]]} for s in stems}
    yaml.safe_dump(out, open(os.path.join(OUT, "fit.yaml"), "w"))
    return out


if __name__ == "__main__":
    main()
