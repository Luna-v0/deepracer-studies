"""Adjudicate: Fable's fit_top.py (nadir bare-chassis photo #9) with fixable parameters and per-class output.

Same picks (PINS, EXT), sigmas, focal prior, tape mm-ticks (Fable's find_mm_ticks, cached) and parameterisation as
measure/fit_top.py. `use` selects classes (pins, ext, tape); `fixed` holds parameters; residuals are also reported in mm
at each feature's depth.
"""
from __future__ import annotations

import os, pickle

import cv2
import numpy as np
from scipy.optimize import least_squares

from common import F_PX_PRIOR, F_PX_SIGMA, intrinsics
import fit_top as FT

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "..", "..", "data")
NAMES = ["wheelbase", "track_f", "track_r", "R", "W", "pin_x", "pin_y", "pin_z", "f"]
X0 = dict(zip(NAMES, [155.0, 140.0, 140.0, 28.0, 30.0, 5.0, 0.0, 45.0, F_PX_PRIOR]))


class Problem:
    def __init__(self, use=("pins", "ext", "tape"), priors=True, tape_z=0.0):
        runs = pickle.load(open(os.path.join(DATA, "fable_tape_runs.pkl"), "rb"))[FT.STEM]
        self.runs = [r for r in runs if len(r[1]) >= 12]; self.use = set(use); self.priors = priors; self.tape_z = tape_z

    def layout(self, fixed):
        self.fixed = dict(fixed); self.free = [n for n in NAMES if n not in self.fixed]
        self.pose_i = len(self.free); self.tape_i = self.pose_i + 6; self.n = self.tape_i + 2 + len(self.runs)

    def unpack(self, x):
        p = dict(self.fixed)
        for k, n in enumerate(self.free): p[n] = x[k]
        return p

    def x0(self, start=None):
        init = {**X0, **(start or {})}; x = np.zeros(self.n)
        for k, n in enumerate(self.free): x[k] = init[n]
        R0 = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float); rv0, _ = cv2.Rodrigues(R0); C0 = np.array([80.0, 0.0, 320.0])
        x[self.pose_i:self.pose_i + 6] = list(rv0.ravel()) + list(-R0 @ C0)
        p = self.unpack(x); K = intrinsics(FT.W_IMG, FT.H_IMG, p["f"]); pose = x[self.pose_i:self.pose_i + 6]
        R, _ = cv2.Rodrigues(pose[:3]); C = -R.T @ pose[3:6]; g = []
        for xy, idx in self.runs:
            for q in (xy[0], xy[-1]):
                ray = R.T @ np.array([(q[0] - K[0, 2]) / K[0, 0], (q[1] - K[1, 2]) / K[1, 1], 1.0]); g.append(C + ((self.tape_z - C[2]) / ray[2]) * ray)
        g = np.array(g)[:, :2]; dv = g[-1] - g[0]; th = np.arctan2(dv[1], dv[0]); u = np.array([np.cos(th), np.sin(th)]); nrm = np.array([-np.sin(th), np.cos(th)])
        x[self.tape_i] = g.mean(0) @ nrm; x[self.tape_i + 1] = th
        for k in range(len(self.runs)): x[self.tape_i + 2 + k] = g[2 * k] @ u
        return x

    def residuals(self, x, detail=False):
        p = self.unpack(x); K = intrinsics(FT.W_IMG, FT.H_IMG, p["f"]); pose = x[self.pose_i:self.pose_i + 6]; R, _ = cv2.Rodrigues(pose[:3])
        res = []; rec = []
        def put(r, kind, pts3):
            r = np.atleast_1d(np.asarray(r, float)); res.append(r)
            if detail: rec.append((kind, r, None if pts3 is None else (np.atleast_2d(pts3) @ R.T + pose[3:6])[:, 2]))
        if self.priors: put([(p["f"] - F_PX_PRIOR) / F_PX_SIGMA], "prior", None)
        if "pins" in self.use:
            pins = np.array([[p["pin_x"], p["pin_y"], p["pin_z"]], [p["pin_x"] + FT.PIN_PITCH, p["pin_y"], p["pin_z"] + 2.0]])
            pr = FT.proj(pins, pose, K); put(((pr - np.array([FT.PINS["rear"], FT.PINS["front"]])) / FT.SIG["pin"]).ravel(), "pins", np.repeat(pins, 2, 0))
        if "ext" in self.use:
            for w, dn, val in FT.EXT:
                d = np.array(FT.DIRS[dn], float); pts = FT.proj(FT.wheel_rims(w, p), pose, K); pred = (pts @ d).max()
                put([(pred - (val if d.sum() > 0 else -val)) / FT.SIG["ext"]], "ext", FT.wheel_centre(w, p))
        if "tape" in self.use:
            rho, th = x[self.tape_i], x[self.tape_i + 1]; u = np.array([np.cos(th), np.sin(th)]); nrm = np.array([-np.sin(th), np.cos(th)])
            for k, (xy, idx) in enumerate(self.runs):
                sv = x[self.tape_i + 2 + k] + idx; g = rho * nrm[None] + sv[:, None] * u[None]; P3 = np.c_[g, np.full(len(g), self.tape_z)]
                pr = FT.proj(P3, pose, K); put(((pr - xy) / FT.SIG["tape"]).ravel(), "tape", np.repeat(P3, 2, 0))
        return rec if detail else np.concatenate(res)

    def solve(self, fixed=None, start=None, max_nfev=3000):
        self.layout(fixed or {}); x0 = self.x0(start)
        r = least_squares(self.residuals, x0, method="trf", x_scale="jac", max_nfev=max_nfev); r.p = self.unpack(r.x); return r

    def report(self, r):
        rec = self.residuals(r.x, detail=True); out = {"params": {k: float(v) for k, v in r.p.items()}, "by_type": {}}
        chi = 0.0; chip = 0.0; sq = 0.0; n = 0
        for kind, v, depth in rec:
            if kind == "prior": chip += float((v ** 2).sum()); continue
            sig = {"pins": FT.SIG["pin"], "ext": FT.SIG["ext"], "tape": FT.SIG["tape"]}[kind]; mm = v * sig * depth / r.p["f"]
            bt = out["by_type"].setdefault(kind, {"chi2": 0.0, "n": 0, "sq_mm": 0.0}); bt["chi2"] += float((v ** 2).sum()); bt["n"] += len(v); bt["sq_mm"] += float((mm ** 2).sum())
            chi += float((v ** 2).sum()); sq += float((mm ** 2).sum()); n += len(v)
        for bt in out["by_type"].values(): bt["rms_mm"] = (bt["sq_mm"] / bt["n"]) ** 0.5
        pose = r.x[self.pose_i:self.pose_i + 6]; R, _ = cv2.Rodrigues(pose[:3]); C = -R.T @ pose[3:6]
        out.update({"chi2_photo": chi, "chi2_prior": chip, "rms_mm": (sq / n) ** 0.5, "n_obs": n, "camera_centre": C.tolist()})
        return out
