"""Adjudicate: Fable's fit_car.py residual, unchanged in its terms, with switches for cross-scoring and profiling.

Same parameters, sigmas, priors, deck pseudo-observations (from out/poses.yaml), tyre-extreme and hub picks and tape
mm-ticks (Fable's own find_mm_ticks, cached in data/fable_tape_runs.pkl) as measure/fit_car.py. Additions:
  fixed      : {param: value} held fixed (params: wheelbase track_f track_r R W deck_dx deck_dy deck_dz deck_pitch f)
  constraints: {"plate_top_z"|"lens_z": value} stiff penalty (0.02 mm) on a derived height, deck_dz/pitch stay free
  use        : which observation types enter (deck, ext, hub, tape); stems: which photos
  priors     : keep Fable's priors (f 7470+-150, W 26+-4, R 28+-5) or not
  tape_z     : height of the tape's tick edge above the tyre contact plane (Fable: 0)
Reports per-photo residuals converted to mm at each feature's depth (px * depth / f), as Astra's audit does.
"""
from __future__ import annotations

import os, pickle

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares

from common import F_PX_PRIOR, F_PX_SIGMA, intrinsics
from landmarks import LANDMARKS
import fit_car as FC

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
DATA = os.path.join(ROOT, "..", "data")
NAMES = list(FC.P0) + ["f", "deck_roll"]
LENS_BAR = np.array([0.0, 212.46, 67.0]); PLATE_CTR_BAR = np.array([0.0, 62.9, 8.0])   # lens-hole centre; plate top at its centre


def A_mat(prm):
    """bar -> car rotation of fit_car.bar_to_car, optionally followed by a roll about car x (deck_roll, rad, +y side up).
    deck_roll is NOT in Fable's model; it stays fixed at 0 unless a diagnostic run frees it."""
    cp, sp = np.cos(prm["deck_pitch"]), np.sin(prm["deck_pitch"])
    A = np.array([[0, cp, sp], [-1, 0, 0], [0, -sp, cp]]); r = prm.get("deck_roll", 0.0)
    if r: A = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]]) @ A
    return A


def bar_to_car(pb, prm):
    return A_mat(prm) @ np.asarray(pb, float) + np.array([prm["deck_dx"], prm["deck_dy"], prm["deck_dz"]])


def project_car(pts_car, pose, prm, K):
    A = A_mat(prm); d = np.array([prm["deck_dx"], prm["deck_dy"], prm["deck_dz"]])
    pb = (pts_car - d) @ np.linalg.inv(A).T
    R, _ = cv2.Rodrigues(np.asarray(pose[:3], float)); cam = pb @ R.T + np.asarray(pose[3:6], float)
    return cam[:, :2] / cam[:, 2:3] * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])


def derived(prm):
    out = {}
    for k, pb in (("lens_z", LENS_BAR), ("plate_top_z", PLATE_CTR_BAR)):
        out[k] = float(bar_to_car(pb, prm)[2])
    out["lens_x"] = float(bar_to_car(LENS_BAR, prm)[0])
    return out


class Problem:
    def __init__(self, stems=None, use=("deck", "ext", "hub", "tape"), deck_sig=None, priors=True, tape_z=0.0,
                 poses_file="poses.yaml", extra_ext=None, free_roll=False):
        self.free_roll = free_roll
        self.poses = yaml.safe_load(open(os.path.join(ROOT, "out", poses_file)))
        self.wp = yaml.safe_load(open(os.path.join(HERE, "wheel_picks.yaml")))
        self.tp = yaml.safe_load(open(os.path.join(HERE, "tape_picks.yaml")))
        allstems = [s for s in self.poses if s in self.wp or s in self.tp]
        self.stems = [s for s in allstems if (stems is None or s in stems)]
        self.use = set(use); self.priors = priors; self.tape_z = tape_z
        self.sig = dict(FC.SIG); self.sig["deck"] = float(deck_sig) if deck_sig is not None else FC.SIG["deck"]
        runs = pickle.load(open(os.path.join(DATA, "fable_tape_runs.pkl"), "rb"))
        self.tape_runs = {s: [(xy, idx) for xy, idx in runs[s] if len(idx) >= 12] for s in self.stems if s in runs}
        self.deck_obs = {}
        for s in self.stems:
            K = intrinsics(FC.W_IMG, FC.H_IMG, self.poses[s]["f_px"]); names = list(LANDMARKS)
            P = np.array([LANDMARKS[n] for n in names]); r, t = np.array(self.poses[s]["rvec"]), np.array(self.poses[s]["tvec"])
            p, _ = cv2.projectPoints(P, r, t, K, None); self.deck_obs[s] = (P, p.reshape(-1, 2))

    # ---- vector layout: free global params, then per-photo pose (6) and tape line (2 + runs) ----
    def layout(self, fixed):
        self.fixed = dict(fixed)
        if not getattr(self, "free_roll", False): self.fixed.setdefault("deck_roll", 0.0)   # Fable's model: no roll
        self.free = [n for n in NAMES if n not in self.fixed]
        i = len(self.free); self.pose_idx = {}; self.tape_idx = {}
        for s in self.stems:
            self.pose_idx[s] = i; i += 6
        for s in self.stems:
            if s in self.tape_runs and self.tape_runs[s] and "tape" in self.use:
                self.tape_idx[s] = i; i += 2 + len(self.tape_runs[s])
        self.n = i

    def unpack(self, x):
        prm = dict(self.fixed)
        for k, n in enumerate(self.free): prm[n] = x[k]
        return prm

    def x0(self, start=None, poses=None):
        start = dict(start or {}); x = np.zeros(self.n)
        init = {**FC.P0, "f": F_PX_PRIOR, "deck_roll": 0.0, **start}
        for k, n in enumerate(self.free): x[k] = init[n]
        for s in self.stems:
            src = (poses or {}).get(s, self.poses[s]); x[self.pose_idx[s]:self.pose_idx[s] + 6] = list(src["rvec"]) + list(src["tvec"])
        prm = self.unpack(x); K = intrinsics(FC.W_IMG, FC.H_IMG, prm["f"])
        for s in self.tape_idx:   # back-project first/last tick of each run onto the tape plane (fit_car's initialisation)
            pose = x[self.pose_idx[s]: self.pose_idx[s] + 6]; R, _ = cv2.Rodrigues(pose[:3])
            A = A_mat(prm); d = np.array([prm["deck_dx"], prm["deck_dy"], prm["deck_dz"]])
            Cb = -R.T @ pose[3:6]; Cc = A @ Cb + d; g = []
            for xy, idx in self.tape_runs[s]:
                for q in (xy[0], xy[-1]):
                    ray_c = A @ (R.T @ np.array([(q[0] - K[0, 2]) / K[0, 0], (q[1] - K[1, 2]) / K[1, 1], 1.0]))
                    g.append(Cc + (self.tape_z - Cc[2]) / ray_c[2] * ray_c)
            g = np.array(g)[:, :2]; dv = g[-1] - g[0]; th = np.arctan2(dv[1], dv[0]); u = np.array([np.cos(th), np.sin(th)]); nrm = np.array([-np.sin(th), np.cos(th)])
            b = self.tape_idx[s]; x[b] = g.mean(0) @ nrm; x[b + 1] = th
            for k in range(len(self.tape_runs[s])): x[b + 2 + k] = g[2 * k] @ u
        return x

    def residuals(self, x, constraints=None, detail=False):
        prm = self.unpack(x); f = prm["f"]; K = intrinsics(FC.W_IMG, FC.H_IMG, f); res = []; rec = []
        def put(r, s, kind, depth):
            r = np.atleast_1d(r); res.append(r)
            if detail: rec.append((s, kind, r, depth))
        if self.priors:
            pr = [(f - F_PX_PRIOR) / F_PX_SIGMA] + [(prm[k] - m) / sd for k, (m, sd) in FC.PRIORS.items()]
            put(np.array(pr), "prior", "prior", np.nan)
        for name, val in (constraints or {}).items():
            put(np.array([(derived(prm)[name] - val) / 0.02]), "constraint", "constraint", np.nan)
        for s in self.stems:
            pose = x[self.pose_idx[s]: self.pose_idx[s] + 6]; R, _ = cv2.Rodrigues(pose[:3])
            if "deck" in self.use:
                P, obs = self.deck_obs[s]; cam = P @ R.T + pose[3:6]
                pr = cam[:, :2] / cam[:, 2:3] * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])
                put(((pr - obs) / self.sig["deck"]).ravel(), s, "deck", np.repeat(cam[:, 2], 2))
            if s in self.wp:
                if "ext" in self.use:
                    for w, dname, val in self.wp[s].get("ext", []):
                        d = np.array(FC.DIRS[dname], float); pts = project_car(FC.wheel_rims(w, prm), pose, prm, K)
                        pred = (pts @ d).max()
                        put(np.array([(pred - (val if d.sum() > 0 else -val)) / self.sig["ext"]]), s, "ext", np.array([self._depth(FC.wheel_centre(w, prm), pose, prm)]))
                if "hub" in self.use:
                    for w, (u, v) in self.wp[s].get("hub", {}).items():
                        pr = project_car(FC.wheel_hub(w, prm)[None], pose, prm, K)[0]
                        put((pr - [u, v]) / self.sig["hub"], s, "hub", np.repeat(self._depth(FC.wheel_hub(w, prm), pose, prm), 2))
            if s in self.tape_idx:
                b = self.tape_idx[s]; rho, th = x[b], x[b + 1]; nrm = np.array([-np.sin(th), np.cos(th)]); u = np.array([np.cos(th), np.sin(th)])
                for k, (xy, idx) in enumerate(self.tape_runs[s]):
                    sv = x[b + 2 + k] + idx * 1.0; g = rho * nrm[None] + sv[:, None] * u[None]
                    pts = np.concatenate([g, np.full((len(g), 1), self.tape_z)], 1)
                    pr = project_car(pts, pose, prm, K)
                    put(((pr - xy) / self.sig["tape"]).ravel(), s, "tape", np.repeat([self._depth(p, pose, prm) for p in pts], 2))
        if detail: return rec
        return np.concatenate(res)

    def _depth(self, p_car, pose, prm):
        A = A_mat(prm); d = np.array([prm["deck_dx"], prm["deck_dy"], prm["deck_dz"]])
        pb = np.linalg.solve(A, np.asarray(p_car, float) - d); R, _ = cv2.Rodrigues(np.asarray(pose[:3], float))
        return float((R @ pb + pose[3:6])[2])

    def solve(self, fixed=None, constraints=None, start=None, poses=None, xinit=None, max_nfev=2000):
        self.layout(fixed or {})
        x0 = self.x0(start, poses) if xinit is None else xinit
        r = least_squares(lambda z: self.residuals(z, constraints), x0, method="trf", x_scale="jac", max_nfev=max_nfev)
        return r

    def report(self, x, constraints=None):
        prm = self.unpack(x); rec = self.residuals(x, constraints, detail=True); f = prm["f"]
        out = {"params": {k: float(v) for k, v in prm.items()}, "derived": derived(prm), "per_photo": {}, "per_type": {}}
        chi_photo = 0.0; chi_prior = 0.0
        for s, kind, r, depth in rec:
            if s in ("prior", "constraint"):
                if s == "prior": chi_prior += float((r ** 2).sum())
                continue
            chi_photo += float((r ** 2).sum())
            px = r * self.sig[kind]; mm = px * depth / f
            pp = out["per_photo"].setdefault(s, {"chi2": 0.0, "n": 0, "sq_mm": 0.0, "by_type": {}})
            pp["chi2"] += float((r ** 2).sum()); pp["n"] += len(r); pp["sq_mm"] += float((mm ** 2).sum())
            bt = pp["by_type"].setdefault(kind, {"chi2": 0.0, "n": 0, "sq_mm": 0.0}); bt["chi2"] += float((r ** 2).sum()); bt["n"] += len(r); bt["sq_mm"] += float((mm ** 2).sum())
        for s, pp in out["per_photo"].items():
            pp["rms_mm"] = (pp["sq_mm"] / pp["n"]) ** 0.5
            for kind, bt in pp["by_type"].items(): bt["rms_mm"] = (bt["sq_mm"] / bt["n"]) ** 0.5
        n = sum(pp["n"] for pp in out["per_photo"].values()); sq = sum(pp["sq_mm"] for pp in out["per_photo"].values())
        out["chi2_photo"] = chi_photo; out["chi2_prior"] = chi_prior; out["n_obs"] = n; out["rms_mm"] = (sq / n) ** 0.5
        return out
