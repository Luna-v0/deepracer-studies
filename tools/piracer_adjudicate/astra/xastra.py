"""Adjudicate: Astra's measure.py residual with switches for cross-scoring and profiling. Run with cwd = this folder.

Terms, sigmas, robust loss (soft_l1, f_scale 1.5), bounds and weak priors are Astra's own (measure.residual); this file
re-assembles them so that parameters can be held fixed, observation classes switched off, photos left out, and a derived
height (plate top at the plate centre, lens-hole centre) held by a stiff 0.02 mm penalty.
  use classes: cad (PiMount CAD points), pins (pin tops), towers, shocks, hubs, tyres, rails (tub top/bottom lines),
               tape, priors (Astra's weak physical priors)
Per-photo residuals are converted to mm at each feature's depth exactly as measurement_audit.py does.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import numpy as np, cv2
from PIL import Image
from scipy.optimize import least_squares
import measure as M

SIZES = {o["file"]: Image.open("out/photos/" + o["file"]).size for o in M.OBS.values()}
def _K(p, o):
    w, h = SIZES[o["file"]]
    return np.array([[p[17], 0, w / 2], [0, p[17], h / 2], [0, 0, 1.0]])
M.K = _K   # same matrix as measure.K, without re-opening the JPEG for every projection

NAMES = M.NAMES; IDX = {n: i for i, n in enumerate(NAMES)}; NP = len(M.P0)
FIT = json.loads(open("out/analysis/fit.json").read())
X_ASTRA = np.array(FIT["x"])
ALL = ("cad", "pins", "towers", "shocks", "hubs", "tyres", "rails", "tape", "priors")
LENS_CAD = [0.0, 212.46 - 62.9, 67.0 - 4.0]    # Fable's lens-hole centre (bar frame 0, 212.46, 67) in Astra's CAD frame
PLATE_CAD = [0.0, 0.0, 4.0]                     # plate top at the plate centre (make_params.plate_top_z)


# Astra's bounds are guards, inactive at its solution; profiling far from it needs room (e.g. plate top 35 -> deck_bottom 27 < LO 40,
# wheel_width LO 20 sits next to Astra's 20.55). Relaxed bounds are used for every run here unless relaxed=False.
RELAXED_LO = M.LO.astype(float).copy(); RELAXED_HI = M.HI.astype(float).copy()
for _n, _lo, _hi in [("wheel_width", 8, 45), ("deck_bottom_z", 5, 130), ("pin_rear_top_z", 10, 130), ("tower_front_z", 10, 130),
                     ("tower_rear_z", 10, 130), ("rail_top_z", 5, 90), ("tub_bottom_z", 0, 70), ("front_track", 100, 200), ("rear_track", 100, 200),
                     ("wheel_radius", 18, 42), ("focal_px", 850, 1800), ("shock_lower_z", 0, 80)]:
    RELAXED_LO[NAMES.index(_n)] = _lo; RELAXED_HI[NAMES.index(_n)] = _hi


def derived(p):
    return {"plate_top_z": float(M.deck_transform(PLATE_CAD, p)[2]), "lens_z": float(M.deck_transform(LENS_CAD, p)[2]),
            "lens_x": float(M.deck_transform(LENS_CAD, p)[0]), "deck_x": float(p[5] + p[15])}


def cls(name):
    if name in M.CAD: return "cad"
    if name.startswith("pin_"): return "pins"
    if name.startswith("tower_"): return "towers"
    if name.startswith("shock_"): return "shocks"
    if name.startswith("hub_"): return "hubs"
    return "other"


class Problem:
    def __init__(self, keys=None, use=ALL, tape_z=2.0, obs=None, relaxed=True):
        self.obs = obs or M.OBS; self.relaxed = relaxed
        self.keys = [k for k in self.obs if keys is None or k in keys]
        self.use = set(use); self.tape_z = tape_z

    def layout(self, fixed):
        self.fixed = {IDX[n]: v for n, v in fixed.items()}; self.fixed.setdefault(IDX["k1"], 0.0)
        self.free = [i for i in range(NP) if i not in self.fixed]
        self.pose_slices = {}; c = len(self.free)
        for k in self.keys:
            n = 9 if self.obs[k]["tape"] else 6; self.pose_slices[k] = slice(c, c + n); c += n
        self.n = c

    def full(self, z):
        p = np.zeros(NP)
        for i, v in self.fixed.items(): p[i] = v
        p[self.free] = z[:len(self.free)]
        return p

    def z0(self, x_full_start):
        """x_full_start: Astra-layout vector (26 params + poses of ALL photos in OBS order) or dict with 'p' and 'poses'."""
        p = np.array(x_full_start["p"]); poses = x_full_start["poses"]
        z = np.zeros(self.n); z[:len(self.free)] = p[self.free]
        for k in self.keys: z[self.pose_slices[k]] = poses[k]
        return z

    def residual(self, z, constraints=None, detail=False):
        p = self.full(z); res = []; recs = []
        def put(v, key, feat, scale, x3=None):
            v = np.asarray(v, float).ravel() / scale; res.append(v)
            if detail: recs.append((key, feat, v, scale, x3))
        for name, val in (constraints or {}).items():
            put([(derived(p)[name] - val)], "constraint", name, 0.02)
        for key in self.keys:
            o = self.obs[key]; v = z[self.pose_slices[key]]
            for name, uv in o["points"].items():
                c = cls(name)
                if c not in self.use: continue
                sigma = 2.0 if name in M.CAD else (6 if name.startswith("shock_") else (3 if name.startswith("hub") else 4))
                X = np.asarray(M.point(name, p), float)
                put(M.proj(X, p, v, o)[0] - uv, key, name, sigma, X)
            if "tyres" in self.use:
                for name, poly in o["wheels"].items():
                    if name in o.get("exclude_wheels", []): continue
                    pred = M.proj(M.wheel(name, p), p, v, o); pp = np.array(poly)
                    mask = o.get("support_masks", {}).get(name); keep = np.ones(len(M.DIR), bool)
                    if mask == "up": keep = M.DIR[:, 1] < -.1
                    if mask == "left": keep = M.DIR[:, 0] < -.1
                    if mask == "right": keep = M.DIR[:, 0] > .1
                    put(((pred @ M.DIR.T).max(0) - (pp @ M.DIR.T).max(0))[keep], key, "tyre_" + name, 4.0, M.centre(name, p))
            if "rails" in self.use:
                for side, level, uvs in o.get("rails", []):
                    zz = p[10] if level == "top" else p[12]
                    ends = M.proj([[40, side * p[11] / 2, zz], [130, side * p[11] / 2, zz]], p, v, o)
                    line = np.cross(np.r_[ends[0], 1], np.r_[ends[1], 1]); line /= np.linalg.norm(line[:2])
                    put(np.c_[uvs, np.ones(len(uvs))] @ line, key, "tub_" + level + str(side), 4.0, np.array([80, p[11] / 2, zz]))
            if o["tape"] and "tape" in self.use:
                tt = np.array(o["tape"]); a = v[8]
                xyz = np.c_[v[6] + tt[:, 0] * np.cos(a), v[7] + tt[:, 0] * np.sin(a), np.full(len(tt), self.tape_z)]
                put(M.proj(xyz, p, v, o) - tt[:, 1:], key, "tape", 2.0, xyz.mean(0))
        if "priors" in self.use:
            put((p[8] - p[9]) / 5, "prior", "tower_symmetry", 1); put(p[15] / 2, "prior", "deck_slot_centred", 1)
            put(p[16] / 2, "prior", "deck_level", 1); put(p[18] / .08, "prior", "radial_distortion", 1)
            put((p[13] - 145) / 15, "prior", "tub_front_station_guess", 1); put((p[14] - 27) / 10, "prior", "tub_rear_station_guess", 1)
        if detail: return recs
        return np.concatenate(res)

    def solve(self, fixed=None, constraints=None, start=None, max_nfev=300, ftol=1e-8):
        self.layout(fixed or {})
        start = start or {"p": X_ASTRA[:NP], "poses": astra_poses()}
        z0 = self.z0(start)
        LO, HI = (RELAXED_LO, RELAXED_HI) if self.relaxed else (M.LO, M.HI)
        lo = np.r_[LO[self.free], np.full(self.n - len(self.free), -np.inf)]; hi = np.r_[HI[self.free], np.full(self.n - len(self.free), np.inf)]
        z0[:len(self.free)] = np.clip(z0[:len(self.free)], lo[:len(self.free)] + 1e-9, hi[:len(self.free)] - 1e-9)
        r = least_squares(self.residual, z0, args=(constraints,), bounds=(lo, hi), loss="soft_l1", f_scale=1.5, x_scale="jac",
                          max_nfev=max_nfev, ftol=ftol)
        r.p = self.full(r.x); r.poses = {k: r.x[self.pose_slices[k]].tolist() for k in self.keys}
        r.at_bound = [NAMES[i] for j, i in enumerate(self.free) if (abs(r.x[j] - LO[i]) < 1e-6 or abs(r.x[j] - HI[i]) < 1e-6) and i != IDX["k1"]]
        return r

    def report(self, r, constraints=None):
        recs = self.residual(r.x, constraints, detail=True); p = r.p; out = {"per_photo": {}}
        chi_photo = 0.0; chi_prior = 0.0; cost_photo = 0.0
        rho = lambda s: 2 * ((1 + s) ** 0.5 - 1)
        for key, feat, v, scale, X in recs:
            c = 0.5 * 1.5 ** 2 * float(np.sum(rho((v / 1.5) ** 2)))
            if key == "prior": chi_prior += float((v ** 2).sum()); continue
            if key == "constraint": continue
            chi_photo += float((v ** 2).sum()); cost_photo += c
            o = self.obs[key]; vv = r.x[self.pose_slices[key]]; R = cv2.Rodrigues(np.array(vv[:3]))[0]
            mmpp = (R @ np.asarray(X, float) + vv[3:6])[2] / p[17]
            rms_px = float(np.sqrt(np.mean((v * scale) ** 2)))
            pp = out["per_photo"].setdefault(key, {"features": {}, "chi2": 0.0, "cost": 0.0})
            pp["features"][feat] = rms_px * mmpp; pp["chi2"] += float((v ** 2).sum()); pp["cost"] += c
        for key, pp in out["per_photo"].items():
            f = np.array(list(pp["features"].values())); pp["rms_mm"] = float(np.sqrt(np.mean(f ** 2)))
        allf = np.concatenate([list(pp["features"].values()) for pp in out["per_photo"].values()])
        out.update({"params": dict(zip(NAMES, map(float, p))), "derived": derived(p), "cost": float(r.cost), "cost_photo": cost_photo,
                    "chi2_photo": chi_photo, "chi2_prior": chi_prior, "rms_mm": float(np.sqrt(np.mean(allf ** 2))),
                    "n_res": int(len(r.fun)), "n_free": int(len(r.x)), "at_bound": r.at_bound})
        return out


def astra_poses():
    poses = {}; c = NP
    for k in M.OBS:
        n = 9 if M.OBS[k]["tape"] else 6; poses[k] = X_ASTRA[c:c + n].tolist(); c += n
    return poses
