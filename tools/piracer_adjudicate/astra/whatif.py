"""What would decide each dimension? Synthetic extra photos in Astra's model (pick noise = Astra's sigmas) and ruler readings.
(1) Fisher: formal 1-sigma of each dimension from the 7 photos, and with one synthetic photo added.
(2) Leverage: how far each photo class moves a height when its anchor is wrong (R +1 mm, tape 2 mm higher) -
    the systematic that splits the current photos. Synthetic picks sit exactly on the model at Astra's solution
    (occlusion handled by choosing only features visible from that viewpoint, by hand).
Writes ../data/whatif.json."""
import json, os, copy, math
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np, cv2
import measure as M
import xastra as X
from xastra import Problem, X_ASTRA, NP, NAMES, IDX, derived, astra_poses

p0 = X_ASTRA[:NP].copy(); POSES = astra_poses()
# extra CAD landmarks for synthetic views: plate top-face corners and adapter-bar side, in Astra's CAD frame
M.CAD.update({"plate_lf": [-53.75, 55.0, 4.0], "plate_lr": [-53.75, -55.0, 4.0], "plate_rf": [53.75, 55.0, 4.0], "plate_rr": [53.75, -55.0, 4.0]})


def look_at(C, T):
    z = np.asarray(T, float) - C; z /= np.linalg.norm(z); x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x); y = np.cross(z, x)
    R = np.stack([x, y, z]); rvec, _ = cv2.Rodrigues(R); return np.r_[rvec.ravel(), -R @ C]


def synth(name, C, T, points, wheels, rails=(), tape=None, size=(1600, 1200)):
    fn = f"synthetic_{name}.jpg"; X.SIZES[fn] = size
    o = {"file": fn, "deck": True, "points": {}, "wheels": {}, "tape": []}
    v = look_at(np.asarray(C, float), T)
    if tape is not None:
        tx, ty, th, mms = tape; v = np.r_[v, tx, ty, th]
        xyz = np.c_[tx + np.array(mms) * np.cos(th), ty + np.array(mms) * np.sin(th), np.full(len(mms), 2.0)]
        o["tape"] = [[m, *uv] for m, uv in zip(mms, M.proj(xyz, p0, v, o))]
    for n in points: o["points"][n] = M.proj(M.point(n, p0), p0, v, o)[0].tolist()
    for w in wheels:
        pp = M.proj(M.wheel(w, p0), p0, v, o); o["wheels"][w] = cv2.convexHull(pp.astype(np.float32))[:, 0].tolist()
    o["rails"] = []
    for side, level in rails:
        zz = p0[10] if level == "top" else p0[12]; xyz = np.array([[x, side * p0[11] / 2, zz] for x in (50, 85, 120)])
        o["rails"].append([side, level, M.proj(xyz, p0, v, o).tolist()])
    uv = np.array([*o["points"].values()] + [q for w in o["wheels"].values() for q in w])
    assert (uv[:, 0] > 0).all() and (uv[:, 0] < size[0]).all() and (uv[:, 1] > 0).all() and (uv[:, 1] < size[1]).all(), f"{name}: feature off image"
    return o, v


SYN = {
    # straight side view of the car as it stands now (deck on), lens height, 1 m away, tape on the table along the near side
    "side_1m": dict(C=[80, 1000, 70], T=[80, 0, 55], points=["hub_FL", "hub_RL", "aperture", "tip_p", "plate_lf", "plate_lr", "tower_fp", "tower_rp", "shock_fp", "shock_rp"],
                    wheels=["FL", "RL"], rails=[(1, "top"), (1, "bottom")], tape=(-40.0, 105.0, 0.0, list(range(0, 281, 40)))),
    "side_0.5m": dict(C=[80, 500, 70], T=[80, 0, 55], points=["hub_FL", "hub_RL", "aperture", "tip_p", "plate_lf", "plate_lr", "tower_fp", "tower_rp", "shock_fp", "shock_rp"],
                      wheels=["FL", "RL"], rails=[(1, "top"), (1, "bottom")], tape=(-40.0, 105.0, 0.0, list(range(0, 281, 40)))),
    # straight front view at hub height, 1 m ahead, tape across in front of the front tyres
    "front_1m": dict(C=[1160, 0, 40], T=[100, 0, 40], points=["aperture", "tip_p", "tip_m", "plate_lf", "plate_rf"], wheels=["FL", "FR"],
                     tape=(190.0, -100.0, math.pi / 2, list(range(0, 201, 40)))),
}


def jac(P, z, eps=1e-4):
    f0 = P.residual(z); J = np.zeros((len(f0), len(z)))
    for i in range(len(z)):
        dz = np.zeros(len(z)); h = eps * max(1.0, abs(z[i])); dz[i] = h; J[:, i] = (P.residual(z + dz) - P.residual(z - dz)) / (2 * h)
    return f0, J


TARGETS = ["wheel_width", "front_track", "rear_track", "wheel_radius", "deck_bottom_z", "deck_pitch_deg", "rail_top_z", "tub_bottom_z", "tower_front_z", "pin_rear_top_z", "focal_px"]


def formal_sd(obs, s2):
    P = Problem(obs=obs); P.layout({}); start = {"p": p0, "poses": {**POSES, **{k: obs[k]["_v"] for k in obs if "_v" in obs[k]}}}
    z = P.z0(start); f0, J = jac(P, z)
    # robust (soft_l1) Gauss-Newton weights at the solution
    w = 1 / np.sqrt(np.sqrt(1 + (f0 / 1.5) ** 2)); Jw = J * w[:, None]
    cov = np.linalg.pinv(Jw.T @ Jw) * s2
    out = {}
    for n in TARGETS:
        if IDX[n] in P.free: j = P.free.index(IDX[n]); out[n] = float(np.sqrt(cov[j, j]))
    for dn in ("plate_top_z", "lens_z"):   # derived: gradient through derived()
        g = np.zeros(len(z))
        for jj, i in enumerate(P.free):
            pp = P.full(z); h = 1e-4 * max(1, abs(pp[i])); a = pp.copy(); b = pp.copy(); a[i] += h; b[i] -= h
            g[jj] = (derived(a)[dn] - derived(b)[dn]) / (2 * h)
        out[dn] = float(np.sqrt(g @ cov @ g))
    return out


if __name__ == "__main__":
    base = Problem(); rb = base.solve(); rep = base.report(rb); s2 = 2 * rep["cost"] / (rep["n_res"] - rep["n_free"])
    res = {"s2": s2, "formal_sd": {"7 photos": formal_sd(copy.deepcopy(M.OBS), s2)}, "leverage": {}}
    print("7 photos", {k: round(v, 2) for k, v in res["formal_sd"]["7 photos"].items()}, flush=True)
    for name, cfg in SYN.items():
        o, v = synth(name, **cfg); o["_v"] = v.tolist(); obs = copy.deepcopy(M.OBS); obs["S_" + name] = o
        res["formal_sd"]["+" + name] = formal_sd(obs, s2)
        print("+", name, {k: round(x, 2) for k, x in res["formal_sd"]["+" + name].items()}, flush=True)
        # leverage: refit the synthetic photo alone with one anchor wrong; every other dimension held at Astra's value
        lev = {}
        for tag, ch, tz in [("R+1mm", {"wheel_radius": p0[IDX["wheel_radius"]] + 1}, 2.0), ("tape 2mm higher", {}, 4.0), ("tracks+2%", {"front_track": p0[1] * 1.02, "rear_track": p0[2] * 1.02}, 2.0)]:
            P = Problem(obs={"S": o}, tape_z=tz)
            free = ["deck_bottom_z", "deck_offset_x", "deck_pitch_deg", "rail_top_z", "tub_bottom_z", "tower_front_z", "tower_rear_z", "wheel_width"]
            fx = {n: float(p0[i]) for i, n in enumerate(NAMES) if n not in free}; fx.update(ch)
            r = P.solve(fixed=fx, start={"p": p0, "poses": {"S": o["_v"]}}); q = P.report(r)
            lev[tag] = {"plate_top_z": q["derived"]["plate_top_z"] - derived(p0)["plate_top_z"], "lens_z": q["derived"]["lens_z"] - derived(p0)["lens_z"],
                        "rail_top_z": q["params"]["rail_top_z"] - p0[10], "tub_bottom_z": q["params"]["tub_bottom_z"] - p0[12],
                        "tower_front_z": q["params"]["tower_front_z"] - p0[8], "wheel_width": q["params"]["wheel_width"] - p0[4]}
        res["leverage"][name] = lev; print("  leverage", name, {k: {a: round(b, 2) for a, b in v.items()} for k, v in lev.items()}, flush=True)
    # same leverage for the existing deck photos, per anchor class
    lev = {}
    for tag, ch, tz in [("R+1mm", {"wheel_radius": p0[IDX["wheel_radius"]] + 1}, 2.0), ("tape 2mm higher", {}, 4.0), ("tracks+2%", {"front_track": p0[1] * 1.02, "rear_track": p0[2] * 1.02}, 2.0)]:
        for keys, use, lab in [(["3", "6"], ("cad", "tyres"), "tyre-anchored #3 #6"), (["5"], ("cad", "tape"), "tape-anchored #5")]:
            P = Problem(keys=keys, use=use, tape_z=tz); fx = {n: float(p0[i]) for i, n in enumerate(NAMES) if n not in ("deck_bottom_z", "deck_offset_x")}; fx.update(ch)
            r = P.solve(fixed=fx); q = P.report(r); lev[f"{lab} / {tag}"] = q["derived"]["plate_top_z"] - derived(p0)["plate_top_z"]
    P = Problem(keys=["3", "6"], use=("cad", "tyres")); r = P.solve(fixed={n: float(p0[i]) for i, n in enumerate(NAMES) if n not in ("deck_bottom_z", "deck_offset_x")}); ref_t = P.report(r)["derived"]["plate_top_z"]
    P = Problem(keys=["5"], use=("cad", "tape")); r = P.solve(fixed={n: float(p0[i]) for i, n in enumerate(NAMES) if n not in ("deck_bottom_z", "deck_offset_x")}); ref_p = P.report(r)["derived"]["plate_top_z"]
    # lev[k] = perturbed plate top - Astra's joint plate top; the shift is relative to that class's own unperturbed value
    res["leverage"]["current deck photos (plate_top_z shift vs that class's own unperturbed value)"] = {k: v + derived(p0)["plate_top_z"] - (ref_t if "tyre" in k else ref_p) for k, v in lev.items()}
    res["leverage"]["current deck photos reference values"] = {"tyre-anchored #3 #6": ref_t, "tape-anchored #5": ref_p}
    for k, v in lev.items(): print(" current", k, round(v - ((ref_t if "tyre" in k else ref_p) - derived(p0)["plate_top_z"]), 2))
    json.dump(res, open("../data/whatif.json", "w"), indent=1)
