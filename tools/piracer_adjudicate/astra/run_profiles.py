"""Profiles of each disputed (and agreed) dimension in Astra's toolchain, for all photos and each leave-one-photo-out subset.
Writes ../data/astra_profiles/<dim>__<subset>.json. Usage: python run_profiles.py [dim ...]   (cwd = this folder)"""
import os, sys, json, time
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from multiprocessing import Pool
from xastra import Problem, X_ASTRA, NP, NAMES, astra_poses, derived
import measure as M

OUT = "../data/astra_profiles"; os.makedirs(OUT, exist_ok=True)
G = lambda a, b, s: [round(v, 3) for v in np.arange(a, b + 1e-9, s)]
DIMS = {
    "wheel_width": ("fix", ["wheel_width"], G(14, 32, 1)),
    "rear_track": ("fix", ["rear_track"], G(134, 162, 2)),
    "plate_top_z": ("con", "plate_top_z", G(35, 104, 3)),
    "lens_z": ("con", "lens_z", G(94, 162, 4)),
    "rail_top_z": ("fix", ["rail_top_z"], G(17.5, 60, 2.5)),
    "tower_top_z": ("fix", ["tower_front_z", "tower_rear_z"], G(40, 85, 2.5)),
    "tub_bottom_z": ("fix", ["tub_bottom_z"], G(8, 40, 2)),
    "pin_rear_top_z": ("fix", ["pin_rear_top_z"], G(40, 85, 2.5)),
    "focal_px": ("fix", ["focal_px"], G(1220, 1390, 10)),
    "wheel_radius": ("fix", ["wheel_radius"], G(26, 32, 0.5)),
    "wheelbase": ("fix", ["wheelbase"], G(148, 164, 1)),
    "deck_pitch_deg": ("fix", ["deck_pitch_deg"], G(-6, 4, 1)),
}


def summarise(P, r, con=None):
    rep = P.report(r, con)
    return {"cost": rep["cost"], "cost_photo": rep["cost_photo"], "chi2_photo": rep["chi2_photo"], "chi2_prior": rep["chi2_prior"],
            "rms_mm": rep["rms_mm"], "n_res": rep["n_res"], "n_free": rep["n_free"], "at_bound": rep["at_bound"],
            "per_photo": {k: {"cost": v["cost"], "chi2": v["chi2"], "rms_mm": v["rms_mm"]} for k, v in rep["per_photo"].items()},
            "params": rep["params"], "derived": rep["derived"], "nfev": int(r.nfev), "status": int(r.status)}


def task(args):
    dim, omit = args
    kind, what, grid = DIMS[dim]
    keys = [k for k in M.OBS if k != omit]; P = Problem(keys=keys)
    t0 = time.time(); base = P.solve()                     # this subset's own free optimum
    b = summarise(P, base); cur = b["derived"][what] if kind == "con" else b["params"][what[0]]
    pts = {}
    order = sorted(grid, key=lambda v: abs(v - cur))
    up = sorted([v for v in grid if v >= cur]); dn = sorted([v for v in grid if v < cur], reverse=True)
    for seq in (up, dn):
        start = {"p": base.p, "poses": base.poses}
        for v in seq:
            if kind == "fix": r = P.solve(fixed={n: v for n in what}, start=start)
            else: r = P.solve(constraints={what: v}, start=start)
            pts[v] = summarise(P, r, None if kind == "fix" else {what: v}); start = {"p": r.p, "poses": r.poses}
    res = {"dim": dim, "omit": omit, "kind": kind, "what": what, "free_optimum": b, "free_value": cur,
           "points": [{"value": v, **pts[v]} for v in sorted(pts)], "seconds": time.time() - t0}
    json.dump(res, open(f"{OUT}/{dim}__{omit or 'all'}.json", "w"), indent=1)
    return dim, omit, round(time.time() - t0)


if __name__ == "__main__":
    dims = sys.argv[1:] or list(DIMS)
    tasks = [(d, o) for d in dims for o in [None] + list(M.OBS) if not os.path.exists(f"{OUT}/{d}__{o or 'all'}.json")]
    print(len(tasks), "tasks", flush=True)
    with Pool(int(os.environ.get("NPROC", 4))) as pool:
        for d, o, s in pool.imap_unordered(task, tasks):
            print(d, o, s, "s", flush=True)
