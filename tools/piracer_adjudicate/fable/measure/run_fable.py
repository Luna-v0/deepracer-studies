"""Cross-scores and profiles in Fable's toolchain (fit_car on the 5 deck photos, fit_top on the nadir photo #9).
Writes ../../data/fable_xscore.json and ../../data/fable_profiles/*.json. cwd-independent."""
import os, sys, json, math
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
import xfit_car as XC
import xfit_top as XT

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data"); os.makedirs(os.path.join(DATA, "fable_profiles"), exist_ok=True)
STEMS = ["20261018_170057", "20261018_170235", "20261018_170240", "20261018_170244", "20261018_170248"]
# Parameter sets in Fable's fit_car parameterisation (bar frame origin = rear body pin, pitch nose-down +, rad)
FABLE_CAR = {"wheelbase": 156.0, "track_f": 144.0, "track_r": 139.0, "R": 30.0, "W": 27.0, "deck_dx": 6.0, "deck_dz": 52.0, "deck_pitch": 0.0}
ASTRA_CAR = {"wheelbase": 156.276, "track_f": 150.500, "track_r": 150.057, "R": 28.955, "W": 20.552, "deck_dx": 11.481, "deck_dz": 69.783,
             "deck_pitch": math.radians(0.9692)}   # Astra deck_pitch_deg -0.969 (its sign: negative = nose down) -> +0.0169 rad here
FABLE_TOP = {"wheelbase": 156.0, "track_f": 144.0, "track_r": 139.0, "R": 30.0, "W": 27.0, "pin_z": 49.48}
ASTRA_TOP = {"wheelbase": 156.276, "track_f": 150.500, "track_r": 150.057, "R": 28.955, "W": 20.552, "pin_z": 66.825, "pin_x": 11.093}
CONFIGS = {"default": dict(use=("deck", "ext", "hub", "tape")), "no_tape": dict(use=("deck", "ext", "hub")),
           "no_priors": dict(use=("deck", "ext", "hub", "tape"), priors=False), "tape_only_class": dict(use=("deck", "tape"))}


def car_summary(P, r, con=None):
    rep = P.report(r.x, con)
    return {"chi2_photo": rep["chi2_photo"], "chi2_prior": rep["chi2_prior"], "rms_mm": rep["rms_mm"], "n_obs": rep["n_obs"], "n_free": len(r.x),
            "params": rep["params"], "derived": rep["derived"],
            "per_photo": {s: {"chi2": d["chi2"], "rms_mm": d["rms_mm"], "by_type": {k: {"chi2": v["chi2"], "rms_mm": v["rms_mm"], "n": v["n"]} for k, v in d["by_type"].items()}} for s, d in rep["per_photo"].items()}}


def top_summary(P, r):
    rep = P.report(r); return {k: rep[k] for k in ("params", "by_type", "chi2_photo", "chi2_prior", "rms_mm", "n_obs", "camera_centre")}


def xscore():
    out = {"fit_car": {}, "fit_top": {}}
    subsets = {"free": {}, "fable_all": FABLE_CAR, "astra_all": ASTRA_CAR,
               "fable_wheels": {k: FABLE_CAR[k] for k in ("W", "track_f", "track_r")}, "astra_wheels": {k: ASTRA_CAR[k] for k in ("W", "track_f", "track_r")},
               "fable_deck": {k: FABLE_CAR[k] for k in ("deck_dz", "deck_pitch")}, "astra_deck": {k: ASTRA_CAR[k] for k in ("deck_dz", "deck_pitch")}}
    for cname, cfg in CONFIGS.items():
        for sname, fx in subsets.items():
            P = XC.Problem(**cfg); r = P.solve(fixed=fx, start={**XC.FC.P0, "R": 29.0, "W": 22.0, "deck_dz": 60.0})
            out["fit_car"][f"{cname}/{sname}"] = car_summary(P, r)
            s = out["fit_car"][f"{cname}/{sname}"]; print(cname, sname, round(s["chi2_photo"], 1), round(s["rms_mm"], 3), {k: round(v, 1) for k, v in s["derived"].items()}, flush=True)
    tsub = {"free": {}, "fable_all": FABLE_TOP, "astra_all": ASTRA_TOP, "fable_W": {"W": 27.0}, "astra_W": {"W": 20.552},
            "fable_pin": {"pin_z": 49.48}, "astra_pin": {"pin_z": 66.825}, "fable_wheels": {k: FABLE_TOP[k] for k in ("W", "track_f", "track_r")},
            "astra_wheels": {k: ASTRA_TOP[k] for k in ("W", "track_f", "track_r")}}
    for sname, fx in tsub.items():
        P = XT.Problem(); r = P.solve(fixed=fx); out["fit_top"][sname] = top_summary(P, r)
        s = out["fit_top"][sname]; print("top", sname, round(s["chi2_photo"], 2), round(s["rms_mm"], 3), {k: round(v, 2) for k, v in s["params"].items()}, flush=True)
    json.dump(out, open(os.path.join(DATA, "fable_xscore.json"), "w"), indent=1)


G = lambda a, b, s: [round(v, 4) for v in np.arange(a, b + 1e-9, s)]
CAR_DIMS = {"plate_top_z": ("con", G(35, 104, 3)), "lens_z": ("con", G(94, 162, 4)), "W": ("fix", G(10, 46, 2)), "R": ("fix", G(20, 34, 1)),
            "f": ("fix", G(7100, 7900, 50))}
TOP_DIMS = {"W": G(8, 34, 1), "pin_z": G(30, 90, 2.5), "f": G(7100, 7900, 50), "R": G(26, 33, 0.5)}


def car_profile(args):
    dim, cname, omit = args
    cfg = dict(CONFIGS[cname]); stems = [s for s in STEMS if s != omit]
    P = XC.Problem(stems=stems, **cfg); start = {**XC.FC.P0, "R": 29.0, "W": 22.0, "deck_dz": 60.0}
    base = P.solve(start=start); b = car_summary(P, base); kind, grid = CAR_DIMS[dim]
    cur = b["derived"][dim] if kind == "con" else b["params"][dim]; pts = {}
    for seq in (sorted(v for v in grid if v >= cur), sorted((v for v in grid if v < cur), reverse=True)):
        prev = None
        for v in seq:
            if kind == "fix":
                P.layout({dim: v}); x0 = P.x0({**start, **{k: b["params"][k] for k in b["params"] if k != dim}}) if prev is None else prev
                r = P.solve(fixed={dim: v}, xinit=x0); s = car_summary(P, r)
            else:
                P.layout({}); x0 = base.x if prev is None else prev
                r = P.solve(constraints={dim: v}, xinit=x0); s = car_summary(P, r, {dim: v})
            pts[v] = s; prev = r.x
    res = {"dim": dim, "config": cname, "omit": omit, "free_value": cur, "free_optimum": b, "points": [{"value": v, **pts[v]} for v in sorted(pts)]}
    json.dump(res, open(os.path.join(DATA, "fable_profiles", f"car_{dim}__{cname}__{omit or 'all'}.json"), "w"), indent=1)
    return dim, cname, omit


def top_profile(args):
    dim, use_name = args
    use = {"all": ("pins", "ext", "tape"), "no_tape": ("pins", "ext")}[use_name]
    P = XT.Problem(use=use); base = P.solve(); b = top_summary(P, base); cur = b["params"][dim]; pts = {}
    for seq in (sorted(v for v in TOP_DIMS[dim] if v >= cur), sorted((v for v in TOP_DIMS[dim] if v < cur), reverse=True)):
        prev = None
        for v in seq:
            r = P.solve(fixed={dim: v}, start={k: b["params"][k] for k in b["params"] if k != dim}) if prev is None else None
            if prev is not None:
                P.layout({dim: v}); from scipy.optimize import least_squares
                r = least_squares(P.residuals, prev, method="trf", x_scale="jac", max_nfev=3000); r.p = P.unpack(r.x)
            pts[v] = top_summary(P, r); prev = r.x
    res = {"dim": dim, "use": use_name, "free_value": cur, "free_optimum": b, "points": [{"value": v, **pts[v]} for v in sorted(pts)]}
    json.dump(res, open(os.path.join(DATA, "fable_profiles", f"top_{dim}__{use_name}.json"), "w"), indent=1)
    return dim, use_name


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("xscore", "all"): xscore()
    if what in ("profiles", "all"):
        tasks = [(d, c, None) for d in CAR_DIMS for c in ("default", "no_tape")] + [(d, "default", o) for d in ("plate_top_z", "lens_z", "W") for o in STEMS]
        tasks += [(d, "tape_only_class", None) for d in ("plate_top_z",)]
        with Pool(int(os.environ.get("NPROC", 2))) as pool:
            for t in pool.imap_unordered(car_profile, tasks): print("car", t, flush=True)
            for t in pool.imap_unordered(top_profile, [(d, u) for d in TOP_DIMS for u in ("all", "no_tape")]): print("top", t, flush=True)
