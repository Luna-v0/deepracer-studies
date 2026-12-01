import numpy as np
from xfit_car import Problem
def show(tag, P, r):
    rep = P.report(r.x); p = rep["params"]
    pp = {s[-4:]: {k: round(v["rms_mm"], 2) for k, v in d["by_type"].items()} for s, d in rep["per_photo"].items()}
    print(f"{tag:42s} dz {p['deck_dz']:6.1f} pitch {p['deck_pitch']:+.3f} plate {rep['derived']['plate_top_z']:5.1f} lens {rep['derived']['lens_z']:5.1f} f {p['f']:6.0f} R {p['R']:5.1f} W {p['W']:5.1f} chi2 {rep['chi2_photo']:7.1f}  {pp}")
tapestems = ["20261018_170235", "20261018_170248", "20261018_170244"]
for s in tapestems:
    P = Problem(stems=[s], use=("deck", "tape")); r = P.solve(fixed={"wheelbase": 156, "track_f": 152, "track_r": 147.4, "R": 29.8, "W": 18.6}); show("tape only " + s, P, r)
    P = Problem(stems=[s], use=("deck", "tape"), tape_z=2.0); r = P.solve(fixed={"wheelbase": 156, "track_f": 152, "track_r": 147.4, "R": 29.8, "W": 18.6}); show("tape only z=2 " + s, P, r)
P = Problem(use=("deck", "tape")); r = P.solve(fixed={"wheelbase": 156, "track_f": 152, "track_r": 147.4, "R": 29.8, "W": 18.6}); show("tape only, 3 photos", P, r)
P = Problem(use=("deck", "ext", "hub", "tape")); r = P.solve(fixed={"R": 29.8}); show("all, R fixed 29.8", P, r)
P = Problem(use=("deck", "ext", "hub", "tape")); r = P.solve(fixed={"R": 29.8, "W": 18.6}); show("all, R 29.8 W 18.6", P, r)
for s in ["20261018_170235", "20261018_170248", "20261018_170244", "20261018_170057", "20261018_170240"]:
    P = Problem(stems=[s], use=("deck", "ext", "hub")); r = P.solve(fixed={"wheelbase": 156, "track_f": 152, "track_r": 147.4, "R": 29.8, "W": 18.6}); show("wheels only " + s, P, r)
