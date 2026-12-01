import numpy as np
from xfit_car import Problem
def show(tag, P, r):
    rep = P.report(r.x); p = rep["params"]
    pp = {s[-4:]: {k: round(v["rms_mm"], 2) for k, v in d["by_type"].items()} for s, d in rep["per_photo"].items()}
    print(f"{tag:40s} dz {p['deck_dz']:6.1f} dx {p['deck_dx']:5.1f} pitch {p['deck_pitch']:+.3f} plate {rep['derived']['plate_top_z']:5.1f} lens {rep['derived']['lens_z']:5.1f} f {p['f']:6.0f} chi2 {rep['chi2_photo']:7.1f} {pp}")
W = {"wheelbase": 156, "track_f": 152, "track_r": 147.4, "R": 29.8, "W": 18.6}
for pitch in (0.0, 0.017):
    print("--- pitch", pitch)
    for s in ["20261018_170235", "20261018_170248", "20261018_170244"]:
        for tz in (0.0, 2.0):
            P = Problem(stems=[s], use=("deck", "tape"), tape_z=tz); r = P.solve(fixed={**W, "deck_pitch": pitch}); show(f"tape only z={tz} {s}", P, r)
    for s in ["20261018_170235", "20261018_170248", "20261018_170244", "20261018_170057", "20261018_170240"]:
        P = Problem(stems=[s], use=("deck", "ext", "hub")); r = P.solve(fixed={**W, "deck_pitch": pitch}); show("wheels only " + s, P, r)
