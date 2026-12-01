import math
from xfit_car import Problem
def show(tag, P, r):
    rep = P.report(r.x); p = rep["params"]
    pp = {s[-4:]: {k: round(v["rms_mm"], 2) for k, v in d["by_type"].items()} for s, d in rep["per_photo"].items()}
    print(f"{tag:46s} dz {p['deck_dz']:6.1f} pitch {math.degrees(p['deck_pitch']):+6.2f} roll {math.degrees(p.get('deck_roll',0)):+6.2f} deg plate {rep['derived']['plate_top_z']:5.1f} lens {rep['derived']['lens_z']:5.1f} f {p['f']:6.0f} R {p['R']:5.1f} W {p['W']:5.1f} chi2 {rep['chi2_photo']:7.1f} {pp}")
Wf = {"wheelbase": 156, "track_f": 152, "track_r": 147.4, "R": 29.8, "W": 18.6}
for s in ["20261018_170235", "20261018_170248", "20261018_170244"]:
    for roll in (False, True):
        P = Problem(stems=[s], use=("deck", "tape"), free_roll=roll); r = P.solve(fixed={**Wf, "deck_pitch": 0.0}); show(f"tape only roll={'free' if roll else 0} {s}", P, r)
for roll in (False, True):
    P = Problem(free_roll=roll); r = P.solve(start={"R": 29, "W": 22, "deck_dz": 60}); show(f"all classes, roll {'free' if roll else 0}", P, r)
    P = Problem(free_roll=roll); r = P.solve(fixed={"R": 29.8}, start={"W": 22, "deck_dz": 60}); show(f"all classes R=29.8, roll {'free' if roll else 0}", P, r)
