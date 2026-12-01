"""Deck height from one anchor at a time in Fable's fit_car: deck pseudo-observations + tape only, or + tyre extremes/hubs only,
per photo, wheel geometry at Fable's fit_top values, deck pitch 0; plus the diagnostic deck-roll run (not in Fable's model).
Writes ../../data/class_split_fable.json"""
import json, math, os
from xfit_car import Problem
W = {"wheelbase": 156, "track_f": 152, "track_r": 147.4, "R": 29.8, "W": 18.6}; out = {}
for s in ["20261018_170235", "20261018_170248", "20261018_170244"]:
    for roll in (False, True):
        P = Problem(stems=[s], use=("deck", "tape"), free_roll=roll); r = P.solve(fixed={**W, "deck_pitch": 0.0}); q = P.report(r.x)
        out[f"{s}/tape/roll_{'free' if roll else 0}"] = {"plate_top_z": q["derived"]["plate_top_z"], "lens_z": q["derived"]["lens_z"], "roll_deg": math.degrees(q["params"].get("deck_roll", 0.0)), "chi2": q["chi2_photo"]}
for s in ["20261018_170235", "20261018_170248", "20261018_170244", "20261018_170057", "20261018_170240"]:
    P = Problem(stems=[s], use=("deck", "ext", "hub")); r = P.solve(fixed={**W, "deck_pitch": 0.0}); q = P.report(r.x)
    out[f"{s}/tyres"] = {"plate_top_z": q["derived"]["plate_top_z"], "lens_z": q["derived"]["lens_z"], "chi2": q["chi2_photo"]}
for roll in (False, True):
    P = Problem(free_roll=roll); r = P.solve(start={"R": 29, "W": 22, "deck_dz": 60}); q = P.report(r.x)
    out[f"all_classes/roll_{'free' if roll else 0}"] = {"plate_top_z": q["derived"]["plate_top_z"], "lens_z": q["derived"]["lens_z"], "R": q["params"]["R"], "W": q["params"]["W"],
                                                        "roll_deg": math.degrees(q["params"].get("deck_roll", 0.0)), "pitch_deg": math.degrees(q["params"]["deck_pitch"]), "chi2": q["chi2_photo"]}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "class_split_fable.json"), "w"), indent=1)
[print(k, {a: round(b, 2) for a, b in v.items()}) for k, v in out.items()]
