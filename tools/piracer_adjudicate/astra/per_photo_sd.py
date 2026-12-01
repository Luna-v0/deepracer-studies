"""Per-photo estimate of each dimension with its own formal 1-sigma (pose re-solved, other geometry at Astra's joint value,
soft_l1 weights, residual scale s2 of the 7-photo fit). Adds class splits for the deck (tape vs tyres) and the pins.
Writes ../data/astra_per_photo_sd.json"""
import json, os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from xastra import Problem, X_ASTRA, NP, NAMES, IDX, ALL, derived
import measure as M
pA = X_ASTRA[:NP]; S2 = 3.2211
def fixed_but(free):
    return {n: float(pA[i]) for i, n in enumerate(NAMES) if n not in free}
JOBS = {"wheel_width": (["wheel_width", "front_track", "rear_track"], "wheel_width"),
        "plate_top_z": (["deck_bottom_z", "deck_offset_x"], "deck_bottom_z"),
        "pin_rear_top_z": (["pin_rear_top_z", "rear_pin_x"], "pin_rear_top_z"),
        "rail_top_z": (["rail_top_z", "tub_width"], "rail_top_z"),
        "tower_top_z": (["tower_front_z", "tower_rear_z", "tower_span", "tower_front_offset", "tower_rear_offset"], "tower_front_z"),
        "tub_bottom_z": (["tub_bottom_z", "tub_width"], "tub_bottom_z")}
CLS = {"all": ALL, "tape+cad": ("cad", "tape"), "tyres+cad": ("cad", "tyres")}
out = {}
for dim, (free, par) in JOBS.items():
    out[dim] = {}
    for key in M.OBS:
        for cname, use in CLS.items():
            if cname != "all" and dim != "plate_top_z": continue
            if cname == "tape+cad" and not M.OBS[key]["tape"]: continue
            if dim == "tower_top_z":   # one shared tower height for this check
                pass
            P = Problem(keys=[key], use=use); r = P.solve(fixed=fixed_but(free))
            w = 1 / np.sqrt(np.sqrt(1 + (r.fun / 1.5) ** 2)); J = r.jac * w[:, None]
            cov = np.linalg.pinv(J.T @ J) * S2; j = P.free.index(IDX[par]); sd = float(np.sqrt(cov[j, j]))
            val = float(r.p[IDX[par]])
            if dim == "plate_top_z": val = derived(r.p)["plate_top_z"]
            if dim == "tower_top_z": val = 0.5 * (r.p[8] + r.p[9])
            out[dim][f"{key}/{cname}"] = {"value": val, "sd": sd, "at_bound": r.at_bound}
    print(dim, {k: f"{v['value']:.1f}+-{v['sd']:.1f}" for k, v in out[dim].items() if v["sd"] < 6 and not v["at_bound"]}, flush=True)
json.dump(out, open("../data/astra_per_photo_sd.json", "w"), indent=1)
