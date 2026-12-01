"""Per-photo (and per-observation-class) estimates of each disputed dimension in Astra's toolchain: one photo at a time,
its pose re-solved, every other dimension held at Astra's joint value. Writes ../data/astra_per_photo.json."""
import json, os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from xastra import Problem, X_ASTRA, NP, NAMES, ALL
import measure as M
pA = X_ASTRA[:NP]
def fixed_but(free, extra=None):
    d = {n: float(pA[i]) for i, n in enumerate(NAMES) if n not in free}; d.update(extra or {}); return d
JOBS = {  # dim -> (free params, constraint name or None, read-out)
    "wheel_width": (["wheel_width", "front_track", "rear_track"], "wheel_width"),
    "plate_top_z": (["deck_bottom_z", "deck_offset_x"], "plate_top_z"),
    "pin_rear_top_z": (["pin_rear_top_z", "rear_pin_x"], "pin_rear_top_z"),
    "rail_top_z": (["rail_top_z", "tub_width"], "rail_top_z"),
    "tower_top_z": (["tower_front_z", "tower_rear_z", "tower_span", "tower_front_offset", "tower_rear_offset"], "tower_top_z"),
    "tub_bottom_z": (["tub_bottom_z", "tub_width"], "tub_bottom_z"),
}
CLASSES = {"all": ALL, "tape+cad": ("cad", "tape"), "tyres+cad": ("cad", "tyres"), "tyres+pins": ("pins", "tyres", "hubs"),
           "pins+tape": ("pins", "tape"), "no_tyres": tuple(c for c in ALL if c != "tyres"), "no_tape": tuple(c for c in ALL if c != "tape")}
out = {}
for dim, (free, read) in JOBS.items():
    out[dim] = {}
    for key in M.OBS:
        for cname, use in CLASSES.items():
            P = Problem(keys=[key], use=use)
            extra = {"deck_pitch_deg": float(pA[NAMES.index("deck_pitch_deg")])}
            try:
                r = P.solve(fixed=fixed_but(free, extra))
            except Exception as e:
                continue
            rep = P.report(r); q = rep["params"]
            val = rep["derived"]["plate_top_z"] if read == "plate_top_z" else (0.5 * (q["tower_front_z"] + q["tower_rear_z"]) if read == "tower_top_z" else q[read])
            # did this photo/class constrain it at all? numerical check: value moved from Astra's or residual depends on it
            out[dim][f"{key}/{cname}"] = {"value": val, "chi2": rep["chi2_photo"], "n_res": rep["n_res"], "at_bound": rep["at_bound"], "rms_mm": rep["rms_mm"]}
    print(dim, {k: round(v["value"], 1) for k, v in out[dim].items() if k.endswith("/all")}, flush=True)
json.dump(out, open("../data/astra_per_photo.json", "w"), indent=1)
