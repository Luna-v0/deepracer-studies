"""Check that both scenes and both collision STLs are in base_link (rear-axle centre on the ground, x fwd, y left, z up, mm)
and that the key heights in the scenes match the params files.

    python3 -I scripts/frame_check.py      (needs analysis/{fable,astra}_objects.json from inspect_scene.py)
Writes analysis/frame_check.json and prints a table.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from params import load_params          # noqa: E402
from stl_io import read_stl, shells     # noqa: E402

ROOT = os.path.dirname(HERE)
TOOLS = os.path.dirname(ROOT)
STL = {"fable": os.path.join(TOOLS, "piracer_model", "out", "piracer_collision.stl"),
       "astra": os.path.join(TOOLS, "piracer_model_astra", "out", "piracer_collision.stl")}
WHEELS = {"fable": {"RL": ["rear_left_tyre"], "RR": ["rear_right_tyre"], "FL": ["front_left_tyre"], "FR": ["front_right_tyre"]},
          "astra": {k: [f"Tyre_{k}_rubber", f"Tyre_{k}_pin_spikes"] for k in ("RL", "RR", "FL", "FR")}}
PLATE = {"fable": "deck_plate", "astra": "PiMount_plate_exact_STL"}


def bbox(objs, names):
    lo = np.min([objs[n]["bbox_min"] for n in names], 0); hi = np.max([objs[n]["bbox_max"] for n in names], 0)
    return lo, hi


def wheel_table(lohi):
    t = {}
    for k, (lo, hi) in lohi.items():
        t[k] = {"x_c": (lo[0] + hi[0]) / 2, "y_c": (lo[1] + hi[1]) / 2, "z_min": lo[2], "radius": (hi[2] - lo[2]) / 2, "width": hi[1] - lo[1],
                "y_out": hi[1] if (lo[1] + hi[1]) > 0 else lo[1]}
    r = {"wheels": t,
         "rear_axle_x": (t["RL"]["x_c"] + t["RR"]["x_c"]) / 2, "front_axle_x": (t["FL"]["x_c"] + t["FR"]["x_c"]) / 2,
         "rear_mid_y": (t["RL"]["y_c"] + t["RR"]["y_c"]) / 2, "front_mid_y": (t["FL"]["y_c"] + t["FR"]["y_c"]) / 2,
         "rear_track": t["RL"]["y_c"] - t["RR"]["y_c"], "front_track": t["FL"]["y_c"] - t["FR"]["y_c"],
         "ground_min_z": min(w["z_min"] for w in t.values()),
         "overall_width_front": t["FL"]["y_out"] - t["FR"]["y_out"], "overall_width_rear": t["RL"]["y_out"] - t["RR"]["y_out"]}
    r["wheelbase"] = r["front_axle_x"] - r["rear_axle_x"]
    return r


def main():
    out = {}
    for m in ("fable", "astra"):
        d = json.load(open(os.path.join(ROOT, "analysis", f"{m}_objects.json")))
        objs = {o["name"]: o for o in d["objects"]}
        P = load_params(m)
        vis = wheel_table({k: bbox(objs, n) for k, n in WHEELS[m].items()})
        cam = objs["camera_link"]["loc_mm"]
        plate = objs[PLATE[m]]
        car = [o for o in d["objects"] if "bbox_min" in o and not o["hide_render"]
               and not any(c in ("99_STUDIO", "90_COLLISION", "Exploded_guides") for c in o["collections"])]
        lo = np.min([o["bbox_min"] for o in car], 0); hi = np.max([o["bbox_max"] for o in car], 0)
        # collision STL: four tyre shells = the four shells whose bottom is on z=0
        T = read_stl(STL[m]) * 1000.0
        sh = [(T[s].reshape(-1, 3).min(0), T[s].reshape(-1, 3).max(0), len(s)) for s in shells(T)]
        tyres = [s for s in sh if s[0][2] < 1.0 and s[2] > 20]
        lab = {}
        for s in tyres:
            k = ("F" if (s[0][0] + s[1][0]) / 2 > 50 else "R") + ("L" if (s[0][1] + s[1][1]) / 2 > 0 else "R"); lab[k] = (s[0], s[1])
        col = wheel_table(lab) if len(lab) == 4 else None
        allv = T.reshape(-1, 3)
        out[m] = {"scene_units": d["meta"]["unit_to_mm"], "scene_scale_length": d["meta"]["scale_length"],
                  "visual": vis, "camera_link_mm": cam, "plate_bbox_z": [plate["bbox_min"][2], plate["bbox_max"][2]],
                  "plate_top_mode_z": plate.get("z_top_mode"), "car_bbox_min": lo.tolist(), "car_bbox_max": hi.tolist(),
                  "collision": {"file": STL[m], "triangles": int(len(T)), "shells": len(sh), "bbox_min_mm": allv.min(0).tolist(),
                                "bbox_max_mm": allv.max(0).tolist(), "wheels": col},
                  "params": P}
    json.dump(out, open(os.path.join(ROOT, "analysis", "frame_check.json"), "w"), indent=1, default=float)

    def f(v): return f"{v:8.2f}"
    rows = [("ground contact z min (visual tyres)", lambda o: o["visual"]["ground_min_z"]),
            ("rear axle x (visual)", lambda o: o["visual"]["rear_axle_x"]),
            ("rear tyre-pair mid y (visual)", lambda o: o["visual"]["rear_mid_y"]),
            ("front tyre-pair mid y (visual)", lambda o: o["visual"]["front_mid_y"]),
            ("wheelbase (visual)", lambda o: o["visual"]["wheelbase"]),
            ("rear track (visual)", lambda o: o["visual"]["rear_track"]), ("front track (visual)", lambda o: o["visual"]["front_track"]),
            ("tyre width RL (visual bbox)", lambda o: o["visual"]["wheels"]["RL"]["width"]),
            ("tyre radius RL (visual bbox)", lambda o: o["visual"]["wheels"]["RL"]["radius"]),
            ("overall width front (visual)", lambda o: o["visual"]["overall_width_front"]),
            ("plate top z (scene bbox max)", lambda o: o["plate_bbox_z"][1]),
            ("lens x (camera_link)", lambda o: o["camera_link_mm"][0]), ("lens y (camera_link)", lambda o: o["camera_link_mm"][1]),
            ("lens z (camera_link)", lambda o: o["camera_link_mm"][2]),
            ("collision: ground z min", lambda o: o["collision"]["bbox_min_mm"][2]),
            ("collision: rear axle x", lambda o: o["collision"]["wheels"]["rear_axle_x"]),
            ("collision: rear mid y", lambda o: o["collision"]["wheels"]["rear_mid_y"]),
            ("collision: rear track", lambda o: o["collision"]["wheels"]["rear_track"]),
            ("collision: tyre width RL", lambda o: o["collision"]["wheels"]["wheels"]["RL"]["width"]),
            ("collision: top z", lambda o: o["collision"]["bbox_max_mm"][2]),
            ("collision: shells", lambda o: o["collision"]["shells"])]
    print(f"{'':40s} {'fable':>8s} {'astra':>8s}")
    for name, fn in rows:
        print(f"{name:40s} {f(fn(out['fable']))} {f(fn(out['astra']))}")
    print("params:", {m: {k: round(v, 2) for k, v in out[m]["params"].items() if not isinstance(v, str)} for m in out})


if __name__ == "__main__":
    main()
