"""The compared dimensions, read from each model's own piracer_params.yaml (never typed by hand).

Fable's yaml stores the deck pose (deck_dx/dz/pitch) and the lens hole in the adapter-bar frame; plate top and lens position
are derived with the same formulas as build_piracer.py (bar_to_car, plate top face 8 mm above the bar origin, the
PLATE_TOP constant in build_pi_stack). Astra's yaml stores them directly (dimensions.plate_top_z, camera_x/y/z).
"""
import json
import math
import os

TOOLS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FILES = {"fable": os.path.join(TOOLS, "piracer_model", "piracer_params.yaml"),
         "astra": os.path.join(TOOLS, "piracer_model_astra", "piracer_params.yaml")}
FABLE_PLATE_TOP_ABOVE_BAR = 8.0   # build_piracer.py build_pi_stack: PLATE_TOP = 8.0 (bar frame); derived.yaml deck_plate_top_z_mm agrees


def load_params(model):
    if model == "fable":
        import yaml
        raw = yaml.safe_load(open(FILES["fable"]))
        v = {k: (e["value"] if isinstance(e, dict) else e) for sec in ("car", "deck", "camera") for k, e in raw[sec].items()}
        a = v["deck_pitch"]; cp, sp = math.cos(a), math.sin(a)
        yb, zb = v["lens_y_bar"], v["lens_z_bar"]
        return {"source": FILES["fable"],
                "tyre_width": v["tyre_width"], "track_front": v["track_front"], "track_rear": v["track_rear"],
                "wheel_radius": v["wheel_radius"], "wheelbase": v["wheelbase"],
                "plate_top_z": v["deck_dz"] + FABLE_PLATE_TOP_ABOVE_BAR * cp,
                "lens_x": v["deck_dx"] + yb * cp + zb * sp, "lens_y": v["deck_dy"], "lens_z": v["deck_dz"] - yb * sp + zb * cp,
                "camera_pitch_deg": v["camera_pitch_deg"] + math.degrees(a)}
    raw = json.load(open(FILES["astra"]))     # JSON syntax is valid YAML 1.2 (see Astra's README)
    d = {k: e["value"] for k, e in raw["dimensions"].items()}
    return {"source": FILES["astra"],
            "tyre_width": d["wheel_width"], "track_front": d["front_track"], "track_rear": d["rear_track"],
            "wheel_radius": d["wheel_radius"], "wheelbase": d["wheelbase"],
            "plate_top_z": d["plate_top_z"], "lens_x": d["camera_x"], "lens_y": d["camera_y"], "lens_z": d["camera_z"],
            "camera_pitch_deg": d["camera_pitch_deg"]}
