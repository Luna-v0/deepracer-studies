"""Derived quantities from piracer_params.yaml: camera pose in base_link, overall size, and a draft genesis-style parameter block.

Usage: uv run python measure/derive.py  -> out/derived.yaml, out/genesis_params_draft.yaml (nothing is written into genesis)
"""
from __future__ import annotations

import math
import os

import yaml

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, ".."); OUT = os.path.join(ROOT, "out")


def main():
    raw = yaml.safe_load(open(os.path.join(ROOT, "piracer_params.yaml")))
    P = {k: v["value"] for s in raw.values() for k, v in s.items()}; S = {k: v["sd"] for s in raw.values() for k, v in s.items()}
    p = P["deck_pitch"]; cp, sp = math.cos(p), math.sin(p)
    lens_x = P["deck_dx"] + P["lens_y_bar"] * cp + P["lens_z_bar"] * sp
    lens_z = P["deck_dz"] - P["lens_y_bar"] * sp + P["lens_z_bar"] * cp
    lens_y = P["deck_dy"]
    pitch = P["camera_pitch_deg"] + math.degrees(p)
    sd_x = math.hypot(S["deck_dx"], P["lens_z_bar"] * S["deck_pitch"]); sd_z = math.hypot(S["deck_dz"], P["lens_y_bar"] * S["deck_pitch"])
    upright_top_z = P["deck_dz"] + 89.51; overall_len = (P["deck_dx"] + 215.33 + 1.6) - (-49 - 2.5)
    derived = {
        "camera_lens_base_link_m": {"x": round(lens_x / 1000, 4), "y": round(lens_y / 1000, 4), "z": round(lens_z / 1000, 4),
                                    "sd_x": round(sd_x / 1000, 4), "sd_z": round(sd_z / 1000, 4), "note": "rear-axle origin on the ground; x forward"},
        "camera_pitch_down_deg": {"value": round(pitch, 1), "sd": round(math.hypot(S["camera_pitch_deg"], math.degrees(S["deck_pitch"])), 1)},
        "camera_ahead_of_front_axle_mm": round(lens_x - P["wheelbase"], 1),
        "overall_length_mm": {"value": round(overall_len, 1), "note": "rear bumper posts to the upright's top edge; the tyres end at x=+186"},
        "overall_width_mm": {"value": round(P["track_front"] + P["tyre_width"], 1), "note": "outer tyre to outer tyre, front"},
        "overall_height_mm": {"value": round(upright_top_z, 1), "note": "top edge of the camera upright"},
        "deck_plate_top_z_mm": round(P["deck_dz"] + 8.0, 1), "hat_top_z_mm": round(P["deck_dz"] + 8 + 11 + 1.4 + 20 + 1.6, 1),
        "onboard_calibration_2026_10_16": {"lens_height_m": 0.135, "pitch_deg": 12.3, "note": "realtrack found it reads lengths 16-27% short; this model is independent"},
    }
    yaml.safe_dump(derived, open(os.path.join(OUT, "derived.yaml"), "w"), sort_keys=False)
    # genesis-style block (deepracer_genesis.physics.limits + configs.cfgs names). The sim camera looks CAMERA_LINK_TILT_DEG - camera_pitch_deg below horizontal.
    g = {
        "limits": {"WHEELBASE_M": round(P["wheelbase"] / 1000, 4), "FRONT_TRACK_M": round(P["track_front"] / 1000, 4),
                   "REAR_TRACK_M": round(P["track_rear"] / 1000, 4), "WHEEL_RADIUS_M": round(P["wheel_radius"] / 1000, 4), "TYRE_WIDTH_M": round(P["tyre_width"] / 1000, 4)},
        "urdf_joint_origins_m": {
            "base_link_joint.xyz": [0, 0, round(P["ground_clearance"] / 1000, 4)],
            "rear_wheel_joint.xyz": [0.0, f"+-{round(P['track_rear'] / 2000, 4)}", round((P["wheel_radius"] - P["ground_clearance"]) / 1000, 4)],
            "steering_hinge_joint.xyz": [round(P["wheelbase"] / 1000, 4), f"+-{round((P['track_front'] / 2 - P['hinge_inset']) / 1000, 4)}", round((P["wheel_radius"] - P["ground_clearance"]) / 1000, 4)],
            "camera_joint.xyz (chassis -> camera_link)": [round(lens_x / 1000, 4), round(lens_y / 1000, 4), round((lens_z - P["ground_clearance"]) / 1000, 4)],
            "camera_joint.rpy": [0, round(math.radians(pitch), 4), 0],
            "note": "genesis's chassis origin sits mid-wheelbase at z=0.0232; these use base_link at the rear axle on the ground instead (state it when porting)"},
        "vision": {"camera_pitch_deg": round(15.0 - pitch, 1), "camera_tilt_deg (EnvSpec, total below horizontal)": round(pitch, 1),
                   "camera_res": [160, 120], "camera_fov": "unknown for the Pi camera module; the 10-16 calibration fitted F=600 px on the fisheye"},
        "car": {"mass_kg": "PLACEHOLDER 1.1 (not measured; a bare R7 buggy ~0.7 kg + Pi/HAT/deck ~0.25 + battery ~0.1)",
                "max_steering_deg": "not measured (R7 lock looks ~25 deg in #9)"},
    }
    yaml.safe_dump(g, open(os.path.join(OUT, "genesis_params_draft.yaml"), "w"), sort_keys=False)
    print(yaml.safe_dump(derived, sort_keys=False)); print(yaml.safe_dump(g, sort_keys=False))


if __name__ == "__main__":
    main()
