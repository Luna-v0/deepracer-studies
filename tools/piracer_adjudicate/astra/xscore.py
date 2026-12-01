"""Score Fable's values for the disputed dimensions in Astra's toolchain (poses, focal and every other parameter re-solved).
Writes ../data/astra_xscore.json."""
import json, os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from xastra import Problem
F = {"wheels": {"wheel_width": 27.0, "front_track": 144.0, "rear_track": 139.0}, "W_only": {"wheel_width": 27.0},
     "deck": {"deck_bottom_z": 52.0, "deck_pitch_deg": 0.0}, "rail": {"rail_top_z": 50.0}, "towers": {"tower_front_z": 52.0, "tower_rear_z": 52.0},
     "tub": {"tub_bottom_z": 28.0}, "pin": {"pin_rear_top_z": 49.48}}
H = {"astra_free": {}}
for k, v in F.items(): H["fable_" + k] = v
H["fable_disputed"] = {**F["wheels"], **F["deck"], **F["rail"], **F["towers"], **F["tub"]}
H["fable_disputed+pin"] = {**H["fable_disputed"], **F["pin"]}
H["fable_all"] = {**H["fable_disputed+pin"], "wheelbase": 156.0, "wheel_radius": 30.0, "rear_pin_x": 9.1, "deck_offset_x": -3.1}


def main():
    out = {}
    for name, fx in H.items():
        P = Problem(); r = P.solve(fixed=fx); rep = P.report(r)
        out[name] = {"fixed": fx, "cost": rep["cost"], "cost_photo": rep["cost_photo"], "chi2_photo": rep["chi2_photo"], "chi2_prior": rep["chi2_prior"], "rms_mm": rep["rms_mm"],
                     "per_photo": {k: {"rms_mm": v["rms_mm"], "cost": v["cost"], "chi2": v["chi2"], "features": v["features"]} for k, v in rep["per_photo"].items()},
                     "params": rep["params"], "derived": rep["derived"], "at_bound": rep["at_bound"]}
        print(f"{name:20s} cost {rep['cost']:8.1f} photo-cost {rep['cost_photo']:8.1f} chi2 {rep['chi2_photo']:8.1f} rms {rep['rms_mm']:.3f} mm |",
              " ".join(f"{k}:{v['rms_mm']:.2f}" for k, v in rep["per_photo"].items()), "| f", round(rep["params"]["focal_px"], 1), "plate", round(rep["derived"]["plate_top_z"], 1), r.at_bound)
    json.dump(out, open("../data/astra_xscore.json", "w"), indent=1)


if __name__ == "__main__":
    main()
