import json, numpy as np
from xastra import Problem, X_ASTRA, NP, NAMES, derived
P = Problem(); P.layout({}); z = P.z0({"p": X_ASTRA[:NP], "poses": __import__('xastra').astra_poses()})
import measure as M
r0 = M.residual(X_ASTRA, list(M.OBS)); r1 = P.residual(z)
print("same residuals:", np.allclose(np.sort(r0), np.sort(r1)), len(r0), len(r1))
r = P.solve(); rep = P.report(r)
print("refit cost", rep["cost"], "rms mm", round(rep["rms_mm"], 3), {k: round(v["rms_mm"], 3) for k, v in rep["per_photo"].items()})
print({k: round(rep["params"][k], 2) for k in ["wheel_width", "front_track", "rear_track", "deck_bottom_z", "rail_top_z", "tower_front_z", "tub_bottom_z", "pin_rear_top_z", "focal_px"]}, {k: round(v, 1) for k, v in rep["derived"].items()})
