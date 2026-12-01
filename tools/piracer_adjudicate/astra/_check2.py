import numpy as np
from xastra import Problem, X_ASTRA, NP, NAMES, IDX
pA = X_ASTRA[:NP]
def fixall_but(free, extra=None):
    d = {n: float(pA[i]) for i, n in enumerate(NAMES) if n not in free}; d.update(extra or {}); return d
for pitch in (0.0, -0.97):
    print("--- deck pitch deg", pitch)
    for keys, use, tz in [(["5"], ("cad", "tape"), 2.0), (["5"], ("cad", "tape"), 0.0), (["5"], ("cad", "tyres"), 2.0), (["3"], ("cad", "tyres"), 2.0), (["6"], ("cad", "tyres"), 2.0), (["3", "5", "6"], ("cad", "tyres", "tape"), 2.0)]:
        P = Problem(keys=keys, use=use, tape_z=tz); r = P.solve(fixed=fixall_but(["deck_bottom_z", "deck_offset_x"], {"deck_pitch_deg": pitch}))
        rep = P.report(r)
        print(keys, use, "tape_z", tz, "deck_bottom", round(rep["params"]["deck_bottom_z"], 1), "plate", round(rep["derived"]["plate_top_z"], 1), "lens", round(rep["derived"]["lens_z"], 1), "dx", round(rep["params"]["deck_offset_x"], 1), "chi2", round(rep["chi2_photo"], 1), {k: round(v["rms_mm"], 2) for k, v in rep["per_photo"].items()}, r.at_bound)
