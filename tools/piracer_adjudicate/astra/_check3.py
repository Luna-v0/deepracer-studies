import numpy as np
from xastra import Problem, X_ASTRA, NP, NAMES, IDX
pA = X_ASTRA[:NP]
def fixall_but(free, extra=None):
    d = {n: float(pA[i]) for i, n in enumerate(NAMES) if n not in free}; d.update(extra or {}); return d
FREE = ["pin_rear_top_z", "rear_pin_x", "tower_front_z", "tower_rear_z", "rail_top_z", "tub_bottom_z", "tub_width", "shock_lower_z"]
for keys, use in [(["9"], ("pins", "tape")), (["9"], ("pins", "towers", "rails", "tape")), (["9"], ("pins", "tyres")), (["9"], ("pins", "towers", "rails", "tyres")),
                  (["8"], ("pins", "towers", "rails", "tyres")), (["11"], ("pins", "towers", "rails", "tyres", "hubs")), (["12"], ("pins", "towers", "rails", "tyres", "hubs")),
                  (["8", "9", "11", "12"], ("pins", "towers", "rails", "tyres", "hubs", "tape", "shocks"))]:
    P = Problem(keys=keys, use=use); r = P.solve(fixed=fixall_but([n for n in FREE]))
    rep = P.report(r); q = rep["params"]
    print(keys, use, " pin", round(q["pin_rear_top_z"], 1), "towerF/R", round(q["tower_front_z"], 1), round(q["tower_rear_z"], 1), "rail", round(q["rail_top_z"], 1), "tub_bot", round(q["tub_bottom_z"], 1), "chi2", round(rep["chi2_photo"], 1), {k: round(v["rms_mm"], 2) for k, v in rep["per_photo"].items()}, r.at_bound)
