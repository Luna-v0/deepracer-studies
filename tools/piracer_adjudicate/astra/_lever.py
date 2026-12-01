import numpy as np
from xastra import Problem, X_ASTRA, NP, NAMES
pA = X_ASTRA[:NP]
def fix_but(free, extra):
    d = {n: float(pA[i]) for i, n in enumerate(NAMES) if n not in free}; d.update(extra); return d
base = {n: float(pA[NAMES.index(n)]) for n in ["wheel_radius", "front_track", "rear_track", "wheelbase", "wheel_width", "focal_px"]}
for tag, ch in [("astra", {}), ("R-1", {"wheel_radius": base["wheel_radius"] - 1}), ("R+1", {"wheel_radius": base["wheel_radius"] + 1}),
                ("tracks-2%", {"front_track": base["front_track"] * .98, "rear_track": base["rear_track"] * .98}),
                ("wheelbase-2%", {"wheelbase": base["wheelbase"] * .98}), ("W 27", {"wheel_width": 27.0}), ("f-2%", {"focal_px": base["focal_px"] * .98})]:
    row = []
    for keys, use in [(["3"], ("cad", "tyres")), (["5"], ("cad", "tyres")), (["6"], ("cad", "tyres")), (["5"], ("cad", "tape"))]:
        P = Problem(keys=keys, use=use); r = P.solve(fixed=fix_but(["deck_bottom_z", "deck_offset_x"], {"deck_pitch_deg": -0.97, **ch}))
        row.append(round(P.report(r)["derived"]["plate_top_z"], 1))
    print(f"{tag:14s} plate top from tyres #3 #5 #6 / tape #5:", row)
