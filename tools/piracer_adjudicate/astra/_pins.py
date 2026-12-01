import numpy as np
import measure as M
from xastra import X_ASTRA, NP, astra_poses
p = X_ASTRA[:NP]; P = astra_poses()
fable = {"9": {"rear": (3278 / 5.78, 2888 / 5.78), "front": (3392 / 5.78, 6300 / 5.78)}}
for key in ["8", "9", "11", "12"]:
    o = M.OBS[key]; v = np.array(P[key])
    for nm, x, ztop, hgt in (("rear", p[5], p[7], 13.0), ("front", p[5] + 125.8, p[7] + 2, 15.0)):
        top = M.proj([x, 0, ztop], p, v, o)[0]; base = M.proj([x, 0, ztop - hgt], p, v, o)[0]; mid = M.proj([x, 0, ztop - hgt / 2], p, v, o)[0]
        pick = np.array(o["points"]["pin_r" if nm == "rear" else "pin_f"])
        ax = base - top; L = np.linalg.norm(ax); t = (pick - top) @ ax / L ** 2
        s = f"photo {key:>2} {nm:5s}: projected streak top {top.round(0)} -> base {base.round(0)} ({L:.0f} px); Astra pick at {t*hgt:+.1f} mm below the top along the pin"
        if key in fable:
            fp = np.array(fable[key][nm]); tf = (fp - top) @ ax / L ** 2; s += f"; Fable pick at {tf*hgt:+.1f} mm (perp offset {float((ax[0] * (fp - top)[1] - ax[1] * (fp - top)[0]) / L):+.1f} px)"
        print(s)
