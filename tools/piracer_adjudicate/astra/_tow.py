import json, numpy as np
from xastra import Problem, X_ASTRA, NP, NAMES, IDX
pA = X_ASTRA[:NP]
d = json.load(open("../data/astra_per_photo_sd.json"))
for key in ["8", "9", "11", "12"]:
    P = Problem(keys=[key]); fx = {n: float(pA[i]) for i, n in enumerate(NAMES) if n not in ("tower_front_z", "tower_rear_z")}
    r = P.solve(fixed=fx); w = 1 / np.sqrt(np.sqrt(1 + (r.fun / 1.5) ** 2)); J = r.jac * w[:, None]; cov = np.linalg.pinv(J.T @ J) * 3.2211
    jf, jr = P.free.index(IDX["tower_front_z"]), P.free.index(IDX["tower_rear_z"]); g = np.zeros(len(r.x)); g[jf] = g[jr] = 0.5
    v = 0.5 * (r.p[8] + r.p[9]); sd = float(np.sqrt(g @ cov @ g))
    print(key, "front", round(r.p[8], 1), "rear", round(r.p[9], 1), "mean", round(v, 1), "+-", round(sd, 1))
    d["tower_top_z"][f"{key}/all"] = {"value": float(v), "sd": sd, "at_bound": r.at_bound, "note": "only the two tower heights free"}
json.dump(d, open("../data/astra_per_photo_sd.json", "w"), indent=1)
