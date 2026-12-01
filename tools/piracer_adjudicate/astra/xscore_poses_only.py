"""Variant of xscore.py: only the photo poses (and tape poses) are re-solved; all geometry and the focal length stay at
Astra's values except the disputed dimensions set to Fable's. Appends to ../data/astra_xscore.json under 'poses_only'."""
import json, os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from xastra import Problem, X_ASTRA, NP, NAMES
from xscore import H
pA = X_ASTRA[:NP]; out = json.load(open("../data/astra_xscore.json")); out["poses_only"] = {}
for name, fx in H.items():
    allfix = {n: float(pA[i]) for i, n in enumerate(NAMES)}; allfix.update(fx)
    P = Problem(); r = P.solve(fixed=allfix); rep = P.report(r)
    out["poses_only"][name] = {"cost": rep["cost"], "rms_mm": rep["rms_mm"], "per_photo": {k: {"rms_mm": v["rms_mm"], "cost": v["cost"]} for k, v in rep["per_photo"].items()}}
    print(f"{name:20s} cost {rep['cost']:8.1f} rms {rep['rms_mm']:.3f} |", " ".join(f"{k}:{v['rms_mm']:.2f}" for k, v in rep["per_photo"].items()))
json.dump(out, open("../data/astra_xscore.json", "w"), indent=1)
