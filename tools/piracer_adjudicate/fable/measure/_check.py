import json, numpy as np
from xfit_car import Problem
for use in (("deck","ext","hub","tape"), ("deck","ext","hub")):
    P = Problem(use=use); r = P.solve(); rep = P.report(r.x)
    print(use, {k: round(v, 2) for k, v in rep["params"].items()}, {k: round(v, 1) for k, v in rep["derived"].items()}, "chi2", round(rep["chi2_photo"], 1), round(rep["chi2_prior"], 2), "rms mm", round(rep["rms_mm"], 2), "cost", round(r.cost, 2))
