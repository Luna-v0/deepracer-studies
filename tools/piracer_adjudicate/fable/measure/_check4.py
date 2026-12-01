from xfit_top import Problem
for use in (("pins", "ext", "tape"), ("pins", "tape"), ("pins", "ext")):
    P = Problem(use=use); r = P.solve(); rep = P.report(r)
    print(use, {k: round(v, 2) for k, v in rep["params"].items()}, "chi2", round(rep["chi2_photo"], 2), "rms mm", round(rep["rms_mm"], 3), {k: round(v["rms_mm"], 3) for k, v in rep["by_type"].items()}, [round(c) for c in rep["camera_centre"]])
