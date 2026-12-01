import time
from xastra import Problem, X_ASTRA, NP
P = Problem()
for fx in ({"deck_bottom_z": 52.0}, {"wheel_width": 27.0}, {"rail_top_z": 50.0}):
    t = time.time(); r = P.solve(fixed=fx); rep = P.report(r)
    print(fx, round(time.time() - t, 1), "s nfev", r.nfev, "cost", round(rep["cost"], 2), "status", r.status)
