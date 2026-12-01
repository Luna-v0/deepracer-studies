"""Adjudicate helper: run Fable's own find_mm_ticks once per tape photo and save the runs (so profiles do not re-decode 64 MP JPEGs)."""
import os, pickle, yaml
from tape import find_mm_ticks
HERE = os.path.dirname(os.path.abspath(__file__))
tp = yaml.safe_load(open(os.path.join(HERE, "tape_picks.yaml")))
out = {}
for s, c in tp.items():
    runs = find_mm_ticks(s, c["p0"], c["p1"], c.get("px_per_cm", 180.0), debug=True)
    out[s] = [(xy, idx) for xy, idx in runs]
    print(s, "runs", len(runs), "ticks", [len(i) for _, i in runs])
pickle.dump(out, open(os.path.join(HERE, "..", "..", "data", "fable_tape_runs.pkl"), "wb"))
