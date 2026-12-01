"""Deck height from one anchor at a time in Astra's toolchain: deck CAD + tape only, deck CAD + tyres only (per photo,
pose re-solved, wheel geometry and focal at Astra's joint values, deck pitch fixed). Writes ../data/class_split_astra.json"""
import json
from xastra import Problem, X_ASTRA, NP, NAMES
pA = X_ASTRA[:NP]; out = {}
for pitch in (0.0, float(pA[NAMES.index("deck_pitch_deg")])):
    for keys, use, tz in [(["5"], ("cad", "tape"), 2.0), (["5"], ("cad", "tape"), 0.0), (["3"], ("cad", "tyres"), 2.0), (["5"], ("cad", "tyres"), 2.0), (["6"], ("cad", "tyres"), 2.0)]:
        fx = {n: float(pA[i]) for i, n in enumerate(NAMES) if n not in ("deck_bottom_z", "deck_offset_x")}; fx["deck_pitch_deg"] = pitch
        P = Problem(keys=keys, use=use, tape_z=tz); r = P.solve(fixed=fx); q = P.report(r)
        out[f"pitch{pitch:+.2f}/#{keys[0]}/{'+'.join(use)}/tape_z{tz}"] = {"plate_top_z": q["derived"]["plate_top_z"], "lens_z": q["derived"]["lens_z"], "rms_mm": q["rms_mm"]}
json.dump(out, open("../data/class_split_astra.json", "w"), indent=1); [print(k, {a: round(b, 1) for a, b in v.items()}) for k, v in out.items()]
