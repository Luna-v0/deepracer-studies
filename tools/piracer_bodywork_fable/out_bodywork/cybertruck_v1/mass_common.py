"""Common-basis print mass of the real_car_v2 parts (PETG 1.27 g/cm3, 0.4 mm line, 4 perimeters, 0.2 mm layers, 4+4 skins, 20 % infill,
+ 11.44 g hardware) with the round-3 voxel method: the functions voxelise / shift_and / common_mass are taken unchanged from
../car_look_v1/verify_exports.py (read-only). Also re-reads every STL: triangles, bbox vs the 180 mm bed, watertightness.
Usage: python3 mass_common.py <folder with stl/> [...]   -> writes mass_common.json in each folder."""
import os, sys, json, struct
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(os.path.dirname(HERE), "car_look_v1", "verify_exports.py")).read()
a = src.index("def read_stl"); b = src.index("def orientation")
ns = {"np": np, "struct": struct, "os": os}
exec(src[a:b], ns)
HW = 11.44

for folder in sys.argv[1:]:
    out = {}; tot_solid = tot_common = 0.0
    for f in sorted(os.listdir(os.path.join(folder, "stl"))):
        P, err = ns["read_stl"](os.path.join(folder, "stl", f))
        if P is None:
            out[f] = dict(error=err); continue
        A = ns["analyse"](P)
        frac = ns["common_mass"](P)
        solid = A["volume_cm3"] * 1.27
        rec = dict(triangles=A["triangles"], size=A["size"], fits_180=bool(max(A["size"]) <= 180.0), volume_cm3=A["volume_cm3"], watertight=A["watertight"],
                   edges_not_shared_twice=A["edges_not_shared_twice"], degenerate=A["degenerate"], solid_g=round(solid, 1),
                   material_fraction=round(frac, 3), common_g=round(solid * frac, 1), bodywork=not f.startswith("CAM_BRACKET"))
        out[f] = rec
        if rec["bodywork"]:
            tot_solid += solid; tot_common += solid * frac
        print(folder, f, rec, flush=True)
    out["_total"] = dict(body_solid_g=round(tot_solid, 1), body_common_g=round(tot_common, 1), hardware_g=HW,
                         common_basis_total_g=round(tot_common + HW, 1), solid_total_g=round(tot_solid + HW, 1),
                         cam_bracket_common_g=out.get("CAM_BRACKET.stl", {}).get("common_g"))
    print(folder, "TOTAL", out["_total"], flush=True)
    json.dump(out, open(os.path.join(folder, "mass_common.json"), "w"), indent=1)
