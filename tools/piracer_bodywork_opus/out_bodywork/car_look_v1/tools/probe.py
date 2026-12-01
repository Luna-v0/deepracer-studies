"""Print the anchors and arch needs of a variant. run_blender.sh tools/probe.py <blend> -- <variant_dir>"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, numpy as np
import carlib as L, kit as K
vdir = sys.argv[sys.argv.index("--") + 1]
params = json.load(open(os.path.join(vdir, "piracer_params.yaml")))
objs = L.extract_car(spacing=3.0)
A = K.anchors(objs, params)
cl = bpy.data.objects["camera_link"]; co = bpy.data.objects["camera_optical_frame"]
print("CAMLINK", [list(r) for r in cl.matrix_world.to_3x3()])
print("CAMOPT", [list(r) for r in co.matrix_world.to_3x3()])
for k, v in A.items():
    if k not in ("tyres", "deck_B2V"):
        print("A", k, np.round(v, 2).tolist() if isinstance(v, list) else round(v, 2) if isinstance(v, float) else v)
for w, t in A["tyres"].items():
    print("TYRE", w, {k: np.round(v, 2).tolist() if isinstance(v, list) else round(v, 2) for k, v in t.items()})
need = K.arch_needs(A)
for k, v in need.items():
    print("ARCH", k, {kk: round(vv, 1) for kk, vv in v.items() if kk != "pts"})
cls = {}
for n, o in objs.items():
    cls.setdefault(o["cls"], []).append(n)
print("CLASSES", {k: len(v) for k, v in cls.items()}, "samples", sum(len(o["S"]) for o in objs.values()))
print("MOUNT", cls.get("mount"))
# hard parts above the plate level
for n, o in objs.items():
    if o["cls"] == "hard" and o["hi"][2] > 70:
        print("HARD_HIGH", n, np.round(o["lo"], 1).tolist(), np.round(o["hi"], 1).tolist())
