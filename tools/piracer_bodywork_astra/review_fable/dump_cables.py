"""Dump the Wiring collection as point clouds (mm, world) to see where the leads and the ribbon run. Read-only.
Usage: ./run_blender.sh out_bodywork/dump_cables.py model/out/piracer_merged.blend -- out.json
"""
import bpy, json, sys
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = argv[0] if argv else "cables.json"
dg = bpy.context.evaluated_depsgraph_get()
res = {}
for o in bpy.data.objects:
    if not any(c.name == "Wiring_documented_nets" for c in o.users_collection):
        continue
    oe = o.evaluated_get(dg)
    me = oe.to_mesh()
    if not me:
        continue
    M = oe.matrix_world
    pts = [M @ v.co for v in me.vertices]
    step = max(1, len(pts) // 400)
    res[o.name] = [[round(p[i] * 1000, 2) for i in range(3)] for p in pts[::step]]
    oe.to_mesh_clear()
json.dump(res, open(out, "w"))
print("WROTE", out, len(res))
