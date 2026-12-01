"""Dump every object of a piracer_merged.blend: name, collection, type, world bbox (mm), dims. CPU, read-only.
Usage: ./run_blender.sh out_bodywork/dump_scene.py model/out/piracer_merged.blend -- out.json
"""
import bpy, json, sys
from mathutils import Vector
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = argv[0] if argv else "scene_dump.json"
res = []
for o in bpy.data.objects:
    cols = [c.name for c in o.users_collection]
    rec = {"name": o.name, "type": o.type, "collections": cols, "parent": o.parent.name if o.parent else None}
    if o.type in ("MESH", "CURVE"):
        try:
            dg = bpy.context.evaluated_depsgraph_get()
            oe = o.evaluated_get(dg)
            me = oe.to_mesh()
            if me and len(me.vertices):
                M = oe.matrix_world
                pts = [M @ v.co for v in me.vertices]
                mn = [min(p[i] for p in pts) * 1000 for i in range(3)]
                mx = [max(p[i] for p in pts) * 1000 for i in range(3)]
                rec["bbox_min_mm"] = [round(v, 3) for v in mn]
                rec["bbox_max_mm"] = [round(v, 3) for v in mx]
                rec["verts"] = len(me.vertices)
                rec["faces"] = len(me.polygons)
            oe.to_mesh_clear()
        except Exception as e:
            rec["err"] = str(e)
    elif o.type == "EMPTY":
        rec["loc_mm"] = [round(v * 1000, 3) for v in o.matrix_world.translation]
    elif o.type == "CAMERA":
        rec["loc_mm"] = [round(v * 1000, 3) for v in o.matrix_world.translation]
        rec["rot"] = [round(v, 4) for v in o.matrix_world.to_euler()]
    res.append(rec)
json.dump(res, open(out, "w"), indent=1)
print("WROTE", out, len(res), "objects")
