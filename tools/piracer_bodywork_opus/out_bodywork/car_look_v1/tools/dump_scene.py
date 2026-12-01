"""Dump every object of the open blend: type, collection, world bbox (mm), vertex count. Usage: run_blender.sh tools/dump_scene.py <blend> -- <out.json>"""
import bpy, json, sys
from mathutils import Vector
out = sys.argv[sys.argv.index("--") + 1]
dg = bpy.context.evaluated_depsgraph_get()
rows = {}
for o in bpy.data.objects:
    r = dict(type=o.type, cols=[c.name for c in o.users_collection], hide_render=o.hide_render, parent=o.parent.name if o.parent else None)
    if o.type in ("MESH", "CURVE"):
        try:
            oe = o.evaluated_get(dg); me = oe.to_mesh()
            if me and len(me.vertices):
                vs = [oe.matrix_world @ v.co for v in me.vertices]
                lo = [min(v[i] for v in vs) * 1000 for i in range(3)]; hi = [max(v[i] for v in vs) * 1000 for i in range(3)]
                r.update(lo=[round(x, 2) for x in lo], hi=[round(x, 2) for x in hi], nv=len(vs))
            oe.to_mesh_clear()
        except Exception as e:
            r["err"] = str(e)
    elif o.type == "CAMERA":
        r.update(loc=[round(x * 1000, 2) for x in o.matrix_world.translation], lens=o.data.lens)
    elif o.type in ("EMPTY", "LIGHT"):
        r.update(loc=[round(x * 1000, 2) for x in o.matrix_world.translation])
    rows[o.name] = r
json.dump(dict(unit=bpy.context.scene.unit_settings.scale_length, objects=rows), open(out, "w"), indent=0)
print("DUMPED", len(rows))
