"""Dump every object of an opened .blend: collection path, render visibility, parent, world-space bounding box in mm
(evaluated mesh vertices, modifiers applied) and the world location of empties.

    scripts/run_blender.sh scripts/inspect_scene.py <file.blend> -- --unit 1000 --out analysis/astra_objects.json
--unit is the factor from Blender units to mm (1 for Fable's mm scene, 1000 for Astra's metre scene).
"""
import json
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
unit = float(argv[argv.index("--unit") + 1]) if "--unit" in argv else 1.0
out = argv[argv.index("--out") + 1]

dg = bpy.context.evaluated_depsgraph_get()


def coll_path(o):
    names = [c.name for c in o.users_collection]
    return names


rows = []
for o in bpy.data.objects:
    r = {"name": o.name, "type": o.type, "collections": coll_path(o), "hide_render": o.hide_render,
         "parent": o.parent.name if o.parent else None, "loc_mm": [v * unit for v in o.matrix_world.translation],
         "props": {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in o.items() if not k.startswith("_")}}
    if o.type in ("MESH", "CURVE", "FONT"):
        ev = o.evaluated_get(dg)
        try:
            me = ev.to_mesh()
        except RuntimeError:
            me = None
        if me is not None and len(me.vertices):
            co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
            M = np.array(ev.matrix_world)
            w = (co @ M[:3, :3].T + M[:3, 3]) * unit
            r["bbox_min"] = w.min(0).tolist(); r["bbox_max"] = w.max(0).tolist(); r["nverts"] = len(w)
            # top-face z: the z value shared by the largest number of vertices among the upper 10 % (for plates)
            zs = np.round(w[:, 2], 1); vals, cnt = np.unique(zs, return_counts=True)
            r["z_mode"] = float(vals[np.argmax(cnt)])
            if o.name.lower().find("plate") >= 0:
                hi = zs[zs > np.percentile(zs, 80)]
                if len(hi):
                    v2, c2 = np.unique(hi, return_counts=True); r["z_top_mode"] = float(v2[np.argmax(c2)])
        if me is not None:
            ev.to_mesh_clear()
    if o.type == "EMPTY":
        r["rot_euler_deg"] = [float(np.degrees(a)) for a in o.matrix_world.to_euler()]
    rows.append(r)
sc = bpy.context.scene
meta = {"file": bpy.data.filepath, "unit_to_mm": unit, "scale_length": sc.unit_settings.scale_length,
        "length_unit": sc.unit_settings.length_unit, "collections": {c.name: [ch.name for ch in c.children] for c in bpy.data.collections},
        "view_transform": sc.view_settings.view_transform, "look": sc.view_settings.look, "exposure": sc.view_settings.exposure}
json.dump({"meta": meta, "objects": rows}, open(out, "w"), indent=1)
print("WROTE", out, len(rows))
