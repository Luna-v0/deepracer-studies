"""Faces of a saved part near a point: ./run_blender.sh out_bodywork/car_look_v1/inspect_near.py <blend> -- PART x y z r"""
import sys, bpy
a = sys.argv[sys.argv.index("--") + 1:]
o = bpy.data.objects[a[0]]; x, y, z, r = map(float, a[1:5])
from mathutils import Vector
p = Vector((x, y, z))
hits = []
for pl in o.data.polygons:
    c = pl.center
    if (c - p).length < r:
        hits.append(((c - p).length, tuple(round(v, 1) for v in c), tuple(round(v, 2) for v in pl.normal), round(pl.area, 1)))
hits.sort()
for h in hits[:15]:
    print("face", h)
print("count", len(hits), "verts", len(o.data.vertices))
