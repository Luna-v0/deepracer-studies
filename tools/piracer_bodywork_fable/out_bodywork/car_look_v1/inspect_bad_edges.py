"""List non-manifold edges of a saved part: ./run_blender.sh out_bodywork/car_look_v1/inspect_bad_edges.py <blend> -- FACE"""
import sys, bpy, bmesh
from collections import Counter
name = sys.argv[sys.argv.index("--") + 1]
o = bpy.data.objects[name]
bm = bmesh.new(); bm.from_mesh(o.data)
bad = [e for e in bm.edges if not e.is_manifold]
c = Counter()
for e in bad:
    m = (e.verts[0].co + e.verts[1].co) / 2
    c[(round(m.x), round(m.y / 5) * 5, round(m.z / 5) * 5, len(e.link_faces))] += 1
for k, v in sorted(c.items(), key=lambda kv: -kv[1])[:25]:
    print("bad", k, v)
print("total", len(bad))
