"""Locate non-manifold edges of saved parts (after the 0.03 mm weld). run_blender.sh tools/find_bad_edges.py -- C1:REAR [C3:FRONT ...]"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import bpy, bmesh
import carlib as L, build as B
col = L.get_col("T")
for spec in sys.argv[sys.argv.index("--") + 1:]:
    cid, pn = spec.split(":")
    parts = B.parts_from_npz(os.path.join(B.OUT, cid, "parts_astra_V.npz"), col)
    o = parts[pn]
    bm = bmesh.new(); bm.from_mesh(o.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.03)
    for e in bm.edges:
        if not e.is_manifold:
            print("BAD", cid, pn, [tuple(round(c, 2) for c in v.co) for v in e.verts], "faces", len(e.link_faces),
                  [o.data.materials[f.material_index].name for f in e.link_faces])
    bm.free()
