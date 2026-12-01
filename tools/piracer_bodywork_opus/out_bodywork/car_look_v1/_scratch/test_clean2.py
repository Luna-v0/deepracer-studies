import sys, os
sys.path.insert(0, "/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_opus/out_bodywork/car_look_v1/tools")
import bpy, bmesh, numpy as np
import carlib as L, build as B
col = L.get_col("T")
parts = B.parts_from_npz(os.path.join(B.OUT, "C3", "parts_astra_V.npz"), col)
o = parts["FRONT"]
bm = bmesh.new(); bm.from_mesh(o.data)
bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.03)
bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=0.03)
for e in bm.edges:
    if not e.is_manifold:
        print("BAD", [tuple(round(c, 2) for c in v.co) for v in e.verts], "faces", len(e.link_faces), [o.data.materials[f.material_index].name for f in e.link_faces])
