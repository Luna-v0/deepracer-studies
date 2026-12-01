import sys, os
sys.path.insert(0, "/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_opus/out_bodywork/car_look_v1/tools")
import bpy, bmesh, numpy as np
import carlib as L, build as B
col = L.get_col("T")
for cid in ("C2", "C3", "H1"):
    parts = B.parts_from_npz(os.path.join(B.OUT, cid, "parts_astra_V.npz"), col)
    for nm, o in parts.items():
        for dist in (0.002, 0.01, 0.03):
            me = o.data.copy()
            bm = bmesh.new(); bm.from_mesh(me)
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=dist)
            bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=dist)
            bad = sum(1 for e in bm.edges if not e.is_manifold); badv = sum(1 for v in bm.verts if not v.is_manifold)
            bmesh.ops.triangulate(bm, faces=bm.faces)
            tiny = sum(1 for f in bm.faces if f.calc_area() < 1e-4)
            print("CLEAN", cid, nm, dist, "bad edges", bad, "bad verts", badv, "tiny", tiny, "vol", round(bm.calc_volume(signed=True) / 1000, 2))
            bm.free(); bpy.data.meshes.remove(me)
