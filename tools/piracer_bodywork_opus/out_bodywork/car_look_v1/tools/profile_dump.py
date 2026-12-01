"""Side/top profiles of named objects (world mm): per 5 mm x bin, z range and |y| max. Usage: run_blender.sh tools/profile_dump.py <blend> -- name1,name2,..."""
import bpy, sys
import numpy as np
names = sys.argv[sys.argv.index("--") + 1].split(",")
dg = bpy.context.evaluated_depsgraph_get()
for n in names:
    objs = [o for o in bpy.data.objects if o.name.startswith(n)]
    P = []
    for o in objs:
        oe = o.evaluated_get(dg); me = oe.to_mesh()
        M = np.array(oe.matrix_world)
        V = np.array([tuple(v.co) for v in me.vertices])
        if len(V):
            V = (V @ M[:3, :3].T + M[:3, 3]) * 1000
            P.append(V)
        oe.to_mesh_clear()
    if not P:
        print("NONE", n); continue
    P = np.vstack(P)
    print("==", n, len(objs), "objects", len(P), "verts")
    for x0 in np.arange(np.floor(P[:, 0].min() / 5) * 5, P[:, 0].max() + 5, 5):
        s = P[(P[:, 0] >= x0) & (P[:, 0] < x0 + 5)]
        if len(s):
            print(f"  x {x0:6.0f}: z {s[:,2].min():6.1f}..{s[:,2].max():6.1f}  y {s[:,1].min():6.1f}..{s[:,1].max():6.1f}")
