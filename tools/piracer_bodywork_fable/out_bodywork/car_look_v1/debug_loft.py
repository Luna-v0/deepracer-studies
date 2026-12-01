"""Debug the body lofts without the car model: manifoldness, volume, self-intersection of the offset loops.
./run_blender.sh out_bodywork/car_look_v1/debug_loft.py -- C1"""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import bpy, bmesh
import numpy as np
import bodywork_csg as C
import carlook_geom as G_
import carlook_concepts as CC

cid = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else "C1"
K_ = CC.CONCEPTS[cid]; pf = K_["profile"]
bpy.ops.wm.read_factory_settings(use_empty=True)
col = bpy.context.scene.collection


def seg_inter(p, q, r, s):
    def cr(a, b):
        return a[0] * b[1] - a[1] * b[0]
    d1 = (q[0] - p[0], q[1] - p[1]); d2 = (s[0] - r[0], s[1] - r[1])
    den = cr(d1, d2)
    if abs(den) < 1e-12:
        return False
    t = cr((r[0] - p[0], r[1] - p[1]), d2) / den; u = cr((r[0] - p[0], r[1] - p[1]), d1) / den
    return 1e-6 < t < 1 - 1e-6 and 1e-6 < u < 1 - 1e-6


def self_intersects(loop):
    n = len(loop)
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if seg_inter(loop[i], loop[(i + 1) % n], loop[j], loop[(j + 1) % n]):
                return (i, j)
    return None


for x in (CC.X_TAIL, -100, -40, 0, 60, 100, 140, CC.X_FACE):
    p = pf(x); loop = G_.section(p)
    d = G_.section_offsets(6 + G_.NR, CC.T_SIDE, CC.T_ROOF)
    inner = G_.offset_loop(loop, d)
    print(f"x {x}: ccw {G_.is_ccw(loop)} W {p['W']:.1f} zroof {p['zroof']:.1f} selfint outer {self_intersects(loop)} inner {self_intersects(inner)} ccw_in {G_.is_ccw(inner)}")
    if x == 0:
        print(" loop", [(round(a, 1), round(b, 1)) for a, b in loop])
        print(" offs", d)
        print(" inner", [(round(a, 1), round(b, 1)) for a, b in inner])
outer = G_.body_loft("outer", CC.X_TAIL, CC.X_FACE, pf, col)
void = G_.body_loft("void", CC.X_TAIL + 2.4, CC.X_FACE - 3.2, pf, col, inner=(1.6, 2.4))
for o in (outer, void):
    man, bad = C.is_manifold(o)
    bm = bmesh.new(); bm.from_mesh(o.data)
    vol = bm.calc_volume(signed=True); bm.free()
    print(o.name, "manifold", man, bad, "signed vol cm3", round(vol / 1000, 2), "verts", len(o.data.vertices))
# self-intersection test of each loft: bmesh intersect count via a boolean of the object with a copy of itself is not available; instead
# test each quad strip for twisted quads (non-planar with flipped winding between consecutive stations)
def twisted(o):
    o.data.calc_loop_triangles()
    bad = 0
    for pl in o.data.polygons:
        if len(pl.vertices) == 4:
            v = [o.data.vertices[i].co for i in pl.vertices]
            n1 = (v[1] - v[0]).cross(v[2] - v[0]); n2 = (v[2] - v[0]).cross(v[3] - v[0])
            if n1.dot(n2) < 0:
                bad += 1
    return bad
print("twisted quads outer", twisted(outer), "void", twisted(void))
vc = C.copy_obj(void, "void2")
sh = C.difference(outer, void)
man, bad = C.is_manifold(sh)
print("shell manifold", man, bad, "vol", round(C.volume_mm3(sh) / 1000, 2))
if abs(C.volume_mm3(sh) - 1000 * 4771.94) < 1 or C.volume_mm3(sh) > 1e6:
    o2 = G_.body_loft("outer2", CC.X_TAIL, CC.X_FACE, pf, col)
    m_ = o2.modifiers.new("b", "BOOLEAN"); m_.operation = "DIFFERENCE"; m_.object = vc; m_.solver = "FAST"
    bpy.context.view_layer.objects.active = o2; bpy.ops.object.modifier_apply(modifier=m_.name)
    print("FAST shell manifold", C.is_manifold(o2), "vol", round(C.volume_mm3(o2) / 1000, 2))
