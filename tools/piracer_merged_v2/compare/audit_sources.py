"""Read-only cable audit of a source model (.blend): for every cable, samples along the curve, clearance to every other mesh
(inside by ray parity, or closer than radius + 0.5 mm), and whether each end sits on a part (nearest solid surface within
2 mm) or floats. Same tests as build_merged.py's check_model, applied to Fable's and Astra's scenes as delivered.

    ../run_blender.sh compare/audit_sources.py <model.blend> -- --model fable|astra --out compare/audit_<model>.json
"""
import json
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
MODEL = argv[argv.index('--model') + 1]
OUT = argv[argv.index('--out') + 1]
U = {'fable': 1.0, 'astra': 0.001}[MODEL]          # Blender units per mm


def is_cable(o):
    if MODEL == 'fable':
        return o.name.startswith('cable_')
    cols = {c.name for c in o.users_collection}
    return 'Wiring_documented_nets' in cols and (o.type == 'CURVE' or 'ribbon' in o.name)


def samples(o):
    dg = bpy.context.evaluated_depsgraph_get()
    if o.type == 'MESH':
        me = o.evaluated_get(dg).to_mesh()
        pts = np.array([o.matrix_world @ v.co for v in me.vertices]) / U
        # ribbon strip: order by the mesh's vertex pairs (built as consecutive pairs)
        return pts[::2] if len(pts) > 4 else pts
    sp = o.data.splines[0]
    pts = []
    if sp.type == 'BEZIER':
        bp = sp.bezier_points
        for i in range(len(bp) - 1):
            seg = [bp[i].co, bp[i].handle_right, bp[i + 1].handle_left, bp[i + 1].co]
            for t in np.linspace(0, 1, 16, endpoint=(i == len(bp) - 2)):
                t = float(t)
                pts.append(o.matrix_world @ (seg[0] * ((1 - t) ** 3) + seg[1] * (3 * (1 - t) ** 2 * t) + seg[2] * (3 * (1 - t) * t ** 2) + seg[3] * (t ** 3)))
    else:
        # NURBS / poly: use the evaluated curve's points
        ev = o.evaluated_get(dg)
        for s in ev.data.splines:
            if s.type == 'BEZIER':
                pts += [o.matrix_world @ p.co for p in s.bezier_points]
            else:
                pts += [o.matrix_world @ Vector(p.co[:3]) for p in s.points]
        if len(pts) < 8:   # fall back to a mesh conversion of the evaluated curve (bevelled tube centreline unavailable): use control points densified
            P_ = np.array([[v.x, v.y, v.z] for v in pts])
            dense = []
            for a, b in zip(P_[:-1], P_[1:]):
                for t in np.linspace(0, 1, 10, endpoint=False):
                    dense.append(a * (1 - t) + b * t)
            dense.append(P_[-1])
            return np.array(dense) / U
    return np.array([[v.x, v.y, v.z] for v in pts]) / U


def main():
    cables = [o for o in bpy.data.objects if is_cable(o)]
    solids = [o for o in bpy.data.objects if o.type == 'MESH' and o not in cables and o.name.lower().find('ground') < 0 and o.name.lower().find('table') < 0
              and not o.name.startswith(('CSI_blue_stiffener', 'Motor_bullet', 'Balance_3pin', 'Battery_main_2pin'))]
    dg = bpy.context.evaluated_depsgraph_get()
    trees = []
    for o in solids:
        try:
            me = o.evaluated_get(dg).to_mesh()
            verts = [o.matrix_world @ v.co for v in me.vertices]
            polys = [tuple(p.vertices) for p in me.polygons]
            if not polys:
                continue
            tree = BVHTree.FromPolygons(verts, polys)            # world space
            bb = np.array([[v.x, v.y, v.z] for v in verts]) / U
            trees.append((o, tree, bb.min(0) - 3, bb.max(0) + 3))
        except Exception:
            pass

    def inside(tree, q):
        hits = 0
        origin = Vector(q)
        d = Vector((1, 0, 0))
        for _ in range(64):
            loc, nrm, idx, dist = tree.ray_cast(origin, d, 10.0 / U * 1.0)
            if loc is None:
                break
            hits += 1
            origin = loc + d * (1e-6 / U)
        return hits % 2 == 1

    def nearest(p):
        best = (1e9, None)
        q = Vector(p * U)
        for so, tree, lo_, hi_ in trees:
            if np.any(p < lo_ - 20) or np.any(p > hi_ + 20):
                continue
            loc, nrm, idx, dist = tree.find_nearest(q)
            if loc is not None and dist / U < best[0]:
                best = (dist / U, so.name)
        return best
    report = []
    for o in cables:
        pts = samples(o)
        if len(pts) < 3:
            continue
        r = float(o.data.bevel_depth / U) if o.type == 'CURVE' else 0.1
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        L = float(seg.sum())
        cum = np.concatenate([[0], np.cumsum(seg)])
        viol = []
        for p, s in zip(pts, cum):
            if s < 6 or L - s < 6:
                continue
            q = Vector(p * U)
            for so, tree, lo_, hi_ in trees:
                if np.any(p < lo_) or np.any(p > hi_):
                    continue
                loc, nrm, idx, dist = tree.find_nearest(q)
                if loc is None:
                    continue
                dmm = dist / U
                ins = inside(tree, q) if dmm > r + .5 else False
                if ins or dmm < r + .5:
                    viol.append({'at_mm': [round(float(x), 1) for x in p], 'part': so.name, 'distance_mm': round(dmm, 2), 'inside': bool(ins)})
        ends = [nearest(pts[0]), nearest(pts[-1])]
        parts = sorted({v['part'] for v in viol})
        report.append({'name': o.name, 'length_mm': round(L, 1), 'radius_mm': round(r, 2), 'n_violations': len(viol), 'inside_any': any(v['inside'] for v in viol), 'parts_touched': parts[:8],
                       'end_a_nearest_mm': round(ends[0][0], 1), 'end_a_part': ends[0][1], 'end_b_nearest_mm': round(ends[1][0], 1), 'end_b_part': ends[1][1], 'end_a_mm': [round(float(x), 1) for x in pts[0]], 'end_b_mm': [round(float(x), 1) for x in pts[-1]]})
    json.dump({'model': MODEL, 'cables': report}, open(OUT, 'w'), indent=1)
    for c in report:
        print(f"{c['name']:40s} L={c['length_mm']:6.1f} viol={c['n_violations']:4d} inside={c['inside_any']!s:5s} ends {c['end_a_nearest_mm']:5.1f}/{c['end_b_nearest_mm']:5.1f} mm from {c['end_a_part']} / {c['end_b_part']} touches {c['parts_touched'][:4]}")


main()
