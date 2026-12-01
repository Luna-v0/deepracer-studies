"""Merged parametric PiRacer, Blender 5.2 (modelling in mm, scene in metres).

Geometry, materials, lighting and the fitted dimensions come from GPT-6-Astra's model (tools/piracer_model_astra/build_model.py,
copied helpers and part builders). The Pi stack placement, the cabling and the physical-sense layer follow Fable's model
(tools/piracer_model/build_piracer.py): every cable is routed from named anchors that sit on the parts they connect, through the
plate's real openings (user's PiMount CAD), with connector housings, the photographed tub wiring, and programmatic checks
(connectivity, clearance, bend radius, ribbon length). The collision compound is a set of closed convex pieces in metres.

    ./run_blender.sh build_merged.py -- [--mode build|finish|all|checks] [--dispute astra|fable] [--device CPU|GPU] [--quick] [--samples N]

--mode build   : model + exports (.blend, .glb, collision .stl, resolved params) + checks (default)
--mode finish  : build + the stage renders (normal / exploded with labelled cables / complete) + hero
--mode all     : both
--mode checks  : model + checks only, no exports
--dispute      : overrides piracer_params.yaml:dispute_set for this run (the file is the default)
Inputs are read-only; every output goes to out/.
"""
import argparse
import json
import math
import struct
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out'
M = .001                                     # Blender units (m) per modelling unit (mm)

args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument('--mode', choices=['build', 'finish', 'all', 'checks'], default='build')
ap.add_argument('--dispute', choices=['astra', 'fable'], default=None)
ap.add_argument('--device', choices=['CPU', 'GPU'], default='CPU')
ap.add_argument('--quick', action='store_true')
ap.add_argument('--samples', type=int, default=None)
ap.add_argument('--out', default=None, help='output folder (default out/)')
opts = ap.parse_args(args)
if opts.out:
    OUT = Path(opts.out).resolve()
for p in ['renders', 'analysis']:
    (OUT / p).mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------- parameters
P = json.loads((ROOT / 'piracer_params.yaml').read_text())      # JSON syntax is valid YAML 1.2 (Astra's convention)
DISPUTE = opts.dispute or P['dispute_set']
D = {k: v['value'] for k, v in P['dimensions'].items()}
for key, entry in P['disputed'].items():
    if key.startswith('_'):
        continue
    D[key] = entry[DISPUTE]
A = {k: v['value'] for k, v in P['assembly_illustrative'].items()}
for part in ('motor', 'battery', 'esc', 'servo'):
    A[part + '_z'] = D['tub_bottom_z'] + A[part + '_z_above_floor']
S = {k: (v['value'] if isinstance(v, dict) and 'value' in v else v) for k, v in P['stack'].items()}
W = P['wiring']
WR = W['wire_radius_mm']
# Derived stack heights follow the primary editable dimensions (Astra's formulas).
D['plate_top_z'] = D['deck_bottom_z'] + 8 * math.cos(math.radians(D['deck_pitch_deg']))
D['ground_clearance'] = D['tub_bottom_z']
D['wheel_diameter'] = 2 * D['wheel_radius']
D['overall_width'] = max(D['front_track'], D['rear_track']) + D['wheel_width']
print('DISPUTE_SET', DISPUTE, {k: round(D[k], 2) for k in ('wheel_width', 'deck_bottom_z', 'rail_top_z', 'camera_z')}, flush=True)


# ----------------------------------------------------------------------------- scene helpers (Astra's)
def reset():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)


def coll(name, parent=None):
    c = bpy.data.collections.new(name)
    (parent.children if parent else bpy.context.scene.collection.children).link(c)
    return c


def move(o, c):
    for old in list(o.users_collection):
        old.objects.unlink(o)
    c.objects.link(o)


def material(name, col, metal=0, rough=.4):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*col, 1)
    m.use_nodes = True
    p = m.node_tree.nodes.get('Principled BSDF')
    p.inputs['Base Color'].default_value = (*col, 1)
    p.inputs['Metallic'].default_value = metal
    p.inputs['Roughness'].default_value = rough
    return m


def matsetup():
    global rubber, plastic, blue, silver, darkmetal, pla, green, pcbblue, gold, white, red, black, orange, yellow, wiregreen, wireblue, glass, brown, heatshrink, brass
    rubber = material('Tyre rubber | fine roughness', (0.024, .030, .027), 0, .83)
    plastic = material('Moulded black nylon', (.022, .027, .030), 0, .48)
    black = material('Wire insulation black', (.008, .011, .014), 0, .4)
    blue = material('Blue anodised aluminium', (.012, .26, .64), .8, .24)
    silver = material('Machined aluminium', (.55, .60, .62), .88, .22)
    darkmetal = material('Black oxide steel', (.032, .040, .045), .7, .28)
    pla = material('Warm white PLA | 0.2 mm layers', (.79, .80, .75), 0, .46)
    green = material('Raspberry Pi green soldermask', (.028, .23, .085), .08, .4)
    pcbblue = material('Waveshare blue soldermask', (.018, .12, .37), .08, .42)
    gold = material('Gold plated pins', (.7, .43, .095), .8, .22)
    brass = material('Brass standoff', (.62, .45, .14), .9, .3)
    white = material('White cable / connector', (.75, .77, .72), 0, .4)
    red = material('Red wire', (.55, .014, .012), 0, .37)
    orange = material('Orange motor and signal wire', (.95, .18, .012), 0, .38)
    yellow = material('Yellow signal wire', (.9, .58, .016), 0, .4)
    brown = material('Brown servo ground wire', (.16, .055, .012), 0, .42)
    wiregreen = material('Green LED channel wire', (.025, .35, .04), 0, .4)
    wireblue = material('Blue LED channel wire', (.015, .08, .6), 0, .4)
    heatshrink = material('Clear amber heat-shrink', (.9, .6, .3), 0, .25)
    p = heatshrink.node_tree.nodes.get('Principled BSDF')
    p.inputs['Alpha'].default_value = .55
    p.inputs['IOR'].default_value = 1.4
    glass = material('Lens glass', (.004, .018, .028), .25, .1)
    p = glass.node_tree.nodes.get('Principled BSDF')
    p.inputs['Coat Weight'].default_value = .7
    # PLA layer bands and micro-roughness for rubber and nylon (Astra's node graphs)
    n = pla.node_tree.nodes
    l = pla.node_tree.links
    geo = n.new('ShaderNodeNewGeometry')
    sep = n.new('ShaderNodeSeparateXYZ')
    mul = n.new('ShaderNodeMath')
    mul.operation = 'MULTIPLY'
    mul.inputs[1].default_value = 2 * math.pi / .0002
    sn = n.new('ShaderNodeMath')
    sn.operation = 'SINE'
    b = n.new('ShaderNodeBump')
    b.inputs['Strength'].default_value = .17
    b.inputs['Distance'].default_value = .000035
    l.new(geo.outputs['Position'], sep.inputs[0])
    l.new(sep.outputs['Z'], mul.inputs[0])
    l.new(mul.outputs[0], sn.inputs[0])
    l.new(sn.outputs[0], b.inputs['Height'])
    l.new(b.outputs[0], n.get('Principled BSDF').inputs['Normal'])
    for mat, scale, strength, dist in [(rubber, 1600, .22, .0001), (plastic, 2500, .15, .000035)]:
        ns = mat.node_tree.nodes
        ls = mat.node_tree.links
        noise = ns.new('ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value = scale
        geo = ns.new('ShaderNodeNewGeometry')
        bum = ns.new('ShaderNodeBump')
        bum.inputs['Strength'].default_value = strength
        bum.inputs['Distance'].default_value = dist
        ls.new(geo.outputs['Position'], noise.inputs['Vector'])
        ls.new(noise.outputs['Fac'], bum.inputs['Height'])
        ls.new(bum.outputs[0], ns.get('Principled BSDF').inputs['Normal'])


def tag(o, name, mat, c, group='chassis', lift=0, estimated=False):
    o.name = name
    move(o, c)
    if mat and o.type in {'MESH', 'CURVE', 'FONT'}:
        o.data.materials.append(mat)
    o['stage_group'] = group
    o['assembly_lift_mm'] = lift
    o['estimated'] = estimated
    if c not in (STUDIO, GUIDES):
        o.parent = BASE
    return o


def mesh(name, vertices, faces, mat, c, group='chassis', lift=0, smooth=False):
    me = bpy.data.meshes.new(name + '_mesh')
    me.from_pydata([(x * M, y * M, z * M) for x, y, z in vertices], [], faces)
    me.update()
    o = bpy.data.objects.new(name, me)
    c.objects.link(o)
    tag(o, name, mat, c, group, lift)
    if smooth:
        for p in me.polygons:
            p.use_smooth = True
    return o


def bevel(o, width=.5, segments=2):
    mod = o.modifiers.new('Edge radii', 'BEVEL')
    mod.width = width * M
    mod.segments = segments
    o.modifiers.new('Weighted face normals', 'WEIGHTED_NORMAL')
    return o


def box(name, loc, size, mat, c, group='chassis', lift=0, bev=0, rot=None):
    bpy.ops.mesh.primitive_cube_add(size=1, location=Vector(loc) * M)
    o = bpy.context.object
    o.dimensions = Vector(size) * M
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if rot is not None:
        o.rotation_euler = rot
    tag(o, name, mat, c, group, lift)
    if bev:
        bevel(o, bev)
    return o


def cyl(name, a, b, r, mat, c, group='chassis', lift=0, n=32, r2=None):
    va = Vector(a) * M
    vb = Vector(b) * M
    dv = vb - va
    if r2 is None:
        bpy.ops.mesh.primitive_cylinder_add(vertices=n, radius=r * M, depth=dv.length, location=(va + vb) / 2)
    else:
        bpy.ops.mesh.primitive_cone_add(vertices=n, radius1=r * M, radius2=r2 * M, depth=dv.length, location=(va + vb) / 2)
    o = bpy.context.object
    o.rotation_euler = dv.to_track_quat('Z', 'Y').to_euler()
    tag(o, name, mat, c, group, lift)
    for p in o.data.polygons:
        p.use_smooth = len(p.vertices) == 4
    return o


def tube(name, pts, r, mat, c, group='chassis', lift=0, bezier=False):
    cu = bpy.data.curves.new(name, 'CURVE')
    cu.dimensions = '3D'
    cu.resolution_u = 12
    cu.bevel_depth = r * M
    cu.bevel_resolution = 3
    if bezier:
        sp = cu.splines.new('BEZIER')
        sp.bezier_points.add(len(pts) - 1)
        for b, pt in zip(sp.bezier_points, pts):
            b.co = Vector(pt) * M
            b.handle_left_type = b.handle_right_type = 'AUTO'
    else:
        sp = cu.splines.new('POLY')
        sp.points.add(len(pts) - 1)
        for b, pt in zip(sp.points, pts):
            b.co = (*[x * M for x in pt], 1)
    o = bpy.data.objects.new(name, cu)
    c.objects.link(o)
    return tag(o, name, mat, c, group, lift)


def text3d(name, body, loc, size, mat, c, group='electronics', lift=220, rot=None):
    cu = bpy.data.curves.new(name, 'FONT')
    cu.body = body
    cu.size = size * M
    cu.extrude = .005 * M
    cu.align_x = 'CENTER'
    o = bpy.data.objects.new(name, cu)
    c.objects.link(o)
    o.location = Vector(loc) * M
    if rot is not None:
        o.rotation_euler = rot
    return tag(o, name, mat, c, group, lift)


def poly_prism(name, poly, z0, z1, mat, c, group='chassis', lift=0):
    n = len(poly)
    verts = [(x, y, z) for z in (z0, z1) for x, y in poly]
    faces = [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))] + [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)]
    return mesh(name, verts, faces, mat, c, group, lift)


def ring_prism(name, poly, z0, z1, mat, c, group, lift):
    n = len(poly)
    a = np.array(poly, float)
    cent = a.mean(axis=0)
    inner = cent + (a - cent) * .54
    vs = [(x, y, z) for z in [z0, z1] for loop in [a, inner] for x, y in loop]
    fs = []
    for i in range(n):
        j = (i + 1) % n
        fs.extend([(i, j, j + n, i + n), (2 * n + i, 3 * n + i, 3 * n + j, 2 * n + j), (i, 2 * n + i, 2 * n + j, j), (n + j, 3 * n + j, 3 * n + i, n + i)])
    return mesh(name, vs, fs, mat, c, group, lift)


def anchor(name, loc, parent):
    """Cable-end anchor that follows its part when the part is lifted for the exploded view."""
    if name in ANCHORS:
        bpy.data.objects.remove(ANCHORS[name], do_unlink=True)
    e = bpy.data.objects.new('anchor_' + name, None)
    MARKERS.objects.link(e)
    e.empty_display_type = 'SPHERE'
    e.empty_display_size = .0025
    e['anchor'] = True
    e.parent = parent
    bpy.context.view_layer.update()
    e.matrix_world = Matrix.Translation(Vector(loc) * M)
    ANCHORS[name] = e
    return e


def apos(name):
    bpy.context.view_layer.update()
    return np.array(ANCHORS[name].matrix_world.translation) / M


# ----------------------------------------------------------------------------- deck frame (Astra's dt)
def dt(v, part='front'):
    """CAD part frame (mm) -> vehicle frame (mm) through the fitted deck pose. part in adapter|plate|front|back."""
    x, y, z = v
    if part == 'adapter':
        y -= 62.9
        z -= 4
    elif part == 'plate':
        z -= 12
    a = math.radians(D['deck_pitch_deg'])
    xx = y
    yy = -x
    zz = z + 4
    return (xx * math.cos(a) - zz * math.sin(a) + D['rear_pin_x'] + 62.9 + D['deck_offset_x'], yy, xx * math.sin(a) + zz * math.cos(a) + D['deck_bottom_z'])


def on_plate(xp, yp, h):
    """Point xp (across, +right), yp (along, +front) in the plate CAD frame, h mm above the plate's top face."""
    return dt((xp, yp, 16 + h), 'plate')


def deck_rot():
    """Euler for a box that lies flat on the deck (follows the deck pitch)."""
    return (0, -math.radians(D['deck_pitch_deg']), 0)


def deck_axes():
    a = math.radians(D['deck_pitch_deg'])
    fwd = np.array([math.cos(a), 0, math.sin(a)])
    up = np.array([-math.sin(a), 0, math.cos(a)])
    left = np.array([0, 1, 0])
    return fwd, left, up


def deck_box(name, plate_centre, size_plate, mat, c, group, lift, bev=0):
    """Box given in the plate frame: centre (xp, yp, h above the plate top), size (across, along, height)."""
    sx, sy, sz = size_plate
    return box(name, on_plate(*plate_centre), (sy, sx, sz), mat, c, group, lift, bev, rot=deck_rot())


def import_cad(part, lift):
    path = ROOT / P['cad'][part]
    data = path.read_bytes()
    num = struct.unpack('<I', data[80:84])[0]
    verts = []
    faces = []
    for i in range(num):
        row = struct.unpack_from('<12fH', data, 84 + i * 50)
        pts = [dt(row[j:j + 3], part) for j in (3, 6, 9)]
        idx = len(verts)
        verts.extend(pts)
        faces.append((idx, idx + 1, idx + 2))
    o = mesh('PiMount_' + part + '_exact_STL', verts, faces, pla, DECK, 'deck', lift)
    o['source_STL'] = str(path.relative_to(ROOT))
    o['source_units'] = 'mm'
    o['registration'] = 'rigid fitted deck pose; no scaling of CAD'
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(o.data)
    bm.free()
    return o


# ----------------------------------------------------------------------------- wheels, shocks, chassis (Astra's)
def tyre(name, cx, cy, cz, R, Wd):
    profile = [(-Wd / 2, R - 4.2), (-Wd / 2 + 1.0, R - 2.5), (-Wd / 2 + 2.2, R - 1.8), (Wd / 2 - 2.2, R - 1.8), (Wd / 2 - 1.0, R - 2.5), (Wd / 2, R - 4.2), (Wd / 2, R * .69), (-Wd / 2, R * .69)]
    n = 80
    vs = []
    fs = []
    for y, r in profile:
        for i in range(n):
            a = 2 * math.pi * i / n
            vs.append((cx + r * math.cos(a), cy + y, cz + r * math.sin(a)))
    for j in range(len(profile)):
        for i in range(n):
            fs.append((j * n + i, j * n + (i + 1) % n, ((j + 1) % len(profile)) * n + (i + 1) % n, ((j + 1) % len(profile)) * n + i))
    mesh('Tyre_' + name + '_rubber', vs, fs, rubber, WHEELS, 'wheel_' + name, 38, True)
    vv = []
    ff = []
    rows = 7
    for j in range(rows):
        q = -.92 + 1.84 * j / (rows - 1)
        y = q * Wd / 2
        tip = R - 2.4 * abs(q) ** 6
        root = tip - 1.8
        for i in range(40):
            a = 2 * math.pi * (i + (j % 2) * .5) / 40
            ra = np.array([math.cos(a), 0, math.sin(a)])
            ta = np.array([-math.sin(a), 0, math.cos(a)])
            ya = np.array([0, 1, 0])
            base = np.array([cx, cy + y, cz])
            k = len(vv)
            for rad, s in [(root, 1.18), (tip, .65)]:
                for u, t in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
                    vv.append((base + ra * rad + ta * u * s + ya * t * .85 * s).tolist())
            ff.extend([tuple(k + t for t in f) for f in [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]])
    mesh('Tyre_' + name + '_pin_spikes', vv, ff, rubber, WHEELS, 'wheel_' + name, 38)
    r = R * .725
    sg = 1 if cy > 0 else -1
    outside = cy + sg * (Wd / 2 - 1)
    inside = cy - sg * (Wd / 2 - 1)
    huby = cy + sg * D['hub_axial_offset']
    for end, yy in [('outer', outside), ('inner', inside)]:
        vv = []
        ff = []
        for y, rad in [(yy - sg * .8, r), (yy + sg * .8, r), (yy + sg * .8, r - 1.3), (yy - sg * .8, r - 1.3)]:
            for i in range(64):
                a = 2 * math.pi * i / 64
                vv.append((cx + rad * math.cos(a), y, cz + rad * math.sin(a)))
        for j in range(4):
            for i in range(64):
                ff.append((j * 64 + i, j * 64 + (i + 1) % 64, ((j + 1) % 4) * 64 + (i + 1) % 64, ((j + 1) % 4) * 64 + i))
        mesh('Rim_' + name + '_' + end + '_bead', vv, ff, silver, WHEELS, 'wheel_' + name, 38, True)
    for j in range(3):
        a = j * 2 * math.pi / 3
        vs = []
        fs = []
        steps = 10
        for thickness in [-.8, .8]:
            for t in np.linspace(0, 1, steps):
                rad = 4 + (r - 4) * t
                angle = a + .45 * t
                half = (3.2 + 2.5 * math.sin(t * math.pi)) / rad
                for s in [-1, 1]:
                    vs.append((cx + rad * math.cos(angle + s * half), huby + (outside - huby) * t + sg * thickness, cz + rad * math.sin(angle + s * half)))
        for k in range(steps - 1):
            fs.extend([(2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2), (2 * steps + 2 * k + 2, 2 * steps + 2 * k + 3, 2 * steps + 2 * k + 1, 2 * steps + 2 * k), (2 * k, 2 * k + 2, 2 * steps + 2 * k + 2, 2 * steps + 2 * k), (2 * k + 3, 2 * k + 1, 2 * steps + 2 * k + 1, 2 * steps + 2 * k + 3)])
        fs.extend([(0, 2 * steps, 2 * steps + 1, 1), (2 * steps - 2, 2 * steps - 1, 4 * steps - 1, 4 * steps - 2)])
        mesh('Rim_' + name + f'_swept_spoke_{j}', vs, fs, silver, WHEELS, 'wheel_' + name, 38, True)
    cyl('Rim_' + name + '_hub', (cx, huby - 2, cz), (cx, huby + 2, cz), 5, silver, WHEELS, 'wheel_' + name, 38)
    cyl('Axle_' + name + '_hex_nut', (cx, huby + sg * 1.5, cz), (cx, huby + sg * 3.5, cz), 2.6, darkmetal, WHEELS, 'wheel_' + name, 38, n=6)


def shock(name, a, b):
    a = np.array(a, float)
    b = np.array(b, float)
    d = b - a
    L = np.linalg.norm(d)
    e = d / L
    u = np.cross(e, [1, 0, 0])
    u /= np.linalg.norm(u)
    w = np.cross(e, u)
    cyl('Shock_' + name + '_blue_body', a + e * 3, a + e * (L * .62), 4, blue, SUSP, 'shocks', 70)
    cyl('Shock_' + name + '_piston', a + e * (L * .45), b, 1.5, silver, SUSP, 'shocks', 70)
    for i, t in enumerate([2, L * .6, L - 2]):
        cyl('Shock_' + name + f'_collar_{i}', a + e * (t - 1.2), a + e * (t + 1.2), 5.1, blue, SUSP, 'shocks', 70)
    pts = []
    for t in np.linspace(0, 1, 180):
        ang = t * 2 * math.pi * 7
        pts.append(a + e * (5 + t * (L - 9)) + (u * math.cos(ang) + w * math.sin(ang)) * 5.1)
    tube('Shock_' + name + '_steel_spring', pts, .52, silver, SUSP, 'shocks', 70)
    for end, label in [(a, 'top'), (b, 'bottom')]:
        cyl('Shock_' + name + '_' + label + '_eye', end - [2, 0, 0], end + [2, 0, 0], 3.3, blue, SUSP, 'shocks', 70)


def tubxy(x, y):
    return (D['tub_rear_corner_x'] - 6 + (x - 22) * D['tub_overall_length'] / 119, y * D['tub_width'] / 80.35)


TUB_OUTLINE = [(22, 0), (27, -32), (42, -40.175), (113, -40.175), (132, -31), (140, -15), (141, 0), (136, 22), (120, 40.175), (42, 40.175), (28, 37)]
TUB_HULL = [(22, -25), (40, -40.175), (120, -40.175), (141, -15), (141, 15), (120, 40.175), (40, 40.175), (22, 30)]


def build_dimensional():
    WB = D['wheelbase']
    R = D['wheel_radius']
    Wd = D['wheel_width']
    lo = D['tub_bottom_z']
    hi = D['rail_top_z']
    poly = [tubxy(x, y) for x, y in TUB_OUTLINE]
    floor = poly_prism('Chassis_tub_floor', poly, lo, lo + D['tub_floor_thickness'], plastic, CHASSIS, 'chassis', 10)
    bevel(floor, .8)
    for i, (a, b) in enumerate(zip(poly, poly[1:] + poly[:1])):
        av = np.array(a, float)
        bv = np.array(b, float)
        ed = bv - av
        normal = np.array([-ed[1], ed[0]])
        normal /= np.linalg.norm(normal)
        t = D['tub_sidewall_thickness']
        wall = poly_prism(f'Tub_wall_{i:02}', [a, b, (bv + normal * t).tolist(), (av + normal * t).tolist()], lo + 1, hi, plastic, CHASSIS, 'chassis', 10)
        bevel(wall, .6)
    box('Chassis_central_upper_rail', (WB / 2, 0, hi + 1), (WB - 31, 5, 5), plastic, CHASSIS, 'chassis', 18, 1)
    cyl('Propeller_shaft', (-10, 0, R - 4), (WB + 10, 0, R - 4), 1.6, darkmetal, CHASSIS, 'drivetrain', 25)
    for label, x, sg in [('rear', 0, -1), ('front', WB, 1)]:
        box('Differential_' + label, (x, 0, R + 1), (27, 22, 22), plastic, CHASSIS, 'drivetrain', 25, 4)
        endpoly = [(x - 16, -11), (x + 16, -11), (x + 18, 0), (x + 13, 11), (x - 13, 11), (x - 18, 0)]
        poly_prism('Differential_' + label + '_cap', endpoly, R + 9, R + 13, plastic, CHASSIS, 'drivetrain', 25)
        if label == 'front':
            poly_prism('Front_blue_gear_cover', [(WB + 5, -10), (WB + 23, -7), (WB + 27, 0), (WB + 23, 7), (WB + 5, 10)], R - 7, R + 5, blue, CHASSIS, 'drivetrain', 25)
        track = D[label + '_track']
        tz = D['tower_' + label + '_z']
        tx = x + D['tower_' + label + '_offset']
        span = D['tower_span']
        for sy, side in [(1, 'L'), (-1, 'R')]:
            wc = (x, sy * track / 2, R)
            tyre(label[0].upper() + side, *wc, R, Wd)
            for j, dx in enumerate([-13, 13]):
                cyl(f'Arm_{label}_{side}_{j}', (x + dx, sy * 11, R - 12), (x, sy * (track / 2 - 8), R - 10), 2.1, plastic, SUSP, 'suspension', 25)
            ring_prism(f'Arm_web_{label}_{side}', [(x - 10, sy * 12), (x + 10, sy * 12), (x + 3, sy * (track / 2 - 12)), (x - 3, sy * (track / 2 - 12))], R - 13, R - 10, plastic, SUSP, 'suspension', 25)
            cyl(f'Upper_link_{label}_{side}', (x - 4, sy * 12, R + 4), (x - 4, sy * (track / 2 - 6), R + 5), 1.5, darkmetal, SUSP, 'suspension', 25)
            cyl(f'Dogbone_{label}_{side}', (x, sy * 10, R), (x, sy * (track / 2), R), 1.3, silver, SUSP, 'suspension', 25)
            box(f'Hub_carrier_{label}_{side}', (x, sy * (track / 2 - 7), R), (8, 5, 14), plastic, SUSP, 'suspension', 25, 1)
            lower = (x + sg * D['shock_lower_offset'], sy * D['shock_lower_span'] / 2, D['shock_lower_z'])
            shock(label + '_' + side, (tx, sy * span / 2, tz), lower)
            box(f'Shock_lower_clevis_{label}_{side}', (lower[0], lower[1], (R - 10 + lower[2]) / 2), (6, 5, lower[2] - (R - 10)), plastic, SUSP, 'suspension', 25, 1)
            cyl(f'Tower_{label}_{side}_post', (tx, sy * span / 2, R + 7), (tx, sy * span / 2, tz - 2), 3.2, plastic, SUSP, 'towers', 55)
        box('Shock_tower_' + label + '_crossbar', (tx, 0, tz - 4), (7, span + 7, 7), plastic, SUSP, 'towers', 55, 2)
        if label == 'rear':
            for sy in [-1, 1]:
                tube('Rear_shell_support_' + str(sy), [(tx, sy * 7, tz - 4), (tx - 4, sy * 7, tz + 11), (tx - 9, sy * 7, tz + 22)], 1.8, plastic, SUSP, 'towers', 55)
                cyl('Rear_shell_support_cap_' + str(sy), (tx - 9, sy * 7, tz + 21), (tx - 9, sy * 7, tz + 23), 3.7, plastic, SUSP, 'towers', 55)
    for name, x, height in [('rear', D['rear_pin_x'], D['body_pin_rear_height']), ('front', D['rear_pin_x'] + D['body_pin_pitch'], D['body_pin_front_height'])]:
        z = D['pin_rear_top_z'] + (2 if name == 'front' else 0)
        cyl('Body_pin_' + name + '_base', (x, 0, R + 12), (x, 0, z - height), 7.3, plastic, CHASSIS, 'chassis', 18)
        cyl('Body_pin_' + name + '_shaft', (x, 0, z - height), (x, 0, z), D['body_pin_diameter'] / 2, plastic, CHASSIS, 'chassis', 18)
    for part, lift in [('adapter', 160), ('plate', 195), ('front', 230), ('back', 230)]:
        import_cad(part, lift)
    # links and estimates (markers, never collision geometry)
    mark = bpy.data.objects.new('camera_link', None)
    MARKERS.objects.link(mark)
    mark.parent = BASE
    mark.location = Vector([D['camera_' + a] for a in 'xyz']) * M
    mark.rotation_euler = (0, math.radians(D['camera_pitch_deg']), 0)
    mark.empty_display_type = 'ARROWS'
    mark.empty_display_size = .02
    mark['pose_status'] = 'CAD aperture plus unobserved module offset'
    mark['sd_position_mm'] = [8, 3, 8]
    mark['sd_pitch_deg'] = 8
    optical = bpy.data.objects.new('camera_optical_frame', None)
    MARKERS.objects.link(optical)
    optical.parent = mark
    optical.rotation_euler = Matrix(((0, 0, 1), (-1, 0, 0), (0, -1, 0))).to_euler()
    optical.empty_display_type = 'ARROWS'
    optical.empty_display_size = .015
    optical['convention'] = 'optical z forward, x right, y down'


# ----------------------------------------------------------------------------- Pi + HAT stack on the plate's real holes (Fable's placement, Pi 4 layout)
PI = {}


def build_electronics():
    holes = S['plate_pi_holes_xy']
    cu, cv = S['pi_board_centre_plate_xy']
    hs = S['pi_standoff_height']
    pcb = D['pi_pcb_thickness']
    hat_h = S['hat_stack_height']
    u_min, v_min = cu - 42.5, cv - 28                 # non-USB end, HDMI/CSI edge (plate frame)
    h_pi = hs + pcb / 2                              # Pi PCB mid-plane above the plate top
    h_pi_top = hs + pcb
    h_hat = h_pi + hat_h                             # HAT PCB mid-plane
    h_hat_top = h_hat + D['hat_pcb_thickness'] / 2
    PI.update(u_min=u_min, v_min=v_min, cu=cu, cv=cv, h_pi=h_pi, h_pi_top=h_pi_top, h_hat=h_hat, h_hat_top=h_hat_top)
    pi = deck_box('Raspberry_Pi_4_PCB_85x56_transverse', (cu, cv, h_pi), (D['pi_pcb_length'], D['pi_pcb_width'], pcb), green, ELECTRONICS, 'pi', 280, .6)
    pi['dimension_source'] = 'nominal public PCB 85 x 56 mm, no community mesh; long axis across the car per the plate holes'
    PI['pi'] = pi
    for (hx, hy) in holes:
        cyl(f'Pi_M2p5_standoff_{hx:.0f}_{hy:.0f}', on_plate(hx, hy, 0), on_plate(hx, hy, hs), 2.4, brass, ELECTRONICS, 'pi', 265, n=6)
        cyl(f'Pi_M2p5_screw_head_{hx:.0f}_{hy:.0f}', on_plate(hx, hy, h_pi_top), on_plate(hx, hy, h_pi_top + 1.6), 2.2, silver, ELECTRONICS, 'pi', 280, n=16)
    sx, sy = (holes[1][0], holes[2][1])                # the unscrewed corner: spacer only
    o = cyl('Pi_corner_spacer_unscrewed', on_plate(sx, sy, 0), on_plate(sx, sy, hs), 2.4, plastic, ELECTRONICS, 'pi', 265, n=12)
    o['note'] = 'no plate hole at this corner (10-17 report: the adapter bar is solid below it)'
    # Pi 4 edge features, positions from the non-USB end (u) and the HDMI edge (v); nominal mechanical layout
    for name, du, dv, size, mat in [('Pi_USB_C', 11.2, 2.0, (9, 7, 3.2), silver), ('Pi_micro_HDMI_0', 26.0, 3.5, (7.5, 6.5, 3), silver), ('Pi_micro_HDMI_1', 39.5, 3.5, (7.5, 6.5, 3), silver), ('Pi_audio_jack', 54.0, 6.5, (7, 12.5, 6), plastic)]:
        deck_box(name, (u_min + du, v_min + dv, h_pi_top + size[2] / 2), size, mat, ELECTRONICS, 'pi', 280, .3)
    csi = S['pi_csi_connector']
    csi_u = u_min + csi['from_non_usb_end']
    csi_v = v_min + csi['from_hdmi_edge']
    csi_len = csi['length_along_short_axis']
    o = deck_box('Pi_CSI_connector', (csi_u, csi_v, h_pi_top + 1.25), (3.5, csi_len, 2.5), white, ELECTRONICS, 'pi', 280, .3)
    o['source'] = 'Pi 4 layout: between micro-HDMI1 and the audio jack; ribbon width along the short axis'
    PI['csi_u'], PI['csi_v'] = csi_u, csi_v
    anchor('CSI_pi', on_plate(csi_u, csi_v, h_pi_top + 2.5), o)
    for j, (dv_edge, name, size) in enumerate([(10.0, 'Pi_Ethernet_RJ45', (21, 16, 13.5)), (27.0, 'Pi_USB3_stack', (17, 15, 15.5)), (45.0, 'Pi_USB2_stack', (17, 15, 15.5))]):
        v = v_min + 56 - dv_edge
        deck_box(name, (u_min + 85 - size[0] / 2 + 1.5, v, h_pi_top + size[2] / 2), size, silver, ELECTRONICS, 'pi', 280, .5)
        deck_box('Pi_port_dark_insert_' + str(j), (u_min + 85 + 1.6, v, h_pi_top + 6.5), (.2, 12, 10), plastic, ELECTRONICS, 'pi', 280, .1)
        if j == 1:
            for zz in [h_pi_top + 4, h_pi_top + 10.5]:
                deck_box(f'Pi_USB3_blue_tongue_{zz:.0f}', (u_min + 85 + 1.7, v, zz), (.3, 9, 1), blue, ELECTRONICS, 'pi', 280)
    deck_box('Pi_BCM2711_package', (u_min + 36, v_min + 24, h_pi_top + 1.2), (15, 15, 2.4), silver, ELECTRONICS, 'pi', 280, .6)
    deck_box('Pi_RAM', (u_min + 36, v_min + 41, h_pi_top + .65), (13, 12, 1.3), plastic, ELECTRONICS, 'pi', 280, .3)
    deck_box('Pi_cooler_base', (u_min + 36, v_min + 24, h_pi_top + 3.4), (20, 20, 2), darkmetal, ELECTRONICS, 'pi', 280, .4)
    for i in range(8):
        deck_box('Pi_cooler_fin_' + str(i), (u_min + 36 - 9 + i * 2.5, v_min + 24, h_pi_top + 6.9), (.8, 19, 5), darkmetal, ELECTRONICS, 'pi', 280, .2)
    # 40-pin header along the GPIO (front) edge, centred between the two holes on that edge
    gu, gv = u_min + 32.5, v_min + 56 - 3.5
    deck_box('Pi_GPIO_40pin', (gu, gv, h_pi_top + 4), (51, 5, 8), plastic, ELECTRONICS, 'pi', 280, .2)
    for i in range(20):
        for dv in [-1.27, 1.27]:
            cyl(f'GPIO_pin_{i}_{dv:+.0f}', on_plate(gu - 24.13 + i * 2.54, gv + dv, h_pi_top + 5), on_plate(gu - 24.13 + i * 2.54, gv + dv, h_pi_top + 14), .32, gold, ELECTRONICS, 'pi', 280, n=6)
    text3d('Pi_silkscreen', 'Raspberry Pi 4', on_plate(u_min + 20, v_min + 48, h_pi_top + .05), 2.0, white, ELECTRONICS, 'pi', 280, rot=(0, -math.radians(D['deck_pitch_deg']), math.radians(90)))
    # Waveshare Servo Driver HAT on the stacking header + 4 standoffs (nominal PCB; layout illustrative)
    hat = deck_box('Waveshare_Servo_Driver_HAT_PCB_65x56p5', (cu - 10, cv, h_hat), (D['hat_pcb_length'], D['hat_pcb_width'], D['hat_pcb_thickness']), pcbblue, ELECTRONICS, 'hat', 325, .6)
    hat['dimension_source'] = 'nominal public 65 x 56.5 mm PCB; offline unverified'
    PI['hat'] = hat
    hat_u_min, hat_v_min = cu - 10 - 32.5, cv - 28.25
    deck_box('HAT_GPIO_stackable_header', (gu, gv, h_hat - D['hat_pcb_thickness'] / 2 - 7.5), (51, 5, 15), plastic, ELECTRONICS, 'hat', 325, .2)
    for (hx, hy) in holes + [[holes[1][0], holes[2][1]]]:
        cyl(f'HAT_M2p5_standoff_{hx:.0f}_{hy:.0f}', on_plate(hx, hy, h_pi_top), on_plate(hx, hy, h_hat - D['hat_pcb_thickness'] / 2), 2.4, brass, ELECTRONICS, 'hat', 325, n=6)
        cyl(f'HAT_M2p5_screw_head_{hx:.0f}_{hy:.0f}', on_plate(hx, hy, h_hat_top), on_plate(hx, hy, h_hat_top + 1.6), 2.2, silver, ELECTRONICS, 'hat', 325, n=16)
    deck_box('HAT_PCA9685', (cu - 10, cv, h_hat_top + .9), (8, 8, 1.8), plastic, ELECTRONICS, 'hat', 325, .3)
    deck_box('HAT_buck_inductor', (cu - 10 + 18, cv + 8, h_hat_top + 3), (8, 8, 6), darkmetal, ELECTRONICS, 'hat', 325, .4)
    for i, du in enumerate([-18, 8]):
        cyl('HAT_capacitor_' + str(i), on_plate(cu - 10 + du, cv + 14, h_hat_top), on_plate(cu - 10 + du, cv + 14, h_hat_top + 6), 2.8, silver, ELECTRONICS, 'hat', 325)
    # PWM block: 16 channels x 3 pins along the rear edge, ch0 at the car-left end
    pwm_v = hat_v_min + 3.5
    PI['pwm'] = {}
    for ch in range(16):
        u = hat_u_min + 65 / 2 - 19.05 + ch * 2.54
        deck_box('HAT_PWM_' + str(ch) + '_header', (u, pwm_v, h_hat_top + 1.5), (2.5, 8, 3), plastic, ELECTRONICS, 'hat', 325)
        for row, dv in [('PWM', -2.54), ('V+', 0), ('GND', 2.54)]:
            cyl(f'HAT_PWM_{ch}_pin_{row}', on_plate(u, pwm_v + dv, h_hat_top + 1.5), on_plate(u, pwm_v + dv, h_hat_top + 8), .3, gold, ELECTRONICS, 'hat', 325, n=6)
        PI['pwm'][ch] = (u, pwm_v)
    PI['h_pin_top'] = h_hat_top + 8
    vx, vy = S['hat_vin_terminal_plate_xy']
    vin = deck_box('HAT_VIN_screw_terminal', (vx, vy, h_hat_top + 4), (9, 12, 8), wiregreen, ELECTRONICS, 'hat', 325, .4)
    for j, dv in enumerate([-2.54, 2.54]):
        cyl('HAT_VIN_screw_' + ['minus', 'plus'][j], on_plate(vx, vy + dv, h_hat_top + 8), on_plate(vx, vy + dv, h_hat_top + 9), 1.5, silver, ELECTRONICS, 'hat', 325, n=16)
        anchor('VIN_' + ['minus', 'plus'][j], on_plate(vx, vy + dv, h_hat_top + 9), vin)
    text3d('HAT_silkscreen', 'SERVO DRIVER HAT', on_plate(cu - 10, cv + 20, h_hat_top + .05), 2.2, white, ELECTRONICS, 'hat', 325, rot=(0, -math.radians(D['deck_pitch_deg']), math.radians(90)))
    # Camera board perpendicular to the optical axis (Astra); FFC connector on its back at the bottom edge
    C = np.array([D['camera_' + a] for a in 'xyz'])
    a = math.radians(D['camera_pitch_deg'])
    forward = np.array([math.cos(a), 0, -math.sin(a)])
    up = np.array([math.sin(a), 0, math.cos(a)])
    left = np.array([0, 1, 0])
    pc = C - forward * 9
    o = box('Camera_Module_2_nominal_PCB', pc, (D['camera_board_thickness'], D['camera_board_width'], D['camera_board_height']), green, ELECTRONICS, 'camera', 300, .4)
    o.rotation_euler[1] = a
    o['estimated_variant'] = True
    PI['camera_board'] = o
    cyl('Camera_lens_barrel', C - forward * 5, C + forward * 1, 4.2, plastic, ELECTRONICS, 'camera', 300)
    cyl('Camera_lens_glass', C + forward * .9, C + forward * 1.2, 3.3, glass, ELECTRONICS, 'camera', 300)
    for y in [-10.5, 10.5]:
        for z in [-8.5, 4.5]:
            q = pc + left * y + up * z
            cyl('Camera_mount_M2_' + str(y) + '_' + str(z), q - forward * 2, q + forward * 2, 1.5, silver, ELECTRONICS, 'camera', 300, n=16)
    cc = pc - forward * 2.3 - up * 9.5
    o = box('Camera_FFC_connector', cc, (3, 18, 3.5), plastic, ELECTRONICS, 'camera', 300, .2)
    o.rotation_euler[1] = a
    anchor('CSI_camera', cc - up * 1.75, o)
    PI['cam_fwd'], PI['cam_up'], PI['cam_left'] = forward, up, left
    # Tail LED: KY-016 module (5 mm RGB LED on a 19 x 15 PCB) lying on the Back bracket's raised rear pad, LED bent to point
    # rearward, 4 header pins up at its front end. ESTIMATE: never photographed; the bracket has no vertical face for a holder.
    ledmat = material('Estimated blue tail LED', (.005, .06, .8), .1, .18)
    ps = ledmat.node_tree.nodes.get('Principled BSDF')
    ps.inputs['Emission Color'].default_value = (.005, .04, 1, 1)
    ps.inputs['Emission Strength'].default_value = 1.5
    pad_h = 22.0                      # Back STL: raised pad top at z 26 = 22 above the plate top (occupancy map)
    mod = box('Tail_LED_KY016_module_ESTIMATE', dt((0, -70, 4 + pad_h + .8), 'back'), (19, 15, 1.6), green, TAIL, 'tail', 300, .3, rot=deck_rot())
    mod['estimated'] = True
    mod['sd_mm'] = [15, 10, 15]
    cyl('Tail_LED_body_ESTIMATE', dt((0, -76, 4 + pad_h + 4.5), 'back'), dt((0, -84, 4 + pad_h + 4.5), 'back'), 2.5, ledmat, TAIL, 'tail', 300, n=32)
    cyl('Tail_LED_flange_ESTIMATE', dt((0, -76, 4 + pad_h + 4.5), 'back'), dt((0, -77, 4 + pad_h + 4.5), 'back'), 3.0, ledmat, TAIL, 'tail', 300, n=32)
    tail = bpy.data.objects.new('tail_LED_ESTIMATE', None)
    MARKERS.objects.link(tail)
    tail.parent = BASE
    tail.location = Vector(dt((0, -84, 4 + pad_h + 4.5), 'back')) * M
    tail.empty_display_type = 'SPHERE'
    tail.empty_display_size = .005
    tail['estimated'] = True
    tail['sd_mm'] = [15, 10, 15]
    for j, (name, dx) in enumerate([('R', -3.81), ('G', -1.27), ('B', 1.27), ('GND', 3.81)]):
        cyl('Tail_LED_pin_' + name, dt((dx, -62.5, 4 + pad_h + 1.6), 'back'), dt((dx, -62.5, 4 + pad_h + 9), 'back'), .3, gold, TAIL, 'tail', 300, n=6)
        anchor('LED_' + name, dt((dx, -62.5, 4 + pad_h + 9), 'back'), mod)


# ----------------------------------------------------------------------------- tub internals (Astra's parts + the photographed connectors)
def build_internal():
    mx, my, mz = (A['motor_' + a] for a in 'xyz')
    L = A['motor_length']
    r = A['motor_diameter'] / 2
    can = cyl('Motor_540_size_can', (mx - L / 2, my, mz), (mx + L / 2, my, mz), r, silver, INTERNAL, 'motor', 95, n=48)
    for x in [mx - L / 2, mx + L / 2]:
        cyl('Motor_endbell_' + str(x), (x - .8, my, mz), (x + .8, my, mz), r * .95, darkmetal, INTERNAL, 'motor', 95)
    for j in range(13):
        a = math.radians(5 + j * 13)
        yy = my - math.cos(a) * (r + 1)
        zz = mz + math.sin(a) * (r + 1)
        o = box('Motor_blue_heatsink_fin_' + str(j), (mx - 5, yy, zz), (22, 1.1, 5), blue, INTERNAL, 'motor', 95, .25)
        o.rotation_euler[0] = a - math.pi / 2
    for j, a in enumerate([-.65, .65, 2.5]):
        yy = my + r * math.cos(a)
        zz = mz + r * math.sin(a)
        o = box('Motor_vent_' + str(j), (mx + 15, yy, zz), (8, 1, 4), black, INTERNAL, 'motor', 95, 1)
        o.rotation_euler[0] = a
    # brush tabs on the front end-bell, outboard-lower quadrant (photos #14 #15)
    for name, th in [('pos', math.radians(205)), ('neg', math.radians(245))]:
        q = (mx + L / 2 + 1.5, my + (r - 2) * math.cos(th), mz + (r - 2) * math.sin(th))
        o = box('Motor_tab_' + name, q, (2.5, 3, 1.2), gold, INTERNAL, 'motor', 95)
        anchor('motor_' + name, (q[0] + 1.2, q[1], q[2]), can)
    bx, by, bz = (A['battery_' + a] for a in 'xyz')
    sz = [A['battery_' + a] for a in ['length', 'width', 'height']]
    wrap = material('Blue battery shrink wrap', (.009, .08, .62), .12, .3)
    pack = box('LiPo_blue_wrapped_pack', (bx, by, bz), sz, wrap, INTERNAL, 'battery', 110, 4)
    for yy in [by - 6, by + 6]:
        tube('Battery_retainer_rail_' + str(yy), [(bx - 31, yy, bz + 11), (bx, yy, bz + 14), (bx + 31, yy, bz + 11)], 1.5, plastic, INTERNAL, 'battery', 110)
    box('Battery_centre_strap', (bx, by, bz + 13), (8, 30, 2), plastic, INTERNAL, 'battery', 110, .8)
    bL = sz[0]
    rear = bx - bL / 2
    top = bz + sz[2] / 2
    # the pack's leads leave its rear end (photos #9 #14 #15): main red/black and the 3-wire balance lead
    for name, yy, zz in [('main_pos', by - 3, bz + 3), ('main_neg', by + 3, bz + 3), ('balance', by + 10, bz - 2)]:
        anchor('battery_' + name, (rear - 1, yy, zz), pack)
    # black 2-pin connector pair lying on top of the pack (photos #9 #14 #16)
    con = box('Battery_main_2pin_connector_pair', (bx - 20, by, top + 3.5), (12, 8, 7), black, INTERNAL, 'battery', 110, 1)
    for name, dx, dy in [('bat_pos', -6, -2), ('bat_neg', -6, 2), ('esc_pos', 6, -2), ('esc_neg', 6, 2)]:
        anchor('con2_' + name, (bx - 20 + dx, by + dy, top + 3.5), con)
    ex, ey, ez = (A['esc_' + a] for a in 'xyz')
    esz = [A['esc_' + a] for a in ['length', 'width', 'height']]
    esc = box('ESC_case', (ex, ey, ez), esz, plastic, INTERNAL, 'esc', 125, 1.3)
    label = material('ESC pale label', (.55, .57, .51), 0, .8)
    box('ESC_label', (ex, ey, ez + esz[2] / 2 + .1), (22, 20, .2), label, INTERNAL, 'esc', 125)
    text3d('ESC_label_print', 'BRUSHED\nESC', (ex, ey - 4, ez + esz[2] / 2 + .3), 2.5, black, INTERNAL, 'esc', 125)
    cyl('ESC_green_QC_sticker', (ex + 8, ey + 7, ez + esz[2] / 2 + .2), (ex + 8, ey + 7, ez + esz[2] / 2 + .4), 3, wiregreen, INTERNAL, 'esc', 125)
    box('ESC_power_switch', (ex - 9, ey + 15, ez + 1), (6, 3, 4), orange, INTERNAL, 'esc', 125, .5)
    erear = ex - esz[0] / 2
    eleft = ey + esz[1] / 2
    eright = ey - esz[1] / 2
    etop = ez + esz[2] / 2
    for name, q in [('motor_pos', (ex - 8, eright - 1, ez + 2)), ('motor_neg', (ex - 3, eright - 1, ez + 2)), ('power_pos', (erear + 3, ey - 2, etop + 1)), ('power_neg', (erear + 3, ey + 2, etop + 1)), ('signal', (ex - 8, eleft + 1, ez + 4))]:
        anchor('esc_' + name, q, esc)
    # two 3.5 mm bullets in clear heat-shrink, cable-tied together over the tub spine, ahead of the motor's front end (photos #14 #15)
    bxc = mx + L / 2 + 12
    bz0 = D['rail_top_z'] + 6
    for j, (yy, name) in enumerate([(-6.0, 'pos'), (-0.5, 'neg')]):
        cyl('Motor_bullet_' + name, (bxc - 4, yy, bz0), (bxc + 4, yy, bz0), 1.8, gold, WIRING, 'esc', 125)
        hs_ = cyl('Motor_bullet_heatshrink_' + name, (bxc - 8, yy, bz0), (bxc + 8, yy, bz0), 2.6, heatshrink, WIRING, 'esc', 125)
        anchor('bullet_' + name + '_motor_side', (bxc - 8, yy, bz0), hs_)
        anchor('bullet_' + name + '_esc_side', (bxc + 8, yy, bz0), hs_)
    box('Motor_bullet_cable_tie', (bxc, -3.25, bz0), (2.2, 10.9, 6.6), black, WIRING, 'esc', 125, .3)
    sx, sy, sz_ = (A['servo_' + a] for a in 'xyz')
    ssz = [A['servo_' + a] for a in ['length', 'width', 'height']]
    servo = box('Steering_servo', (sx, sy, sz_), ssz, plastic, INTERNAL, 'servo', 125, 1)
    cyl('Steering_servo_output', (sx + 8, sy - 6, sz_ + 5), (sx + 8, sy - 12, sz_ + 5), 3, white, INTERNAL, 'servo', 125)
    box('Steering_servo_white_horn', (sx + 8, sy - 12, sz_ + 5), (13, 2.5, 4), white, INTERNAL, 'servo', 125, 1)
    tube('Steering_drag_link', [(sx + 14, sy - 12, sz_ + 5), (D['wheelbase'] - 4, -26, D['wheel_radius'] + 5)], 1.1, silver, INTERNAL, 'servo', 125)
    anchor('servo_lead', (sx - ssz[0] / 2 - 1, sy, sz_ - ssz[2] / 2 + 4), servo)
    bpy.context.view_layer.update()


# ----------------------------------------------------------------------------- fasteners (Astra's)
def build_fasteners():
    for i, (x, y) in enumerate([(20.25, 44.33), (0, 49.67), (-20.25, 44.33), (20.25, -44.33), (0, -49.67), (-20.25, -44.33)]):
        q = np.array(dt((x, y, 7)))
        cyl('Deck_M2p5_screw_' + str(i), q - [0, 0, 11], q + [0, 0, 1], 1.25, silver, FASTENERS, 'fasteners', 245, n=16)
        cyl('Deck_screw_head_' + str(i), q, q + [0, 0, 1.3], 2.4, silver, FASTENERS, 'fasteners', 245, n=24)
        for sg in [-1, 1]:
            tube('Deck_screw_cross_' + str(i) + '_' + str(sg), [q + [-1.2, sg * 1.2, 1.4], q + [1.2, -sg * 1.2, 1.4]], .16, darkmetal, FASTENERS, 'fasteners', 245)
    for x in [32, 123]:
        for y in [-35, 34]:
            cyl('Tub_fastener_' + str(x) + '_' + str(y), (x, y, D['rail_top_z'] - .5), (x, y, D['rail_top_z'] + 1), 2, silver, FASTENERS, 'fasteners', 145, n=16)


# ----------------------------------------------------------------------------- cabling: anchors, openings, connectors (Fable's logic on Astra's parts)
CABLES = []


def slot_point(name, h, du=0.0, dv=0.0):
    sx, sy, _, _ = S['plate_slots'][name]
    return on_plate(sx + du, sy + dv, h)


def cr_samples(pts, n=12, alpha=.5):
    """Centripetal Catmull-Rom through the waypoints: passes every point, no overshoot loops between close points."""
    P_ = [np.array(p, float) for p in pts]
    if len(P_) < 3:
        return P_
    ext = [P_[0] - (P_[1] - P_[0])] + P_ + [P_[-1] + (P_[-1] - P_[-2])]
    out = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]

        def tj(ti, pi, pj):
            return ti + max(np.linalg.norm(pj - pi), 1e-6) ** alpha
        t0 = 0.0
        t1 = tj(t0, p0, p1)
        t2 = tj(t1, p1, p2)
        t3 = tj(t2, p2, p3)
        for t in np.linspace(t1, t2, n, endpoint=False):
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    out.append(P_[-1])
    return out


def cable(name, pts, r, mat, net, a_name, b_name, kind, lift=350, offset=(0, 0, 0)):
    """Smooth 3D wire through pts (mm); its ends are the anchors a/b (checked later). Stores Fable's `ends` and Astra's net.
    `offset` shifts the whole conductor sideways (flat multi-conductor leads); the connectivity check allows it."""
    off = np.array(offset, float)
    pts = [np.array(p, float) + off for p in pts]
    samples = cr_samples(pts)
    o = tube(name, samples, r, mat, WIRING, 'wiring', lift, bezier=False)
    o.data.splines[0].use_smooth = True
    o['samples'] = [list(map(float, q)) for q in samples]
    o['offset_mm'] = off.tolist()
    o['electrical_net'] = net
    o['anchor_a'] = a_name
    o['anchor_b'] = b_name
    o['ends'] = [list(map(float, pts[0])), list(map(float, pts[-1]))]
    o['wire_radius_mm'] = r
    o['kind'] = kind
    o['illustrative_routing_accuracy_mm'] = 10
    CABLES.append(o)
    return o


def bundle(name, pts, r, mats, net, a_name, b_name, kind, lateral):
    """Flat multi-conductor lead: one tube per conductor, side by side along `lateral` (mm offsets)."""
    k = len(mats)
    for j, mat in enumerate(mats):
        off = np.array(lateral, float) * (j - (k - 1) / 2) * (2 * r + .2)
        o = cable(f'{name}_{j}', pts, r, mat, net, a_name, b_name, kind, offset=off)
        o['conductor'] = j


def plug_jr(name, ch, h_top):
    """3-pin JR plug on PWM channel `ch`; returns the lead entry point on its top."""
    u, v = PI['pwm'][ch]
    o = deck_box(name, (u, v, h_top - 4.5), (2.5, 7.6, 9), black, WIRING, 'hat', 325, .2)
    anchor(name, on_plate(u, v, h_top), PI['hat'])
    return on_plate(u, v, h_top)


def plug_dupont(name, ch, row, h_top):
    u, v = PI['pwm'][ch]
    dv = {'PWM': -2.54, 'V+': 0, 'GND': 2.54}[row]
    deck_box(name, (u, v + dv, h_top - 7), (2.54, 2.54, 14), black, WIRING, 'hat', 325, .15)
    anchor(name, on_plate(u, v + dv, h_top), PI['hat'])
    return on_plate(u, v + dv, h_top)


def ribbon(name, path, widths, net, a_name, b_name, width=16.0):
    """Flat FFC ribbon: centripetal Catmull-Rom through `path` (mm). The width direction is horizontal and perpendicular to
    the local tangent (a ribbon lying flat bends only about its width axis); on vertical runs it keeps the previous width,
    and `widths` gives the start/end directions (connector orientation) for the first/last samples."""
    path = np.array(path, float)
    pts = cr_samples(path, n=14)
    P_ = np.array(pts)
    ws = []
    prev = np.array(widths[0], float)
    prev /= np.linalg.norm(prev)
    for i in range(len(P_)):
        t = P_[min(i + 1, len(P_) - 1)] - P_[max(i - 1, 0)]
        t /= max(np.linalg.norm(t), 1e-9)
        w = np.cross([0, 0, 1], t)
        n = np.linalg.norm(w)
        if n < .35:                      # vertical-ish run: keep the width direction
            w = prev
        else:
            w = w / n
            if np.dot(w, prev) < 0:
                w = -w
        ws.append(w)
        prev = w
    wend = np.array(widths[-1], float)
    wend /= np.linalg.norm(wend)
    for i in range(1, 8):                # blend the last samples into the connector's orientation
        k = len(P_) - i
        f = (8 - i) / 8
        w = ws[k] * (1 - f) + wend * f
        ws[k] = w / np.linalg.norm(w)
    vs = []
    for q, w in zip(pts, ws):
        vs.extend([q - w * width / 2, q + w * width / 2])
    faces = [(i * 2, i * 2 + 1, i * 2 + 3, i * 2 + 2) for i in range(len(pts) - 1)]
    o = mesh(name, vs, faces, white, WIRING, 'wiring', 350, True)
    sol = o.modifiers.new('Ribbon thickness', 'SOLIDIFY')
    sol.thickness = .00015
    sol.offset = 0
    o['electrical_net'] = net
    o['anchor_a'] = a_name
    o['anchor_b'] = b_name
    o['ends'] = [path[0].tolist(), path[-1].tolist()]
    o['kind'] = 'ribbon'
    o['wire_radius_mm'] = .1
    seg = np.diff(np.array(pts), axis=0)
    o['length_mm'] = float(np.linalg.norm(seg, axis=1).sum())
    o['samples'] = [list(map(float, p)) for p in pts]
    CABLES.append(o)
    for i, (q, w) in enumerate([(pts[0], ws[0]), (pts[-1], ws[-1])]):
        d = np.array(pts[1] if i == 0 else pts[-2]) - q
        d /= np.linalg.norm(d)
        c = q + d * 2.5
        t = np.cross(w, d)
        vs = [c + w * s * width / 2 + d * s2 * 2.5 + t * s3 * .25 for s3 in (-1, 1) for s2 in (-1, 1) for s in (-1, 1)]
        mesh('CSI_blue_stiffener_' + str(i), vs, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 2, 6, 4), (1, 5, 7, 3), (0, 4, 5, 1), (2, 3, 7, 6)], blue, WIRING, 'wiring', 350)
    return o


def build_wiring(mode='assembled'):
    """Every route starts and ends on an anchor that sits on the part it connects; intermediate waypoints are expressed
    relative to those parts and to the plate's openings. mode='exploded' uses direct routes between the lifted anchors."""
    for o in list(CABLES):
        bpy.data.objects.remove(o, do_unlink=True)
    CABLES.clear()
    for o in [o for o in WIRING.objects if o.name.startswith('CSI_blue_stiffener') or (mode == 'assembled' and o.name.startswith(('Plug_', 'Jumper_housing_', 'Balance_JST')))]:
        bpy.data.objects.remove(o, do_unlink=True)
    fwd, left, up = deck_axes()
    hp = PI['h_pin_top']
    H_JR = hp + 3.5          # JR plug top above the plate (plug 9 mm tall, 5.5 of it on the pins)
    H_DU = hp + 9.0          # DuPont housing top (14 mm housing standing on the header base)
    E = lambda n: apos(n)
    if mode == 'assembled':
        # --- plugs on the HAT (connector housings, on the pins)
        ch0 = plug_jr('Plug_JR_ch0_ESC', 0, H_JR)
        ch1 = plug_jr('Plug_JR_ch1_servo', 1, H_JR)
        led_pins = {'R': plug_dupont('Jumper_housing_ch2_R', 2, 'PWM', H_DU), 'G': plug_dupont('Jumper_housing_ch3_G', 3, 'PWM', H_DU),
                    'B': plug_dupont('Jumper_housing_ch4_B', 4, 'PWM', H_DU), 'GND': plug_dupont('Jumper_housing_ch5_GND', 5, 'GND', H_DU)}
    else:
        ch0, ch1 = E('Plug_JR_ch0_ESC'), E('Plug_JR_ch1_servo')
        led_pins = {k: E('Jumper_housing_' + v) for k, v in [('R', 'ch2_R'), ('G', 'ch3_G'), ('B', 'ch4_B'), ('GND', 'ch5_GND')]}
    if mode == 'exploded':
        def direct(a, b, bulge=(0, 0, 25)):
            a = np.array(a, float)
            b = np.array(b, float)
            return [a, a + [0, 0, 8], (a + b) / 2 + np.array(bulge), b + [0, 0, 8], b]
        bundle('PWM0_ESC_lead', direct(E('esc_signal'), ch0), WR['esc_signal'], [brown, orange], 'HAT PWM0 -> ESC signal (red removed)', 'esc_signal', 'Plug_JR_ch0_ESC', 'servo_lead', (0, 1, 0))
        bundle('PWM1_steering_lead', direct(E('servo_lead'), ch1), WR['servo_lead'], [brown, red, orange], 'HAT PWM1 -> steering servo', 'servo_lead', 'Plug_JR_ch1_servo', 'servo_lead', (0, 1, 0))
        for name, mat in [('R', red), ('G', wiregreen), ('B', wireblue), ('GND', black)]:
            cable('Tail_LED_jumper_' + name, direct(E('LED_' + name), led_pins[name], (0, 0, 15)), WR['jumper'], mat, 'HAT ch2/3/4 + GND -> tail LED ' + name, 'LED_' + name, 'Jumper_housing_ch' + {'R': '2_R', 'G': '3_G', 'B': '4_B', 'GND': '5_GND'}[name], 'jumper')
        for name, mat, tgt in [('red', red, 'VIN_plus'), ('black', black, 'VIN_minus')]:
            cable('Balance_' + name, direct(E('battery_balance') + [0, 2 if name == 'red' else -2, 0], E(tgt), (0, 0, 40)), WR['balance'], mat, 'balance lead -> HAT VIN', 'battery_balance', tgt, 'balance')
        for name, mat, a, b in [('pos', red, 'con2_bat_pos', 'battery_main_pos'), ('neg', black, 'con2_bat_neg', 'battery_main_neg')]:
            cable('Battery_main_' + name, direct(E(a), E(b), (0, 0, 6)), WR['battery_main'], mat, 'battery 2-pin -> connector', a, b, 'battery_main')
        for name, mat, a, b in [('pos', red, 'con2_esc_pos', 'esc_power_pos'), ('neg', black, 'con2_esc_neg', 'esc_power_neg')]:
            cable('ESC_power_' + name, direct(E(a), E(b), (0, 0, 10)), WR['battery_main'], mat, 'connector -> ESC power', a, b, 'battery_main')
        for name, mat in [('pos', orange), ('neg', black)]:
            cable('Motor_lead_' + name, direct(E('motor_' + name), E('bullet_' + name + '_motor_side'), (0, 0, 6)), WR['motor'], mat, 'motor -> bullet', 'motor_' + name, 'bullet_' + name + '_motor_side', 'motor')
            cable('ESC_motor_lead_' + name, direct(E('bullet_' + name + '_esc_side'), E('esc_motor_' + name), (0, 0, 6)), WR['motor'], mat, 'bullet -> ESC', 'bullet_' + name + '_esc_side', 'esc_motor_' + name, 'motor')
        a = E('CSI_pi')
        b = E('CSI_camera')
        ribbon('CSI_white_16mm_ribbon', [a, a + [0, 0, 12], (a + b) / 2 + [0, 0, 30], b - PI['cam_up'] * 12, b], [(1, 0, 0), (0, 1, 0)], 'Pi CSI -> camera', 'CSI_pi', 'CSI_camera')
        return
    # ---------------- assembled routes (waypoints relative to the parts and to the plate's openings; see README)
    # ESC signal lead: ESC (front-left tub) -> up through the front-left slot (outside the 60 mm adapter bar) -> under the Pi's
    # left end -> behind the Pi's rear edge -> up into the ch0 plug from above. Brown GND + orange signal; red V+ removed (doc).
    esc = E('esc_signal')
    pts = [esc, esc + [-2, 3, 5], slot_point('front_left', -10, 0, -2), slot_point('front_left', 3, 0, -2), np.array(on_plate(PI['u_min'] - 1.5, PI['v_min'] + 7, 4)),
           np.array(on_plate(PI['u_min'] + 1.5, PI['v_min'] - 8, 5)), np.array(on_plate(PI['u_min'] + 2, PI['v_min'] - 9, 24)), np.array(ch0) + up * 12 - fwd * 9, np.array(ch0) + up * 10 - fwd * 2.5, np.array(ch0) + up * 4.5, np.array(ch0)]
    bundle('PWM0_ESC_lead', pts, WR['esc_signal'], [brown, orange], 'HAT PWM0 -> ESC signal; red V+ removed (doc)', 'esc_signal', 'Plug_JR_ch0_ESC', 'servo_lead', (0, 1, 0))
    # Steering servo lead: servo (front-right tub) -> rearward under the plate, over the motor and its heatsink -> up through
    # the rear-right slot (behind the Pi) -> along the rear of the stack at mid-height -> up into the ch1 plug from above.
    # (The plate window is not an opening: the adapter bar runs under all of it.)
    sv = E('servo_lead')
    u1, v1 = PI['pwm'][1]
    pts = [sv, sv + [-5, -2, 8], np.array([sv[0] - 17, -33, D['tub_bottom_z'] + 42]), np.array([sv[0] - 31, -35, D['deck_bottom_z'] + .5]), slot_point('rear_right', -6),
           slot_point('rear_right', 3), np.array(on_plate(32, PI['v_min'] - 11, 9)), np.array(on_plate(32, PI['v_min'] - 12, 20)), np.array(on_plate(u1 + 3, PI['v_min'] - 12, 21)),
           np.array(on_plate(u1, PI['v_min'] - 10, 34)), np.array(ch1) + up * 12 - fwd * 9, np.array(ch1) + up * 10 - fwd * 2.5, np.array(ch1) + up * 4.5, np.array(ch1)]
    bundle('PWM1_steering_lead', pts, WR['servo_lead'], [brown, red, orange], 'HAT PWM1 -> steering servo (doc)', 'servo_lead', 'Plug_JR_ch1_servo', 'servo_lead', (1, 0, 0))
    # Tail LED jumpers: module pins on the Back bracket -> forward over the plate's rear -> down into the DuPont housings.
    for j, (name, mat) in enumerate([('R', red), ('G', wiregreen), ('B', wireblue), ('GND', black)]):
        a = E('LED_' + name)
        b = np.array(led_pins[name])
        pts = [a, a + [0, 0, 6], np.array(on_plate(-10 + j * 4, -46, 40)), np.array(on_plate(-16 + j * 3, -26, 46)), b + up * 13 - fwd * 9, b + up * 11 - fwd * 2.5, b + up * 5, b]
        cable('Tail_LED_jumper_' + name, pts, WR['jumper'], mat, 'HAT ch2/ch3/ch4 PWM + GND -> KY-016 tail LED (position estimated)', 'LED_' + name,
              'Jumper_housing_ch' + {'R': '2_R', 'G': '3_G', 'B': '4_B', 'GND': '5_GND'}[name], 'jumper')
    # Balance lead: leaves the pack's rear end (photo), up through the rear-left slot, JST-XH housing on the plate; a 3-pin pigtail
    # carries red/black on to the VIN screws (doc); the white middle wire stops at the housing.
    bal = E('battery_balance')
    jst = np.array(slot_point('rear_left', 4.5, 0, 17))
    jst_box = deck_box('Balance_JST_XH_3pin_pair', (S['plate_slots']['rear_left'][0], S['plate_slots']['rear_left'][1] + 17, 4.5), (7.9, 11.5, 7), white, WIRING, 'deck', 195, .5)
    anchor('JST_battery_side', jst - fwd * 5.75, jst_box)
    anchor('JST_hat_side', jst + fwd * 5.75, jst_box)
    for j, (name, mat) in enumerate([('red', red), ('white_UNCONNECTED', white), ('black', black)]):
        pts = [bal, bal + [-8, 4, 3], slot_point('rear_left', -8), slot_point('rear_left', 2), E('JST_battery_side') - fwd * 4, E('JST_battery_side')]
        cable('Balance_' + name, pts, WR['balance'], mat, '3-pin balance lead (JST-XH) -> VIN pigtail; white middle wire not connected', 'battery_balance', 'JST_battery_side', 'balance', offset=(0, (1 - j) * 1.4, 0))
    vin_plus, vin_minus = E('VIN_plus'), E('VIN_minus')
    for name, mat, tgt, off in [('red', red, vin_plus, (0, 1.4, 0)), ('black', black, vin_minus, (0, -1.4, 0))]:
        pts = [E('JST_hat_side'), E('JST_hat_side') + fwd * 2.5 + left * 1.5, np.array(on_plate(-38, 0, 5.5)), np.array(on_plate(-47.5, 1.6, 4)), np.array(on_plate(-51, -1.4, 12)), np.array(on_plate(-50, -8, 20)), np.array(on_plate(-51, -6, 32)), tgt + up * 6 + left * 6 - np.array(off), tgt + up * 3 + left * 1.5 - np.array(off), tgt - np.array(off)]
        cable('VIN_pigtail_' + name, pts, WR['balance'], mat, 'JST pigtail -> HAT VIN ' + ('+' if name == 'red' else '-'), 'JST_hat_side', 'VIN_plus' if name == 'red' else 'VIN_minus', 'balance', offset=off)
    # Battery main lead: rear end of the pack, up and over onto the 2-pin connector on the pack; the ESC's leads go on forward.
    for name, mat, a, b in [('pos', red, 'battery_main_pos', 'con2_bat_pos'), ('neg', black, 'battery_main_neg', 'con2_bat_neg')]:
        pa, pb = E(a), E(b)
        pts = [pa, pa + [-7, 0, 1], pa + [-11, 0, 7], pa + [-9, 0, 14], pb + [-8, 0, 3.5], pb]
        cable('Battery_main_' + name, pts, WR['battery_main'], mat, 'battery 2-pin main lead -> connector on the pack (photo)', a, b, 'battery_main')
    strap_top = A['battery_z'] + 14
    for name, mat, a, b in [('pos', red, 'con2_esc_pos', 'esc_power_pos'), ('neg', black, 'con2_esc_neg', 'esc_power_neg')]:
        pa, pb = E(a), E(b)
        pts = [pa, pa + [6, 0, 2], np.array([A['battery_x'], pa[1], strap_top + 3.5]), np.array([A['battery_x'] + 22, pa[1], strap_top + 1.5]), pb + [-1, 0, 7], pb + [0, 0, 3], pb]
        cable('ESC_power_lead_' + name, pts, WR['battery_main'], mat, 'connector -> ESC power input', a, b, 'battery_main')
    # Motor leads: brush tabs (outboard-lower quadrant of the front end-bell) -> around the end-bell -> bullets ahead of the
    # motor over the spine; the ESC's motor leads loop from the bullets back into its rear face (photo #14).
    for name, mat in [('pos', orange), ('neg', black)]:
        a, b = E('motor_' + name), E('bullet_' + name + '_motor_side')
        pts = [a, a + [3, 3, -3 if name == 'pos' else 1], np.array([a[0] + 3.5, -22, 31]), np.array([a[0] + 2.5, -10, 30]), b + ([-1.5, -4, -8.8] if name == 'pos' else [-1.5, -5.5, -3.3]), b + ([-.5, -1, -2] if name == 'pos' else [-2, -2, .3]), b]
        cable('Motor_lead_' + name, pts, WR['motor'], mat, 'motor brush tab -> bullet (photos #14 #15)', 'motor_' + name, 'bullet_' + name + '_motor_side', 'motor')
        a, b = E('bullet_' + name + '_esc_side'), E('esc_motor_' + name)
        pts = [a, a + [5, 2, 1], b + [-3, -1, 5], b + [0, -.5, 2], b]
        cable('ESC_motor_lead_' + name, pts, WR['motor'], mat, 'bullet -> ESC brushed output', 'bullet_' + name + '_esc_side', 'esc_motor_' + name, 'motor')
    # CSI ribbon: up out of the Pi's connector (width along the car), bends toward the car's left under the HAT (shifted 4 mm
    # forward to clear the HAT standoff), leaves the stack at its left end, twists to run forward beside the stack, forward past
    # the plate outboard of the upright's shelf, inboard and up behind the upright's ramp into the camera's connector from below.
    a = E('CSI_pi')
    b = E('CSI_camera')
    cu, cv = PI['csi_u'], PI['csi_v']
    ul = PI['u_min']
    cf, cup, cl = PI['cam_fwd'], PI['cam_up'], PI['cam_left']
    path = [a, a + up * 7, np.array(on_plate(cu - 6, cv + 1, PI['h_pi_top'] + 13)), np.array(on_plate(ul - 2, cv + 4, PI['h_pi_top'] + 13)), np.array(on_plate(ul - 9, cv + 9, PI['h_pi_top'] + 8)),
            np.array(on_plate(ul - 11, cv + 22, 2.5)), np.array(on_plate(ul - 11, 50, 2.0)), np.array(on_plate(-41, 78, 14)), np.array(on_plate(-14, 104, 22)),
            np.array(on_plate(0, 121, 30)), b - cup * 8 - cf * 4, b]
    widths = [(1, 0, 0), (0, 1, 0)]
    ribbon('CSI_white_16mm_ribbon', path, widths, 'Raspberry Pi CSI -> camera module (20-25 cm ribbon, doc)', 'CSI_pi', 'CSI_camera')


# ----------------------------------------------------------------------------- collision compound (closed convex pieces, metres)
COLL_PIECES = []


def cpiece(o, kind, source):
    o.hide_render = True
    o['collision_piece'] = True
    o['convex'] = True
    COLL_PIECES.append({'name': o.name, 'kind': kind, 'built_from': source})
    return o


def obox(name, centre, size, rot=None, kind='box', source=''):
    o = box(name, centre, size, None, COLLISION, 'collision', 0, rot=rot)
    return cpiece(o, kind, source)


def build_collision():
    R = D['wheel_radius']
    Wd = D['wheel_width']
    WB = D['wheelbase']
    for label, x in [('rear', 0), ('front', WB)]:
        for sg in [-1, 1]:
            y = sg * D[label + '_track'] / 2
            cpiece(cyl('COLLISION_tyre_' + label + '_' + str(sg), (x, y - Wd / 2, R), (x, y + Wd / 2, R), R, None, COLLISION, 'collision', 0, n=24), 'cylinder', 'wheel_radius, wheel_width, tracks (solid tyre incl. pins)')
    cpiece(poly_prism('COLLISION_tub_hull', [tubxy(x, y) for x, y in TUB_HULL], D['tub_bottom_z'], D['rail_top_z'], None, COLLISION, 'collision'), 'convex prism', 'tub outline x 22..141 (Astra), tub_bottom_z..rail_top_z')
    obox('COLLISION_central_rail', (WB / 2, 0, D['rail_top_z'] + 1), (WB - 31, 5, 5), source='Chassis_central_upper_rail')
    cpiece(cyl('COLLISION_propeller_shaft', (-10, 0, R - 4), (WB + 10, 0, R - 4), 1.6, None, COLLISION, 'collision', 0, n=12), 'cylinder', 'Propeller_shaft')
    for label, x, sg in [('rear', 0, -1), ('front', WB, 1)]:
        obox('COLLISION_differential_' + label, (x, 0, R + 1), (27, 22, 22), source='Differential_' + label + ' (27 x 22 x 22 box, Astra)')
        cpiece(poly_prism('COLLISION_differential_cap_' + label, [(x - 16, -11), (x + 16, -11), (x + 18, 0), (x + 13, 11), (x - 13, 11), (x - 18, 0)], R + 9, R + 13, None, COLLISION, 'collision'), 'convex prism', 'Differential_' + label + '_cap')
        if label == 'front':
            cpiece(poly_prism('COLLISION_front_gear_cover', [(WB + 5, -10), (WB + 23, -7), (WB + 27, 0), (WB + 23, 7), (WB + 5, 10)], R - 7, R + 5, None, COLLISION, 'collision'), 'convex prism', 'Front_blue_gear_cover')
        tz = D['tower_' + label + '_z']
        tx = x + D['tower_' + label + '_offset']
        span = D['tower_span']
        obox('COLLISION_tower_' + label + '_crossbar', (tx, 0, tz - 4), (7, span + 7, 7), source='Shock_tower_' + label + '_crossbar')
        for sy, side in [(1, 'L'), (-1, 'R')]:
            cpiece(cyl(f'COLLISION_tower_{label}_{side}_post', (tx, sy * span / 2, R + 7), (tx, sy * span / 2, tz - 2), 3.2, None, COLLISION, 'collision', 0, n=12), 'cylinder', 'Tower post')
            lower = (x + sg * D['shock_lower_offset'], sy * D['shock_lower_span'] / 2, D['shock_lower_z'])
            a = np.array([tx, sy * span / 2, tz], float)
            b = np.array(lower, float)
            d = b - a
            obox(f'COLLISION_shock_{label}_{side}', (a + b) / 2, (10.4, 10.4, np.linalg.norm(d) + 6), rot=Vector(d).to_track_quat('Z', 'Y').to_euler(), source='shock envelope (collar radius 5.1)')
            obox(f'COLLISION_arm_{label}_{side}', (x, sy * (11 + D[label + '_track'] / 2 - 8) / 2, R - 10), (26, D[label + '_track'] / 2 - 19, 8), source='A-arm legs and web, inner pivots y 11 to the hub carrier')
        if label == 'rear':
            for sy in [-1, 1]:
                a = np.array([tx, sy * 7, tz - 4], float)
                b = np.array([tx - 9, sy * 7, tz + 23], float)
                d = b - a
                obox('COLLISION_rear_shell_support_' + str(sy), (a + b) / 2, (7.4, 7.4, np.linalg.norm(d) + 4), rot=Vector(d).to_track_quat('Z', 'Y').to_euler(), source='Rear_shell_support + cap')
    for name, x, height in [('rear', D['rear_pin_x'], D['body_pin_rear_height']), ('front', D['rear_pin_x'] + D['body_pin_pitch'], D['body_pin_front_height'])]:
        z = D['pin_rear_top_z'] + (2 if name == 'front' else 0)
        cpiece(cyl('COLLISION_body_pin_' + name + '_base', (x, 0, R + 12), (x, 0, z - height), 7.3, None, COLLISION, 'collision', 0, n=16), 'cylinder', 'Body_pin_' + name + '_base')
        cpiece(cyl('COLLISION_body_pin_' + name + '_shaft', (x, 0, z - height), (x, 0, z), D['body_pin_diameter'] / 2, None, COLLISION, 'collision', 0, n=12), 'cylinder', 'Body_pin_' + name + '_shaft')
    for part in ['adapter', 'plate']:
        if part == 'adapter':
            corners = [(-30, -33.5, 0), (30, -33.5, 0), (30, 163.3, 0), (-30, 163.3, 0)]
            thick = 4
        else:
            corners = [(-53.75, -55, 12), (53.75, -55, 12), (53.75, 55, 12), (-53.75, 55, 12)]
            thick = 4
        vs = [dt((x, y, z + dz), part) for dz in [0, thick] for x, y, z in corners]
        cpiece(mesh('COLLISION_' + part, vs, [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], None, COLLISION, 'collision'), 'hexahedron', 'PiMount ' + part + ' outline, 4 mm')
    for part, path, width in [('front', [(39, 5.5), (48, 5.5), (60, 19.5), (108, 19.5), (142, 42), (153.5, 84)], 54), ('back', [(-39, 5.5), (-49, 5.5), (-62, 19.5), (-69, 22), (-81.5, 22)], 54)]:
        for i, (a, b) in enumerate(zip(path, path[1:])):
            va = np.array(dt((0, a[0], a[1])))
            vb = np.array(dt((0, b[0], b[1])))
            c = (va + vb) / 2
            dv = vb - va
            obox('COLLISION_' + part + '_' + str(i), c, (np.linalg.norm(dv) + 2, width, 3.5), rot=(0, -math.atan2(dv[2], dv[0]), 0), source='PiMount ' + part + ' CAD profile, beam ' + str(i))
    if P['collision']['include_tub_internals']['value']:
        mx, my, mz = (A['motor_' + a] for a in 'xyz')
        L = A['motor_length']
        r = A['motor_diameter'] / 2
        cpiece(cyl('COLLISION_motor_can', (mx - L / 2, my, mz), (mx + L / 2 + 3, my, mz), r, None, COLLISION, 'collision', 0, n=20), 'cylinder', 'Motor_540_size_can')
        cpiece(cyl('COLLISION_motor_heatsink', (mx - 16, my, mz), (mx + 6, my, mz), r + 6, None, COLLISION, 'collision', 0, n=20), 'cylinder', 'heatsink fin envelope (r + 6)')
        bx, by, bz = (A['battery_' + a] for a in 'xyz')
        obox('COLLISION_battery', (bx, by, bz + 1.5), (A['battery_length'], A['battery_width'] + 2, A['battery_height'] + 3), source='LiPo pack + retainer rails')
        ex, ey, ez = (A['esc_' + a] for a in 'xyz')
        obox('COLLISION_esc', (ex, ey, ez), (A['esc_length'], A['esc_width'], A['esc_height']), source='ESC_case')
        sx, sy, sz = (A['servo_' + a] for a in 'xyz')
        obox('COLLISION_servo', (sx, sy, sz), (A['servo_length'], A['servo_width'], A['servo_height']), source='Steering_servo')
    if P['collision']['include_electronics_stack']['value']:
        cu, cv = S['pi_board_centre_plate_xy']
        h0 = 0
        h1 = PI['h_pin_top'] + 4
        o = deck_box('COLLISION_pi_hat_stack', (cu - 5, cv, (h0 + h1) / 2), (85, 56.5, h1 - h0), None, COLLISION, 'collision', 0)
        cpiece(o, 'box', 'Pi + standoffs + HAT + pins + plugs over the Pi footprint, plate top to plug tops')
        C = np.array([D['camera_' + a] for a in 'xyz'])
        a = math.radians(D['camera_pitch_deg'])
        o = box('COLLISION_camera_module', C - PI['cam_fwd'] * 6, (12, 27, 26), None, COLLISION, 'collision', 0, rot=(0, a, 0))
        cpiece(o, 'box', 'camera board + lens barrel envelope')
    for o in COLLISION.objects:
        o.hide_render = True
        if o.type == 'MESH':
            o.data.materials.clear()


# ----------------------------------------------------------------------------- checks (Fable's physical-sense tests, programmatic)
def sample_cable(o, n_per_seg=16):
    """World-space polyline (mm) of a cable: evaluated curve points, or the ribbon's stored samples."""
    if 'samples' in o:
        return np.array(o['samples'], float)
    dg = bpy.context.evaluated_depsgraph_get()
    sp = o.data.splines[0]
    pts = []
    if sp.type == 'BEZIER':
        bp = sp.bezier_points
        for i in range(len(bp) - 1):
            seg = [bp[i].co, bp[i].handle_right, bp[i + 1].handle_left, bp[i + 1].co]
            for t in np.linspace(0, 1, n_per_seg, endpoint=(i == len(bp) - 2)):
                t = float(t)
                q = seg[0] * ((1 - t) ** 3) + seg[1] * (3 * (1 - t) ** 2 * t) + seg[2] * (3 * (1 - t) * t ** 2) + seg[3] * (t ** 3)
                pts.append(o.matrix_world @ q)
    else:
        pts = [o.matrix_world @ Vector(p.co[:3]) for p in sp.points]
    return np.array([[v.x, v.y, v.z] for v in pts]) / M


def min_bend_radius(pts, where=False):
    best = 1e9
    at = None
    for i in range(1, len(pts) - 1):
        a, b, c = pts[i - 1], pts[i], pts[i + 1]
        ab, bc, ca = np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(a - c)
        area2 = np.linalg.norm(np.cross(b - a, c - a))
        if area2 < 1e-9 or min(ab, bc) < 1e-6:
            continue
        r = ab * bc * ca / (2 * area2)
        if r < best:
            best, at = r, b
    return (best, at) if where else best


def check_model(write=True):
    from mathutils.bvhtree import BVHTree
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    solids = [o for o in BASE.children_recursive if o.type == 'MESH' and o not in list(COLLISION.objects) and o not in CABLES
              and not o.name.startswith(('CSI_blue_stiffener', 'Motor_bullet', 'Plug_', 'Jumper_housing', 'Balance_JST', 'Tail_LED_leg', 'Motor_tab', 'HAT_VIN_screw', 'HAT_PWM_', 'GPIO_pin', 'Pi_CSI_connector', 'Camera_FFC'))]
    trees = []
    for o in solids:
        try:
            me = o.evaluated_get(dg).to_mesh()
            verts = [o.matrix_world @ v.co for v in me.vertices]
            polys = [tuple(p.vertices) for p in me.polygons]
            if not polys:
                continue
            tree = BVHTree.FromPolygons(verts, polys)            # world space: object transforms and modifiers applied
            bb = np.array([[v.x, v.y, v.z] for v in verts]) / M
            trees.append((o, tree, bb.min(0) - 3, bb.max(0) + 3))
        except Exception as e:
            print('BVH skip', o.name, e)

    def inside(tree, q):
        """Ray parity along +x: odd number of crossings = inside a closed mesh (winding-independent)."""
        hits = 0
        origin = Vector(q)
        d = Vector((1, 0, 0))
        for _ in range(64):
            loc, nrm, idx, dist = tree.ray_cast(origin, d, 10.0)
            if loc is None:
                break
            hits += 1
            origin = loc + d * 1e-6
        return hits % 2 == 1
    report = {'dispute_set': DISPUTE, 'cables': [], 'summary': {}}
    n_conn = n_clear = 0
    worst_clear = []
    for o in CABLES:
        pts = sample_cable(o)
        ends = np.array(o['ends'], float)
        a = apos(o['anchor_a'])
        b = apos(o['anchor_b'])
        off = np.array(o.get('offset_mm', [0, 0, 0]), float)
        da = min(np.linalg.norm(ends[0] - a - off), np.linalg.norm(ends[0] - a))
        db = min(np.linalg.norm(ends[1] - b - off), np.linalg.norm(ends[1] - b), np.linalg.norm(ends[1] - b + off))
        conn_ok = da <= 1.0 and db <= 1.0
        n_conn += conn_ok
        r = float(o['wire_radius_mm'])
        need = r + W['clearance_mm']['value']
        viol = []
        L = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
        cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        for p, s in zip(pts, cum):
            if s < 6 or L - s < 6:
                continue
            q = Vector(p * M)
            for so, tree, lo_, hi_ in trees:
                if np.any(p < lo_) or np.any(p > hi_):
                    continue
                loc, nrm, idx, dist = tree.find_nearest(q)
                if loc is None:
                    continue
                dmm = dist / M
                ins = inside(tree, q) if dmm > need else False
                if ins or dmm < need:
                    viol.append({'at_mm': [round(float(x), 1) for x in p], 'part': so.name, 'distance_mm': round(dmm, 2), 'inside': bool(ins)})
        mbr, mat_ = min_bend_radius(pts, where=True)
        rec = {'name': o.name, 'net': o['electrical_net'], 'kind': o['kind'], 'length_mm': round(float(L), 1), 'end_a_to_anchor_mm': round(float(da), 2), 'end_b_to_anchor_mm': round(float(db), 2),
               'connected': bool(conn_ok), 'min_bend_radius_mm': round(float(mbr), 1), 'min_bend_at_mm': [round(float(x), 1) for x in mat_] if mat_ is not None else None,
               'bend_radius_ok': bool(mbr >= W['min_bend_radius_factor']['value'] * 2 * r),
               'clearance_violations': viol[:6], 'n_clearance_violations': len(viol)}
        if o['kind'] == 'ribbon':
            lo, hi = W['nets']['CSI']['length_spec_mm']
            rec['length_in_spec'] = bool(lo <= L <= hi)
        n_clear += (len(viol) == 0)
        if viol:
            worst_clear.append((o.name, len(viol), viol[0]['part']))
        report['cables'].append(rec)
    report['summary'] = {'cables': len(CABLES), 'connected': int(n_conn), 'clear_of_parts': int(n_clear), 'cables_with_violations': worst_clear,
                         'bend_radius_fail': [c['name'] for c in report['cables'] if not c['bend_radius_ok']]}
    print('CHECKS', json.dumps(report['summary']), flush=True)
    for c in report['cables']:
        if not c['connected'] or c['n_clearance_violations']:
            print('  ', c['name'], 'conn', c['connected'], c['end_a_to_anchor_mm'], c['end_b_to_anchor_mm'], 'viol', c['n_clearance_violations'], c['clearance_violations'][:2], flush=True)
    if write:
        (OUT / 'analysis' / 'checks.json').write_text(json.dumps(report, indent=1))
    return report


def verify_collision_stl(path):
    """Astra's verify_exports.py STL checks, inline: binary, manifold edges, closed positive-volume shells, metre bounds."""
    import collections
    b = path.read_bytes()
    n = struct.unpack_from('<I', b, 80)[0]
    dt_ = np.dtype([('normal', '<f4', (3,)), ('v', '<f4', (3, 3)), ('attribute', '<u2')])
    tri = np.frombuffer(b, dtype=dt_, count=n, offset=84)['v'].astype(float)
    vertices, inv = np.unique(np.round(tri.reshape(-1, 3), 8), axis=0, return_inverse=True)
    faces = inv.reshape(-1, 3)
    edges = collections.Counter(tuple(sorted((int(f[i]), int(f[(i + 1) % 3])))) for f in faces for i in range(3))
    bad = [e for e, c in edges.items() if c != 2]
    parent = list(range(len(vertices)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, c in edges:
        ra, rc = find(a), find(c)
        if ra != rc:
            parent[ra] = rc
    comps = collections.defaultdict(list)
    for i, f in enumerate(faces):
        comps[find(int(f[0]))].append(i)
    vols = [float(np.sum(np.einsum('ij,ij->i', tri[ix, 0], np.cross(tri[ix, 1], tri[ix, 2]))) / 6) for ix in comps.values()]
    lo, hi = vertices.min(0), vertices.max(0)
    centroid = np.zeros(3)
    vtot = 0
    for ix in comps.values():
        v = float(np.sum(np.einsum('ij,ij->i', tri[ix, 0], np.cross(tri[ix, 1], tri[ix, 2]))) / 6)
        c = tri[ix].reshape(-1, 3).mean(0)
        centroid += c * v
        vtot += v
    rep = {'triangles': int(n), 'bytes': len(b), 'nonmanifold_edges': len(bad), 'shells': len(vols), 'all_volumes_positive': all(v > 0 for v in vols), 'min_volume_m3': min(vols), 'bounds_min_m': lo.tolist(), 'bounds_max_m': hi.tolist(),
           'dimensions_m': (hi - lo).tolist(), 'width_matches_params': abs((hi - lo)[1] - D['overall_width'] / 1000) < 1e-4, 'volume_centroid_m': (centroid / vtot).tolist(), 'compound_volume_m3': vtot}
    rep['pass'] = bool(rep['nonmanifold_edges'] == 0 and rep['all_volumes_positive'] and rep['width_matches_params'] and -1e-4 <= lo[2] <= 1e-4)
    rep['width_matches_params'] = bool(rep['width_matches_params'])
    print('COLLISION', json.dumps({k: rep[k] for k in ('triangles', 'shells', 'nonmanifold_edges', 'all_volumes_positive', 'pass')}), flush=True)
    return rep


# ----------------------------------------------------------------------------- scene, renders, exports (Astra's, GPU optional)
def setup_scene():
    bpy.context.preferences.filepaths.save_version = 0
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.length_unit = 'MILLIMETERS'
    scene.unit_settings.scale_length = 1
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 16 if opts.quick else (opts.samples or P['render']['samples'])
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = 'OPENIMAGEDENOISE'
    scene.cycles.preview_samples = 8
    if hasattr(scene.cycles, 'denoising_use_gpu'):
        scene.cycles.denoising_use_gpu = False
    if opts.device == 'GPU':
        prefs = bpy.context.preferences.addons.get('cycles')
        cp = prefs.preferences
        chosen = None
        for backend in ('OPTIX', 'CUDA'):
            try:
                cp.compute_device_type = backend
                (cp.refresh_devices() if hasattr(cp, 'refresh_devices') else cp.get_devices())
                if [d for d in cp.devices if d.type == backend]:
                    chosen = backend
                    break
            except TypeError:
                continue
        if chosen:
            for d in cp.devices:
                d.use = (d.type == chosen)
            scene.cycles.device = 'GPU'
            print('CYCLES DEVICE', chosen, [d.name for d in cp.devices if d.use], flush=True)
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 8
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transparent_max_bounces = 4
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.film_transparent = False
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'
    scene.render.resolution_percentage = 100
    world = bpy.data.worlds.new('CC0 studio environment')
    scene.world = world
    world.use_nodes = True
    n = world.node_tree.nodes
    l = world.node_tree.links
    bg = n.get('Background')
    bg.inputs['Strength'].default_value = .2
    env = n.new('ShaderNodeTexEnvironment')
    env.image = bpy.data.images.load(str(ROOT / 'inputs/assets_cc0/studio_small_09_2k.hdr'))
    l.new(env.outputs['Color'], bg.inputs['Color'])
    wood = material('CC0 wood tabletop', (.15, .10, .06), 0, .56)
    n = wood.node_tree.nodes
    l = wood.node_tree.links
    tex = n.new('ShaderNodeTexImage')
    tex.image = bpy.data.images.load(str(ROOT / 'inputs/assets_cc0/wood_table_001_diff_2k.jpg'))
    tc = n.new('ShaderNodeTexCoord')
    mapn = n.new('ShaderNodeMapping')
    mapn.inputs['Scale'].default_value = (1.5, 1.5, 1.5)
    l.new(tc.outputs['Object'], mapn.inputs['Vector'])
    l.new(mapn.outputs['Vector'], tex.inputs['Vector'])
    l.new(tex.outputs['Color'], n.get('Principled BSDF').inputs['Base Color'])
    rough = n.new('ShaderNodeTexImage')
    rough.image = bpy.data.images.load(str(ROOT / 'inputs/assets_cc0/wood_table_001_rough_2k.jpg'))
    rough.image.colorspace_settings.name = 'Non-Color'
    l.new(mapn.outputs['Vector'], rough.inputs['Vector'])
    l.new(rough.outputs['Color'], n.get('Principled BSDF').inputs['Roughness'])
    ground = box('Studio_table', (90, 0, -5), (3000, 3000, 10), wood, STUDIO, 'studio')
    ground.parent = None
    for name, loc, power, size, color in [('Key_softbox', (250, 350, 600), 5, .5, (1, .93, .83)), ('Fill_softbox', (-200, -300, 350), 3, .4, (.78, .87, 1)), ('Rim_strip', (350, -120, 450), 5, .25, (1, 1, 1))]:
        ld = bpy.data.lights.new(name, 'AREA')
        ld.energy = power
        ld.shape = 'DISK'
        ld.size = size
        ld.color = color
        o = bpy.data.objects.new(name, ld)
        STUDIO.objects.link(o)
        o.location = Vector(loc) * M
        o.rotation_euler = (Vector((.08, 0, .08)) - o.location).to_track_quat('-Z', 'Y').to_euler()
    camd = bpy.data.cameras.new('Studio_camera_50mm')
    cam = bpy.data.objects.new('Studio_camera_50mm', camd)
    STUDIO.objects.link(cam)
    scene.camera = cam
    camd.lens = 50
    camd.sensor_width = 36
    camd.clip_start = .001
    camd.clip_end = 20
    return cam


def setcam(cam, loc, target, lens=50, ortho=None):
    cam.location = Vector(loc) * M
    cam.rotation_euler = (Vector(target) * M - cam.location).to_track_quat('-Z', 'Y').to_euler()
    cam.data.type = 'ORTHO' if ortho else 'PERSP'
    cam.data.lens = lens
    cam.data.shift_x = cam.data.shift_y = 0
    if ortho:
        cam.data.ortho_scale = ortho * M


def render(name, w=1200, h=1000, samples=None):
    s = bpy.context.scene
    s.render.resolution_x = w
    s.render.resolution_y = h
    s.render.filepath = str(OUT / 'renders' / name)
    if samples:
        s.cycles.samples = samples
    print('RENDER_BEGIN', name, flush=True)
    bpy.ops.render.render(write_still=True)
    print('RENDER_DONE', name, flush=True)


def baseline_visibility(complete=True):
    for o in BASE.children_recursive:
        if o.type not in {'EMPTY'}:
            o.hide_render = o in list(COLLISION.objects)
    for c in [ELECTRONICS, TAIL, WIRING]:
        for o in c.objects:
            o.hide_render = not complete
    for o in GUIDES.objects:
        o.hide_render = True


def export_assets():
    baseline_visibility(True)
    scene = bpy.context.scene
    resolved = json.loads(json.dumps(P))
    resolved['dispute_set_built'] = DISPUTE
    for key in D:
        if key in resolved['dimensions'] and D[key] is not None:
            resolved['dimensions'][key]['value'] = round(D[key], 4)
    sim = resolved['simulator']
    for key in ['wheelbase', 'front_track', 'rear_track', 'wheel_radius', 'wheel_width']:
        sim[key + '_m'] = D[key] / 1000
    sim['camera_position_m'] = [D['camera_' + a] / 1000 for a in 'xyz']
    sim['camera_pitch_deg'] = D['camera_pitch_deg']
    sim['camera_pitch_rad'] = math.radians(D['camera_pitch_deg'])
    sim['dispute_set'] = DISPUTE
    sim['mass_kg'] = None
    sim['mass_placeholder_kg'] = P['placeholders']['mass_kg']['placeholder']
    sim['steering_lock_deg'] = None
    sim['steering_lock_placeholder_deg'] = P['placeholders']['steering_lock_deg']['placeholder']
    sim['placeholder_note'] = 'mass, centre of mass and steering lock are NOT measured; see piracer_params.yaml:placeholders'
    bpy.ops.object.select_all(action='DESELECT')
    for o in [BASE] + list(BASE.children_recursive):
        if o not in list(COLLISION.objects):
            o.select_set(True)
    bpy.context.view_layer.objects.active = BASE
    bpy.ops.export_scene.gltf(filepath=str(OUT / 'piracer_merged.glb'), export_format='GLB', use_selection=True, export_apply=True, export_extras=True, export_cameras=False, export_lights=False, export_animations=False)
    bpy.ops.object.select_all(action='DESELECT')
    for o in COLLISION.objects:
        o.hide_set(False)
        o.hide_render = False
        o.select_set(True)
    bpy.context.view_layer.objects.active = list(COLLISION.objects)[0]
    bpy.ops.wm.stl_export(filepath=str(OUT / 'piracer_collision.stl'), export_selected_objects=True, apply_modifiers=True, global_scale=1.0, ascii_format=False)
    bpy.ops.object.select_all(action='DESELECT')
    for o in COLLISION.objects:
        o.hide_set(True)
        o.hide_render = True
    stl_rep = verify_collision_stl(OUT / 'piracer_collision.stl')
    sim['com_placeholder_m'] = [round(x, 4) for x in stl_rep['volume_centroid_m']]
    sim['com_placeholder_note'] = P['placeholders']['centre_of_mass_m']['source']
    (OUT / 'piracer_params.yaml').write_text(json.dumps(resolved, indent=1) + '\n')
    (OUT / 'simulator_params.yaml').write_text(json.dumps(sim, indent=1) + '\n')
    (OUT / 'analysis' / 'collision_pieces.json').write_text(json.dumps({'units': 'metres in the STL; pieces built in mm', 'dispute_set': DISPUTE, 'stl_check': stl_rep, 'pieces': COLL_PIECES}, indent=1))
    BASE.select_set(True)
    bpy.context.view_layer.objects.active = BASE
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == 'VIEW_3D':
                sp = area.spaces.active
                sp.clip_start = .001
                sp.region_3d.view_location = (.09, 0, .075)
                sp.region_3d.view_distance = .5
                sp.region_3d.view_rotation = scene.camera.rotation_euler.to_quaternion()
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / 'piracer_merged.blend'), compress=True)
    manifest = {'objects': len([BASE] + list(BASE.children_recursive)), 'mesh_objects': len([o for o in BASE.children_recursive if o.type == 'MESH']), 'cables': len(CABLES), 'collision_objects': len(COLLISION.objects),
                'scene_units': 'm', 'base_link': [0, 0, 0], 'camera_link_m': list(bpy.data.objects['camera_link'].location), 'dispute_set': DISPUTE, 'collections': [c.name for c in bpy.data.collections]}
    (OUT / 'analysis' / 'model_manifest.json').write_text(json.dumps(manifest, indent=2))


def labels_2d(cam, res, names):
    """2D anchor (px) of each named object's cable midpoint and ends, for the labelled exploded composite."""
    from bpy_extras.object_utils import world_to_camera_view
    s = bpy.context.scene
    out = []
    for nm, text in names.items():
        o = bpy.data.objects.get(nm)
        if o is None:
            continue
        pts = sample_cable(o)
        mid = Vector(pts[len(pts) // 2] * M)
        v = world_to_camera_view(s, cam, mid)
        rec = {'object': nm, 'text': text, 'x': v.x * res[0], 'y': (1 - v.y) * res[1]}
        for k, e in enumerate(o['ends']):
            ve = world_to_camera_view(s, cam, Vector(np.array(e) * M))
            rec[f'end{k}'] = [ve.x * res[0], (1 - ve.y) * res[1]]
        out.append(rec)
    return out


EXPLODED_LABELS = {'PWM0_ESC_lead_1': 'ESC signal -> HAT ch0 (brown GND + orange; red removed, doc)', 'PWM1_steering_lead_1': 'steering servo -> HAT ch1 (brown/red/orange, doc)',
                   'Tail_LED_jumper_G': 'tail LED R/G/B/GND -> HAT ch2/3/4 + GND (doc; LED position estimated)', 'Balance_red': 'battery balance lead (JST-XH) -> VIN pigtail (doc; exit per photo)',
                   'VIN_pigtail_red': 'JST pigtail -> HAT VIN screws (doc)', 'Battery_main_pos': 'battery 2-pin -> connector on the pack (photo)', 'ESC_power_lead_pos': 'connector -> ESC power (photo)',
                   'Motor_lead_pos': 'motor tabs -> heat-shrunk bullets (photo)', 'ESC_motor_lead_neg': 'bullets -> ESC (photo)', 'CSI_white_16mm_ribbon': 'CSI ribbon: Pi -> camera (doc, 20-25 cm)'}


def stage_renders(cam):
    """Normal / exploded (cables rebuilt between the lifted parts, labelled) / complete from one camera; hero."""
    baseline_visibility(True)
    setcam(cam, (760, 650, 520), (90, 0, 190), lens=50)
    s = bpy.context.scene
    s.cycles.samples = 16 if opts.quick else (opts.samples or 40)
    res = (1440, 1200)
    baseline_visibility(False)
    render('stage_1_normal.png', *res)
    baseline_visibility(True)
    originals = {o.name: o.location.copy() for o in BASE.children_recursive if o.type != 'EMPTY' and o not in list(COLLISION.objects) and o not in CABLES}
    for name in originals:
        o = bpy.data.objects[name]
        o.location.z += o.get('assembly_lift_mm', 10) * M
    guide_mat = material('Assembly guide graphite', (.12, .19, .24), 0, .7)
    # One mesh of dashed drop-lines (6-sided prisms), built from arrays: thousands of bpy.ops cylinders were far too slow.
    gv = []
    gf = []
    ring = [(math.cos(2 * math.pi * k / 6) * .16, math.sin(2 * math.pi * k / 6) * .16) for k in range(6)]
    for name in originals:
        o = bpy.data.objects[name]
        lift = o.get('assembly_lift_mm', 10)
        if lift <= 0 or o.type != 'MESH' or o.name.startswith(('CSI_blue', 'Plug_', 'Jumper_housing', 'Guide_')):
            continue
        local = sum((Vector(x) for x in o.bound_box), Vector()) / 8
        anchor_ = np.array(o.matrix_world @ local) * 1000
        anchor_[2] -= lift
        for z in np.arange(0, lift, 8):
            z1 = min(z + 3, lift)
            k = len(gv)
            for zz in (z, z1):
                for dx, dy in ring:
                    gv.append((anchor_[0] + dx, anchor_[1] + dy, anchor_[2] + zz))
            gf.append(tuple(k + i for i in range(5, -1, -1)))
            gf.append(tuple(k + 6 + i for i in range(6)))
            for i in range(6):
                gf.append((k + i, k + (i + 1) % 6, k + 6 + (i + 1) % 6, k + 6 + i))
    if gv:
        g = mesh('Dashed_assembly_guides_all_parts', gv, gf, guide_mat, GUIDES, 'guides', 0)
        g.parent = None
    build_wiring('exploded')
    for o in CABLES:
        o.hide_render = False
    render('stage_2_exploded_cabled.png', *res)
    (OUT / 'renders' / 'stage_2_exploded_cabled.labels.json').write_text(json.dumps(labels_2d(cam, res, EXPLODED_LABELS), indent=1))
    for name, pos in originals.items():
        bpy.data.objects[name].location = pos
    for o in GUIDES.objects:
        o.hide_render = True
    build_wiring('assembled')
    baseline_visibility(True)
    render('stage_3_complete.png', *res)
    setcam(cam, (430, 370, 330), (95, 0, 74), lens=50)
    render('hero_complete.png', 1800, 1350, 48 if not opts.quick else 16)


# ----------------------------------------------------------------------------- build
reset()
DIM = coll('01_DIMENSIONAL')
CHASSIS = coll('Chassis_and_tub', DIM)
WHEELS = coll('Wheels_metric', DIM)
SUSP = coll('Suspension', DIM)
DECK = coll('PiMount_exact_CAD', DIM)
ELECTRONICS = coll('Boards_nominal', DIM)
ASSEMBLY = coll('02_COMPLETED_ASSEMBLY_ILLUSTRATIVE')
INTERNAL = coll('Motor_battery_ESC_servo', ASSEMBLY)
FASTENERS = coll('Fasteners', ASSEMBLY)
WIRING = coll('Wiring_documented_nets', ASSEMBLY)
TAIL = coll('Tail_LED_estimated', ASSEMBLY)
MARKERS = coll('03_LINKS_ANCHORS_AND_ESTIMATES')
COLLISION = coll('90_COLLISION')
STUDIO = coll('99_STUDIO')
GUIDES = coll('Exploded_guides', STUDIO)
ANCHORS = {}
BASE = bpy.data.objects.new('base_link', None)
MARKERS.objects.link(BASE)
BASE.empty_display_type = 'ARROWS'
BASE.empty_display_size = .05
BASE['origin'] = 'rear axle centre on ground'
BASE['axes'] = 'x forward, y left, z up'
BASE['parameter_file'] = 'piracer_params.yaml'
BASE['dispute_set'] = DISPUTE
matsetup()
build_dimensional()
build_electronics()
build_internal()
build_fasteners()
build_wiring('assembled')
build_collision()
cam = setup_scene()
baseline_visibility(True)
setcam(cam, (430, 370, 330), (95, 0, 74), lens=50)
checks = check_model(write=True)
if opts.mode in ('build', 'all'):
    export_assets()
if opts.mode in ('finish', 'all'):
    stage_renders(cam)
    if opts.mode == 'finish':
        export_assets()
print('BUILD_COMPLETE', opts.mode, DISPUTE, flush=True)
