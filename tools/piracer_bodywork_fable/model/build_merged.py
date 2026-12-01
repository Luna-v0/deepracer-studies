"""Merged parametric PiRacer, Blender 5.2 (modelling in mm, scene in metres).

Geometry, materials, lighting and the fitted dimensions come from GPT-6-Astra's model (tools/piracer_model_astra/build_model.py,
copied helpers and part builders). The Pi stack placement, the cabling and the physical-sense layer follow Fable's model
(tools/piracer_model/build_piracer.py): every cable is routed from named anchors that sit on the parts they connect, through the
plate's real openings (user's PiMount CAD), with connector housings, the photographed tub wiring, and programmatic checks
(connectivity, clearance, bend radius, ribbon length). The collision compound is a set of closed convex pieces in metres.

    ./run_blender.sh build_merged.py -- [--mode build|finish|all|checks] [--dispute astra|fable] [--device CPU|GPU] [--quick] [--samples N]
                                        [--roll DEG] [--lift-scale F] [--no-exploded-cables] [--out DIR]

--mode build   : model + exports (.blend, .glb, collision .stl, resolved params) + checks (default)
--mode finish  : build + the stage renders (normal / exploded / complete, one matched camera) + hero close-up
--mode all     : both
--mode checks  : model + checks only, no exports
--dispute      : overrides piracer_params.yaml:dispute_set for this run (the file is the default)
--roll         : overrides dimensions.deck_roll_deg (deg, positive raises the deck's left edge) for this run
Inputs are read-only; every output goes to out/.

v2 (2026-10-23, after GPT-6-Astra's review of the 10-22 merge): deck roll as a real parameter of the deck transform (plate, upright,
brackets, stack, camera and every deck-mounted anchor follow it); per-conductor contacts on the HAT/JST/VIN/LED pins (each conductor
ends on its own contact axis, checked as such); the CSI ribbon rebuilt as a creased FFC (folds, rotation-minimising width frame)
and checked face-wide; cable-versus-cable clearance; Pi 4B end-port order per the Raspberry Pi whitepaper drawing; stage renders
with an auto-framed matched camera on a seamless cyclorama.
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
ap.add_argument('--roll', type=float, default=None, help='override dimensions.deck_roll_deg (deg; + raises the left edge)')
ap.add_argument('--lift-scale', type=float, default=0.42, help='scale applied to assembly_lift_mm in the exploded stage render')
ap.add_argument('--no-exploded-cables', action='store_true', help='hide the cables in the exploded stage render')
ap.add_argument('--stages', default='1,2,3,h', help='which stage renders to produce in finish mode (subset of 1,2,3,h)')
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
D.setdefault('deck_roll_deg', 0.0)                       # v2: real parameter (review item 5); 0.0 = the fitted pose, sd 4 deg allowance
if opts.roll is not None:
    D['deck_roll_deg'] = float(opts.roll)
# Derived stack heights follow the primary editable dimensions (Astra's formulas, now with the roll).
D['plate_top_z'] = D['deck_bottom_z'] + 8 * math.cos(math.radians(D['deck_pitch_deg'])) * math.cos(math.radians(D['deck_roll_deg']))
D['ground_clearance'] = D['tub_bottom_z']
D['wheel_diameter'] = 2 * D['wheel_radius']
D['overall_width'] = max(D['front_track'], D['rear_track']) + D['wheel_width']
print('DISPUTE_SET', DISPUTE, {k: round(D[k], 2) for k in ('wheel_width', 'deck_bottom_z', 'rail_top_z', 'camera_z', 'deck_roll_deg')}, flush=True)


# ----------------------------------------------------------------------------- deck transform (v2: Astra's dt + roll)
def deck_matrix(roll_deg=None):
    """CAD-datum frame (mm) -> vehicle frame (mm): p_vehicle = R p + t with R = Ry(-pitch) . Rx(roll), t = (rear_pin_x + 62.9 +
    deck_offset_x, 0, deck_bottom_z). Positive roll is right-handed about vehicle +x: the deck's left edge (+y) rises. The pitch
    convention is Astra's (dt): x' = x cos a - z sin a, z' = x sin a + z cos a."""
    a = math.radians(D['deck_pitch_deg'])
    r = math.radians(D['deck_roll_deg'] if roll_deg is None else roll_deg)
    Ry = np.array([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    return Ry @ Rx, np.array([D['rear_pin_x'] + 62.9 + D['deck_offset_x'], 0.0, D['deck_bottom_z']])


DECK_R, DECK_T = deck_matrix()


def camera_pose():
    """The fitted lens pose (YAML: position + pitch, fitted with roll 0) carried through the deck roll as a rigid motion about
    the deck datum: C = M_roll . M_0^-1 . C_yaml. With roll 0 this is exactly the YAML pose. Returns (C mm, R 3x3) where R's
    columns are the camera_link axes (x optical, pitch down positive, as Astra's camera_link)."""
    R0, t0 = deck_matrix(0.0)
    rel = DECK_R @ R0.T
    C0 = np.array([D['camera_' + a] for a in 'xyz'], float)
    C = rel @ (C0 - t0) + DECK_T
    p = math.radians(D['camera_pitch_deg'])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    return C, rel @ Ry


def euler_of(R):
    return Matrix(np.array(R).tolist()).to_euler('XYZ')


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


def anchor(name, loc, parent, axis=None, pin=None, housing_mm=10.0):
    """Cable-end anchor that follows its part when the part is lifted for the exploded view. With `axis` it is a *contact*: the
    conductor's end must lie on the line through `loc` along `axis` (lateral error <= 0.3 mm) within `housing_mm` of it (v2)."""
    if name in ANCHORS:
        bpy.data.objects.remove(ANCHORS[name], do_unlink=True)
    e = bpy.data.objects.new('anchor_' + name, None)
    MARKERS.objects.link(e)
    e.empty_display_type = 'SPHERE'
    e.empty_display_size = .0025
    e['anchor'] = True
    if axis is not None:
        ax = np.array(axis, float)
        e['contact_axis'] = [float(x) for x in ax / np.linalg.norm(ax)]
        e['contact_housing_mm'] = float(housing_mm)
        e['pin'] = pin or ''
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
    """CAD part frame (mm) -> vehicle frame (mm) through the fitted deck pose (pitch + roll). part in adapter|plate|front|back."""
    x, y, z = v
    if part == 'adapter':
        y -= 62.9
        z -= 4
    elif part == 'plate':
        z -= 12
    p = DECK_R @ np.array([y, -x, z + 4.0]) + DECK_T
    return (float(p[0]), float(p[1]), float(p[2]))


def on_plate(xp, yp, h):
    """Point xp (across, +right), yp (along, +front) in the plate CAD frame, h mm above the plate's top face."""
    return dt((xp, yp, 16 + h), 'plate')


def deck_rot(extra_z_deg=0.0):
    """Euler for a box that lies flat on the deck (follows the deck pitch and roll); extra_z_deg spins it about the deck normal."""
    e = math.radians(extra_z_deg)
    Rz = np.array([[math.cos(e), -math.sin(e), 0], [math.sin(e), math.cos(e), 0], [0, 0, 1]])
    return euler_of(DECK_R @ Rz)


def deck_axes():
    return DECK_R[:, 0].copy(), DECK_R[:, 1].copy(), DECK_R[:, 2].copy()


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
    C, Rc = camera_pose()
    mark.location = Vector(C) * M
    mark.rotation_euler = euler_of(Rc)
    mark.empty_display_type = 'ARROWS'
    mark.empty_display_size = .02
    mark['pose_status'] = 'CAD aperture plus unobserved module offset; carried through the deck roll'
    mark['sd_position_mm'] = [8, 6, 15]
    mark['sd_pitch_deg'] = 8
    mark['sd_roll_deg'] = 5
    mark['deck_roll_deg'] = D['deck_roll_deg']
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
    o['source'] = 'Pi 4 layout: between micro-HDMI1 and the audio jack; ribbon width along the short axis (nominal, sd 3 mm)'
    PI['csi_u'], PI['csi_v'] = csi_u, csi_v
    fwd_, left_, up_ = deck_axes()
    # the 16 mm ribbon leaves the 21.5 mm connector 2.5 mm toward its front end (still inside the connector): that keeps its rear
    # edge 0.85 mm clear of the HAT standoff at the Pi's left end on its way out (v2 route)
    PI['csi_exit_dv'] = 2.5
    anchor('CSI_pi', on_plate(csi_u, csi_v + PI['csi_exit_dv'], h_pi_top + 2.5), o, axis=up_, pin='Pi_CSI_connector', housing_mm=2.5)
    # Pi 4B end ports, centres from the USB-C/HDMI edge per the Raspberry Pi whitepaper drawing (inputs/docs/RP-003475-WP-1, p.5):
    # RJ45 45.75 (the corner next to the 40-pin header), USB 3.0 at 27, USB 2.0 at 9 (next to the audio jack). The 3B had the
    # RJ45 at 10.25: that is the swap the whitepaper describes. (The 10-23 review proposed the opposite order; the drawing says no.)
    for j, (dv_edge, name, size) in enumerate([(45.75, 'Pi_Ethernet_RJ45', (21, 16, 13.5)), (27.0, 'Pi_USB3_stack', (17, 15, 15.5)), (9.0, 'Pi_USB2_stack', (17, 15, 15.5))]):
        v = v_min + dv_edge
        o = deck_box(name, (u_min + 85 - size[0] / 2 + 1.5, v, h_pi_top + size[2] / 2), size, silver, ELECTRONICS, 'pi', 280, .5)
        o['source'] = 'Raspberry Pi Ltd whitepaper RP-003475-WP-1 p.5, Pi 4B drawing: centre %.2f mm from the USB-C/HDMI edge' % dv_edge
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
    text3d('Pi_silkscreen', 'Raspberry Pi 4', on_plate(u_min + 20, v_min + 48, h_pi_top + .05), 2.0, white, ELECTRONICS, 'pi', 280, rot=deck_rot(90))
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
    vin['note'] = 'position and +/- order assumed (no HAT silkscreen seen); wire entries on its outboard (car-left) face'
    for j, dv in enumerate([-2.54, 2.54]):
        cyl('HAT_VIN_screw_' + ['minus', 'plus'][j], on_plate(vx, vy + dv, h_hat_top + 8), on_plate(vx, vy + dv, h_hat_top + 9), 1.5, silver, ELECTRONICS, 'hat', 325, n=16)
        cyl('HAT_VIN_wire_entry_' + ['minus', 'plus'][j], on_plate(vx - 4.5, vy + dv, h_hat_top + 3), on_plate(vx - 3.5, vy + dv, h_hat_top + 3), 1.1, black, ELECTRONICS, 'hat', 325, n=12)
        # contact: the conductor enters the terminal's outboard face horizontally (axis = +x_plate = car right)
        anchor('VIN_' + ['minus', 'plus'][j], on_plate(vx - 4.5, vy + dv, h_hat_top + 3), vin, axis=-left_, pin='HAT_VIN_screw_' + ['minus', 'plus'][j], housing_mm=7)
    text3d('HAT_silkscreen', 'SERVO DRIVER HAT', on_plate(cu - 10, cv + 20, h_hat_top + .05), 2.2, white, ELECTRONICS, 'hat', 325, rot=deck_rot(90))
    # Camera board perpendicular to the optical axis (Astra); FFC connector on its back at the bottom edge. Pose = fitted lens
    # pose carried through the deck roll (camera_pose).
    C, Rc = camera_pose()
    forward, left, up = Rc[:, 0].copy(), Rc[:, 1].copy(), Rc[:, 2].copy()
    cam_rot = euler_of(Rc)
    pc = C - forward * 9
    o = box('Camera_Module_2_nominal_PCB', pc, (D['camera_board_thickness'], D['camera_board_width'], D['camera_board_height']), green, ELECTRONICS, 'camera', 300, .4, rot=cam_rot)
    o['estimated_variant'] = True
    PI['camera_board'] = o
    cyl('Camera_lens_barrel', C - forward * 5, C + forward * 1, 4.2, plastic, ELECTRONICS, 'camera', 300)
    cyl('Camera_lens_glass', C + forward * .9, C + forward * 1.2, 3.3, glass, ELECTRONICS, 'camera', 300)
    for y in [-10.5, 10.5]:
        for z in [-8.5, 4.5]:
            q = pc + left * y + up * z
            cyl('Camera_mount_M2_' + str(y) + '_' + str(z), q - forward * 2, q + forward * 2, 1.5, silver, ELECTRONICS, 'camera', 300, n=16)
    cc = pc - forward * 2.3 - up * 9.5
    o = box('Camera_FFC_connector', cc, (3, 18, 3.5), plastic, ELECTRONICS, 'camera', 300, .2, rot=cam_rot)
    anchor('CSI_camera', cc - up * 1.75, o, axis=up, pin='Camera_FFC_connector', housing_mm=3.5)
    PI['cam_fwd'], PI['cam_up'], PI['cam_left'] = forward, up, left
    # Tail LED: KY-016 module (5 mm RGB LED on a 19 x 15 PCB) lying on the Back bracket's raised rear pad, LED bent to point
    # rearward, 4 header pins up at its front end. ESTIMATE: never photographed; the bracket has no vertical face for a holder.
    ledmat = material('Estimated blue tail LED', (.005, .06, .8), .1, .18)
    ps = ledmat.node_tree.nodes.get('Principled BSDF')
    ps.inputs['Emission Color'].default_value = (.005, .04, 1, 1)
    ps.inputs['Emission Strength'].default_value = 1.5
    pad_h = 22.0                      # Back STL: raised pad top at z 26 = 22 above the plate top (occupancy map)
    tail_sd = [float(P['dimensions']['tail_led_' + a]['sd']) for a in 'xyz']     # v3: the YAML's sds are the marker's sds
    mod = box('Tail_LED_KY016_module_ESTIMATE', dt((0, -70, 4 + pad_h + .8), 'back'), (19, 15, 1.6), green, TAIL, 'tail', 300, .3, rot=deck_rot())
    mod['estimated'] = True
    mod['sd_mm'] = tail_sd
    cyl('Tail_LED_body_ESTIMATE', dt((0, -76, 4 + pad_h + 4.5), 'back'), dt((0, -84, 4 + pad_h + 4.5), 'back'), 2.5, ledmat, TAIL, 'tail', 300, n=32)
    cyl('Tail_LED_flange_ESTIMATE', dt((0, -76, 4 + pad_h + 4.5), 'back'), dt((0, -77, 4 + pad_h + 4.5), 'back'), 3.0, ledmat, TAIL, 'tail', 300, n=32)
    tail = bpy.data.objects.new('tail_LED_ESTIMATE', None)
    MARKERS.objects.link(tail)
    tail.parent = BASE
    TAIL_LED_BACK_CAD = (0, -84, 4 + pad_h + 4.5)     # the LED's tip in the Back bracket's CAD frame: the one source of tail_led_x/y/z
    tail.location = Vector(dt(TAIL_LED_BACK_CAD, 'back')) * M
    tail.empty_display_type = 'SPHERE'
    tail.empty_display_size = .005
    tail['estimated'] = True
    tail['sd_mm'] = tail_sd
    tail['back_cad_mm'] = list(TAIL_LED_BACK_CAD)
    # v3: dimensions.tail_led_x/y/z are derived from this placement (the YAML holds null + derived_from; the resolved YAML,
    # simulator_params and checks.json are written from D). v2 carried a stale (-13, 0, 101.78) next to a marker at (-9.02, 0, 105.70).
    for a_, val in zip('xyz', dt(TAIL_LED_BACK_CAD, 'back')):
        D['tail_led_' + a_] = float(val)
    print('TAIL_LED_MARKER_MM', [round(D['tail_led_' + a_], 4) for a_ in 'xyz'], 'sd', tail_sd, flush=True)
    for j, (name, dx) in enumerate([('R', -3.81), ('G', -1.27), ('B', 1.27), ('GND', 3.81)]):
        cyl('Tail_LED_pin_' + name, dt((dx, -62.5, 4 + pad_h + 1.6), 'back'), dt((dx, -62.5, 4 + pad_h + 9), 'back'), .3, gold, TAIL, 'tail', 300, n=6)
        # F-F jumper housing pushed onto the module pin (2.54 x 2.54 x 14); its conductor ends at the housing top on the pin axis
        box('Tail_LED_jumper_housing_' + name, dt((dx, -62.5, 4 + pad_h + 1.6 + 7), 'back'), (2.54, 2.54, 14), black, TAIL, 'tail', 300, .15, rot=deck_rot())
        anchor('LED_' + name, dt((dx, -62.5, 4 + pad_h + 1.6 + 14), 'back'), mod, axis=deck_axes()[2], pin='Tail_LED_pin_' + name, housing_mm=14)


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
    # motor leads enter the ESC's right face (1 mm inside it), the inner (neg) one first; photo #14's loop into the case is not
    # resolvable from the photos, the entry face is an assumption
    for name, q in [('motor_pos', (ex + 1, eright - 1, ez + 3)), ('motor_neg', (ex + 8, eright - 1, ez + 3)), ('power_pos', (erear + 3, ey - 2, etop + 1)), ('power_neg', (erear + 3, ey + 2, etop + 1)), ('signal', (ex - 8, eleft + 1, ez + 4))]:
        anchor('esc_' + name, q, esc)
    # two 3.5 mm bullets in clear heat-shrink, cable-tied together over the tub spine ahead of the motor's end-bell (photos #14 #15),
    # lying along the car between the motor (right) and the pack (left); both ends are contacts on the bullet axis (v2).
    bxc = mx + L / 2 + 20
    bz0 = D['rail_top_z'] + 7.5                 # heat-shrink underside 1.4 mm above the central rail (rail top = rail_top_z + 3.5)
    for j, (yy, name) in enumerate([(-1.0, 'pos'), (-7.0, 'neg')]):
        cyl('Motor_bullet_' + name, (bxc - 4, yy, bz0), (bxc + 4, yy, bz0), 1.8, gold, WIRING, 'esc', 125)
        hs_ = cyl('Motor_bullet_heatshrink_' + name, (bxc - 8, yy, bz0), (bxc + 8, yy, bz0), 2.6, heatshrink, WIRING, 'esc', 125)
        anchor('bullet_' + name + '_motor_side', (bxc - 8, yy, bz0), hs_, axis=(1, 0, 0), pin='Motor_bullet_' + name, housing_mm=8)
        anchor('bullet_' + name + '_esc_side', (bxc + 8, yy, bz0), hs_, axis=(1, 0, 0), pin='Motor_bullet_' + name, housing_mm=8)
    box('Motor_bullet_cable_tie', (bxc, -4, bz0), (2.2, 11.2, 6.6), black, WIRING, 'esc', 125, .3)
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
    fwd, left, up = deck_axes()
    for i, (x, y) in enumerate([(20.25, 44.33), (0, 49.67), (-20.25, 44.33), (20.25, -44.33), (0, -49.67), (-20.25, -44.33)]):
        q = np.array(dt((x, y, 7)))
        cyl('Deck_M2p5_screw_' + str(i), q - up * 11, q + up * 1, 1.25, silver, FASTENERS, 'fasteners', 245, n=16)
        cyl('Deck_screw_head_' + str(i), q, q + up * 1.3, 2.4, silver, FASTENERS, 'fasteners', 245, n=24)
        for sg in [-1, 1]:
            tube('Deck_screw_cross_' + str(i) + '_' + str(sg), [q - fwd * 1.2 + left * (sg * 1.2) + up * 1.4, q + fwd * 1.2 - left * (sg * 1.2) + up * 1.4], .16, darkmetal, FASTENERS, 'fasteners', 245)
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


def cable(name, pts, r, mat, net, a_name, b_name, kind, lift=350, offset=(0, 0, 0), contact_a=None, contact_b=None, run_offset=None, lead=None, presampled=False):
    """Smooth 3D wire through pts (mm); its ends are the anchors a/b (checked later). Stores Fable's `ends` and Astra's net.
    `offset` shifts the whole conductor sideways (flat multi-conductor leads at a part end; the connectivity check allows it there).
    `contact_a/b` (v2) name contact anchors: that end must lie on the contact's axis, no offset allowed. `lead` groups the
    conductors of one flat lead (they may touch, but not penetrate each other: v3 tests every same-lead pair for penetration;
    the 0.5 mm margin applies between different leads only). `presampled` (v3): pts are already the dense samples (bundle())."""
    off = np.array(offset, float)
    pts = [np.array(p, float) + off for p in pts]
    samples = pts if presampled else cr_samples(pts)
    o = tube(name, samples, r, mat, WIRING, 'wiring', lift, bezier=False)
    o.data.splines[0].use_smooth = True
    o['samples'] = [list(map(float, q)) for q in samples]
    o['offset_mm'] = (off if run_offset is None else np.array(run_offset, float)).tolist()
    o['electrical_net'] = net
    o['anchor_a'] = a_name
    o['anchor_b'] = b_name
    o['contact_a'] = contact_a or ''
    o['contact_b'] = contact_b or ''
    o['lead'] = lead or name
    o['ends'] = [list(map(float, pts[0])), list(map(float, pts[-1]))]
    o['wire_radius_mm'] = r
    o['kind'] = kind
    o['illustrative_routing_accuracy_mm'] = 10
    CABLES.append(o)
    return o


ROW_DV = {'PWM': -2.54, 'V+': 0.0, 'GND': 2.54}          # HAT PWM header rows, along the plate's +y (car front), per channel


def bundle(name, pts, r, conductors, net, a_name, plug, kind, wkeys=None):
    """Flat multi-conductor lead into a JR plug (v3: transported cross-section). `conductors` = [(material, row)]. The lead's
    centreline is sampled through `pts`; each conductor sits at ROW_DV[row] (the plug's 2.54 mm row pitch) along a width
    direction w(s). w is parallel-transported along the centreline (rotation-minimising frame, as a flat lead bends) from the
    plug end, where w = the deck's fwd axis exactly, so every conductor ends on its own contact axis. `wkeys` =
    [(waypoint index, direction), ...] pins the width direction at those waypoints (projected across the tangent); between keys
    the lead twists (smoothstep in arc length) relative to the transported frame, before the first key the twist is held, and
    the plug end is always fwd. The width direction and the twist rate are written to the object (`width_keys`, `max_twist_deg_per_10mm`).
    v2 kept the conductor offsets fixed in the vehicle frame, so wherever the lead ran parallel to fwd the conductors became
    collinear and penetrated each other (GPT-6-Astra's 10-27 audit, five pairs); the checks now test every same-lead pair."""
    fwd, left, up = deck_axes()
    C = np.array(cr_samples([np.array(p, float) for p in pts]))
    n_per = 12                                       # cr_samples: 12 samples per waypoint segment, then the last waypoint
    T_rev, w_rev = rmf_widths(C[::-1], fwd)          # transported from the plug end (w = fwd there) back to the part
    T = [-t for t in T_rev[::-1]]
    Wd = [np.array(w) for w in w_rev[::-1]]
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
    twist_rate = 0.0
    if wkeys:
        keys = {}
        for i, d in wkeys:
            k = min(i * n_per, len(C) - 1)
            d = np.array(d, float)
            d -= T[k] * np.dot(d, T[k])
            d /= np.linalg.norm(d)
            keys[k] = math.atan2(np.dot(np.cross(Wd[k], d), T[k]), np.dot(Wd[k], d))
        keys[len(C) - 1] = 0.0
        ks = sorted(keys)
        kd = [keys[ks[0]]]
        for k in ks[1:]:                             # unwrap: the shorter twist between consecutive keys
            a = keys[k]
            while a - kd[-1] > math.pi:
                a -= 2 * math.pi
            while a - kd[-1] < -math.pi:
                a += 2 * math.pi
            kd.append(a)
        ang = np.array(kd[0], float) * np.ones(len(cum))        # smoothstep between keys (a linear twist kinks the conductors at every key)
        for i in range(len(ks) - 1):
            s0, s1 = cum[ks[i]], cum[ks[i + 1]]
            sel = (cum >= s0) & (cum <= s1)
            u = np.clip((cum[sel] - s0) / max(s1 - s0, 1e-9), 0, 1)
            ang[sel] = kd[i] + (kd[i + 1] - kd[i]) * u * u * (3 - 2 * u)
        ang[cum > cum[ks[-1]]] = kd[-1]
        Wd = [rotate_about(w, t, a) for w, t, a in zip(Wd, T, ang)]
        twist_rate = max(abs(math.degrees(kd[i + 1] - kd[i])) / max(cum[ks[i + 1]] - cum[ks[i]], 1e-6) * 10 for i in range(len(ks) - 1))
    for j, (mat, row) in enumerate(conductors):
        q = [c + w * ROW_DV[row] for c, w in zip(C, Wd)]
        q[-1] = C[-1] + fwd * ROW_DV[row]            # the contact itself (exact, whatever the last tangent)
        o = cable(f'{name}_{j}', q, r, mat, net, a_name, plug, kind, contact_b=f'{plug}_{row}', run_offset=Wd[0] * ROW_DV[row], lead=name, presampled=True)
        o['conductor'] = j
        o['row'] = row
        o['cross_section'] = 'transported (rotation-minimising frame from the plug' + (', width keyed at %d waypoints' % len(wkeys) if wkeys else '') + '), v3'
        o['max_twist_deg_per_10mm'] = round(twist_rate, 1)


def plug_jr(name, ch, h_top, rows=('GND', 'V+', 'PWM')):
    """3-pin JR plug on PWM channel `ch` (housing on the pins). One contact anchor per row on the pin's axis at the housing top
    (v2); returns the plug-centre entry point."""
    u, v = PI['pwm'][ch]
    fwd, left, up = deck_axes()
    deck_box(name, (u, v, h_top - 4.5), (2.5, 7.6, 9), black, WIRING, 'hat', 325, .2)
    anchor(name, on_plate(u, v, h_top), PI['hat'])
    for row in rows:
        anchor(f'{name}_{row}', on_plate(u, v + ROW_DV[row], h_top), PI['hat'], axis=up, pin=f'HAT_PWM_{ch}_pin_{row}', housing_mm=9)
    return np.array(on_plate(u, v, h_top))


def plug_dupont(name, ch, row, h_top):
    u, v = PI['pwm'][ch]
    fwd, left, up = deck_axes()
    dv = ROW_DV[row]
    deck_box(name, (u, v + dv, h_top - 7), (2.54, 2.54, 14), black, WIRING, 'hat', 325, .15)
    anchor(name, on_plate(u, v + dv, h_top), PI['hat'], axis=up, pin=f'HAT_PWM_{ch}_pin_{row}', housing_mm=14)
    return np.array(on_plate(u, v + dv, h_top))


def rmf_widths(P_, w0):
    """Rotation-minimising frame: transport the width direction w0 along the polyline P_ (double-reflection method)."""
    T = []
    for i in range(len(P_)):
        t = P_[min(i + 1, len(P_) - 1)] - P_[max(i - 1, 0)]
        T.append(t / max(np.linalg.norm(t), 1e-9))
    w = np.array(w0, float)
    w -= T[0] * np.dot(w, T[0])
    w /= np.linalg.norm(w)
    ws = [w]
    for i in range(len(P_) - 1):
        v1 = P_[i + 1] - P_[i]
        c1 = np.dot(v1, v1)
        if c1 < 1e-12:
            ws.append(ws[-1])
            continue
        rL = ws[-1] - (2 / c1) * np.dot(v1, ws[-1]) * v1
        tL = T[i] - (2 / c1) * np.dot(v1, T[i]) * v1
        v2 = T[i + 1] - tL
        c2 = np.dot(v2, v2)
        w = rL if c2 < 1e-12 else rL - (2 / c2) * np.dot(v2, rL) * v2
        w -= T[i + 1] * np.dot(w, T[i + 1])
        ws.append(w / np.linalg.norm(w))
    return T, ws


def rotate_about(v, axis, ang):
    axis = axis / np.linalg.norm(axis)
    return v * math.cos(ang) + np.cross(axis, v) * math.sin(ang) + axis * np.dot(axis, v) * (1 - math.cos(ang))


def ribbon(name, legs, net, a_name, b_name, width=16.0):
    """Flat FFC ribbon (v2). `legs` = [{'pts': waypoints (mm), 'w0': width direction at the start, 'w1': at the end or None}].
    Consecutive legs share their end/start point and the strip is creased there along the bisector, as a real FFC is folded to
    change direction in its own plane. Within a leg the width direction is parallel-transported (rotation-minimising frame), so
    the strip bends flatwise wherever the path allows; any mismatch with w1 is spread along the leg as a twist. Folds, twists
    and edgewise bends are measured by the checks and reported, never hidden."""
    half = width / 2
    leg_data = []
    for leg in legs:
        pts = cr_samples(np.array(leg['pts'], float), n=14)
        P_ = np.array(pts)
        T, ws = rmf_widths(P_, leg['w0'])
        seg = np.linalg.norm(np.diff(P_, axis=0), axis=1)
        cum = np.concatenate([[0], np.cumsum(seg)])
        twist = 0.0
        if leg.get('w1') is not None:
            w1 = np.array(leg['w1'], float)
            w1 -= T[-1] * np.dot(w1, T[-1])
            w1 /= np.linalg.norm(w1)
            we = ws[-1]
            twist = math.atan2(np.dot(np.cross(we, w1), T[-1]), np.dot(we, w1))
            ws = [rotate_about(w, T[i], twist * cum[i] / cum[-1]) for i, w in enumerate(ws)]
        leg_data.append({'P': P_, 'T': T, 'W': [np.array(w) for w in ws], 'cum': cum, 'twist_deg': math.degrees(twist)})
    folds = []
    strips = []
    for k, ld in enumerate(leg_data):
        P_, T, Wd, cum = ld['P'], ld['T'], ld['W'], ld['cum']
        lo, hi = 0, len(P_)
        head = tail = None
        if k > 0:
            prev = leg_data[k - 1]
            h1, h2, w2 = prev['T'][-1], T[0], Wd[0]
            c = h2 - h1
            c /= np.linalg.norm(c)
            lam = half / max(abs(np.dot(c, w2)), 1e-6)
            lo = int(np.searchsorted(cum, lam * abs(np.dot(c, h2)) + .3))
            head = (P_[0], c * lam * np.sign(np.dot(c, w2)))
            folds.append({'at_mm': [round(float(x), 2) for x in P_[0]], 'angle_deg': round(math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(h1, h2)))))), 1), 'crease_half_length_mm': round(float(lam), 2)})
        if k < len(leg_data) - 1:
            h1, w1, h2 = T[-1], Wd[-1], leg_data[k + 1]['T'][0]
            c = h2 - h1
            c /= np.linalg.norm(c)
            lam = half / max(abs(np.dot(c, w1)), 1e-6)
            hi = int(np.searchsorted(cum, cum[-1] - lam * abs(np.dot(c, h1)) - .3))
            tail = (P_[-1], c * lam * np.sign(np.dot(c, w1)))
        centres = [P_[i] for i in range(lo, hi)]
        halfw = [Wd[i] * half for i in range(lo, hi)]
        if head is not None:
            centres.insert(0, head[0])
            halfw.insert(0, head[1])
        if tail is not None:
            centres.append(tail[0])
            halfw.append(tail[1])
        strips.append((centres, halfw))
    vs = []
    faces = []
    for centres, halfw in strips:
        base = len(vs)
        for q, h in zip(centres, halfw):
            vs.extend([q - h, q + h])
        faces.extend([(base + i * 2, base + i * 2 + 1, base + i * 2 + 3, base + i * 2 + 2) for i in range(len(centres) - 1)])
    o = mesh(name, vs, faces, white, WIRING, 'wiring', 350, True)
    sol = o.modifiers.new('Ribbon thickness', 'SOLIDIFY')
    sol.thickness = .00015
    sol.offset = 0
    o['electrical_net'] = net
    o['anchor_a'] = a_name
    o['anchor_b'] = b_name
    o['contact_a'] = a_name
    o['contact_b'] = b_name
    o['lead'] = name
    o['ends'] = [leg_data[0]['P'][0].tolist(), leg_data[-1]['P'][-1].tolist()]
    o['kind'] = 'ribbon'
    o['wire_radius_mm'] = .075
    o['ribbon_width_mm'] = width
    o['length_mm'] = float(sum(ld['cum'][-1] for ld in leg_data))
    o['samples'] = [list(map(float, p)) for ld in leg_data for p in ld['P']]
    o['widths'] = [list(map(float, w)) for ld in leg_data for w in ld['W']]
    o['leg_sizes'] = [len(ld['P']) for ld in leg_data]
    o['leg_twist_deg'] = [round(ld['twist_deg'], 2) for ld in leg_data]
    o['strip_samples'] = [list(map(float, q)) for centres, _ in strips for q in centres]
    o['strip_halfwidths'] = [list(map(float, h)) for _, halfw in strips for h in halfw]
    o['folds'] = json.dumps(folds)
    CABLES.append(o)
    for i, ld in enumerate([leg_data[0], leg_data[-1]]):       # blue stiffeners at both connector ends (Astra's)
        q = ld['P'][0] if i == 0 else ld['P'][-1]
        w = ld['W'][0] if i == 0 else ld['W'][-1]
        d = (ld['P'][1] - q) if i == 0 else (ld['P'][-2] - q)
        d /= np.linalg.norm(d)
        c = q + d * 2.5
        t = np.cross(w, d)
        vv = [c + w * s * half + d * s2 * 2.5 + t * s3 * .25 for s3 in (-1, 1) for s2 in (-1, 1) for s in (-1, 1)]
        mesh('CSI_blue_stiffener_' + str(i), vv, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 2, 6, 4), (1, 5, 7, 3), (0, 4, 5, 1), (2, 3, 7, 6)], blue, WIRING, 'wiring', 350)
    return o


def build_wiring(mode='assembled'):
    """Every route starts and ends on an anchor that sits on the part it connects; intermediate waypoints are expressed
    relative to those parts and to the plate's openings. mode='exploded' uses direct routes between the lifted anchors.
    v2: the conductors of the JR leads end on their own HAT contacts (2.54 mm rows); the balance lead and its pigtail end on
    JST-XH contacts (2.5 mm pitch) and on the VIN terminal's wire entries; the CSI ribbon is a creased FFC (see ribbon())."""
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
    op = lambda x, y, h: np.array(on_plate(x, y, h))
    fr = lambda yc, xc, zc: np.array(dt((xc, yc, zc), 'front'))      # front-bracket CAD frame: x across (+right), y along (+front), z up
    CH0 = [(brown, 'GND'), (orange, 'PWM')]                 # red V+ removed (doc): the V+ cavity stays empty
    CH1 = [(brown, 'GND'), (red, 'V+'), (orange, 'PWM')]    # colours assumed (doc: "4-pin servo"; photo #14 shows the stock harness)
    LED = [('R', red, 'Jumper_housing_ch2_R'), ('G', wiregreen, 'Jumper_housing_ch3_G'), ('B', wireblue, 'Jumper_housing_ch4_B'), ('GND', black, 'Jumper_housing_ch5_GND')]
    if mode == 'assembled':
        ch0 = plug_jr('Plug_JR_ch0_ESC', 0, H_JR)
        ch1 = plug_jr('Plug_JR_ch1_servo', 1, H_JR)
        led_pins = {'R': plug_dupont('Jumper_housing_ch2_R', 2, 'PWM', H_DU), 'G': plug_dupont('Jumper_housing_ch3_G', 3, 'PWM', H_DU),
                    'B': plug_dupont('Jumper_housing_ch4_B', 4, 'PWM', H_DU), 'GND': plug_dupont('Jumper_housing_ch5_GND', 5, 'GND', H_DU)}
        # JST-XH 3-pin pair on the plate in front of the rear-left slot; contacts at 2.5 mm pitch across the car (red / white / black)
        sx, sy = S['plate_slots']['rear_left'][:2]
        sx += 3.0                                    # 3 mm to the car's right of the slot's axis: leaves a corridor for the ESC lead
        jst_box = deck_box('Balance_JST_XH_3pin_pair', (sx, sy + 17, 4.5), (7.9, 11.5, 7), white, WIRING, 'deck', 195, .5)
        for j, nm in enumerate(['red', 'white', 'black']):
            anchor('JST_bat_' + nm, on_plate(sx + (1 - j) * 2.5, sy + 17 - 5.75, 4.5), jst_box, axis=fwd, pin='Balance_JST_XH_3pin_pair', housing_mm=6)
            if nm != 'white':
                anchor('JST_hat_' + nm, on_plate(sx + (1 - j) * 2.5, sy + 17 + 5.75, 4.5), jst_box, axis=fwd, pin='Balance_JST_XH_3pin_pair', housing_mm=6)
    else:
        ch0, ch1 = E('Plug_JR_ch0_ESC'), E('Plug_JR_ch1_servo')
        led_pins = {k: E(h) for k, _, h in LED}
    if mode == 'exploded':
        def direct(a, b, bulge=(0, 0, 25)):
            a = np.array(a, float)
            b = np.array(b, float)
            return [a, a + [0, 0, 8], (a + b) / 2 + np.array(bulge), b + [0, 0, 8], b]
        bundle('PWM0_ESC_lead', direct(E('esc_signal'), ch0), WR['esc_signal'], CH0, 'HAT PWM0 -> ESC signal (red removed)', 'esc_signal', 'Plug_JR_ch0_ESC', 'servo_lead')
        bundle('PWM1_steering_lead', direct(E('servo_lead'), ch1), WR['servo_lead'], CH1, 'HAT PWM1 -> steering servo', 'servo_lead', 'Plug_JR_ch1_servo', 'servo_lead')
        for name, mat, housing in LED:
            cable('Tail_LED_jumper_' + name, direct(E('LED_' + name), led_pins[name], (0, 0, 15)), WR['jumper'], mat, 'HAT ch2/3/4 + GND -> tail LED ' + name, 'LED_' + name, housing, 'jumper', contact_a='LED_' + name, contact_b=housing)
        for j, (name, mat) in enumerate([('red', red), ('white_UNCONNECTED', white), ('black', black)]):
            key = name.split('_')[0]
            off = (0, -(1 - j) * 2.2, 0)
            cable('Balance_' + name, direct(E('battery_balance') + np.array(off), E('JST_bat_' + key), (0, 0, 6)), WR['balance'], mat, 'balance lead -> JST-XH', 'battery_balance', 'JST_bat_' + key, 'balance', contact_b='JST_bat_' + key, run_offset=off, lead='Balance')
        for name, mat, tgt in [('red', red, 'VIN_plus'), ('black', black, 'VIN_minus')]:
            cable('VIN_pigtail_' + name, direct(E('JST_hat_' + name), E(tgt), (0, 0, 40)), WR['balance'], mat, 'JST pigtail -> HAT VIN', 'JST_hat_' + name, tgt, 'balance', contact_a='JST_hat_' + name, contact_b=tgt, lead='VIN_pigtail')
        for name, mat, a, b in [('pos', red, 'con2_bat_pos', 'battery_main_pos'), ('neg', black, 'con2_bat_neg', 'battery_main_neg')]:
            cable('Battery_main_' + name, direct(E(a), E(b), (0, 0, 6)), WR['battery_main'], mat, 'battery 2-pin -> connector', a, b, 'battery_main')
        for name, mat, a, b in [('pos', red, 'con2_esc_pos', 'esc_power_pos'), ('neg', black, 'con2_esc_neg', 'esc_power_neg')]:
            cable('ESC_power_lead_' + name, direct(E(a), E(b), (0, 0, 10)), WR['battery_main'], mat, 'connector -> ESC power', a, b, 'battery_main')
        for name, mat in [('pos', orange), ('neg', black)]:
            cable('Motor_lead_' + name, direct(E('motor_' + name), E('bullet_' + name + '_motor_side'), (0, 0, 6)), WR['motor'], mat, 'motor -> bullet', 'motor_' + name, 'bullet_' + name + '_motor_side', 'motor', contact_b='bullet_' + name + '_motor_side')
            cable('ESC_motor_lead_' + name, direct(E('bullet_' + name + '_esc_side'), E('esc_motor_' + name), (0, 0, 6)), WR['motor'], mat, 'bullet -> ESC', 'bullet_' + name + '_esc_side', 'esc_motor_' + name, 'motor', contact_a='bullet_' + name + '_esc_side')
        a = E('CSI_pi')
        b = E('CSI_camera')
        ribbon('CSI_white_16mm_ribbon', [{'pts': [a, a + up * 12, (a + b) / 2 + [0, 0, 30], b - PI['cam_up'] * 12, b], 'w0': fwd, 'w1': PI['cam_left']}], 'Pi CSI -> camera', 'CSI_pi', 'CSI_camera')
        return
    # ---------------- assembled routes (waypoints relative to the parts and to the plate's openings; see README)
    # ESC signal lead (v3 route): ESC's left face -> up through the front-left slot -> lies flat on the plate's left strip at
    # x_plate -48.8 (left of the Pi standoff at (-42.8, -4); the ribbon's leg 2 and its descent sheet pass above it) -> rearward to
    # behind the Pi -> climbs at (-48.8, -12), outside the Pi/HAT's left edge, turning a quarter turn on the way so that its width
    # lies along fwd -> wide U-turn (R 8) over the HAT into the ch0 plug from above. Brown GND + orange signal, each to its own
    # row; red V+ removed (doc). v2 ran rearward under the Pi at x -37.5 and climbed at -41.5; that corridor now carries the
    # VIN pigtail, and the flat lead could not pass between the standoff and the JST housing anyway.
    esc = E('esc_signal')
    R0 = (ch0 - op(-48.8, -4.25, 49.5))               # U-turn: from x_plate -48.8 to the plug, in the x-h plane at y -4.25
    Ru = abs(np.dot(R0, -left)) / 2
    cu0 = op(-48.8, -4.25, 49.5) - left * Ru
    slot_w = -left * math.cos(math.radians(25)) + fwd * math.sin(math.radians(25))     # in the slot the 6.4 mm lead sits 25 deg across the 7.5 mm slot (0.8 mm margins)
    pts = [esc, esc + [-2, 3, 5], slot_point('front_left', -18, .2, -2), slot_point('front_left', -10, .2, -2), slot_point('front_left', -7.5, .2, -2)] + \
          [op(-42.3, 15.5 + 5 * math.cos(math.radians(t)), -2.5 + 5 * math.sin(math.radians(t))) for t in (22.5, 45, 67.5, 90)] + \
          [op(-54.3 + 12 * math.cos(math.radians(t)), 12 - 12 * math.sin(math.radians(t)), 2.5) for t in (0, 15, 30, 45)] + \
          [op(-38.5 + 10.3 * math.cos(math.radians(t)), -3.8 + 10.3 * math.sin(math.radians(t)), 2.5) for t in (150, 165, 180)] + \
          [op(-48.8, -8, 2.5), op(-48.8, -11.54, 3.96), op(-48.8, -13, 7.5),                     # 0-4 slot; 5-8 flatwise exit arc (R 5); 9-15 S-turn left onto the strip (R 12 / R 10.3, edgewise); 16-18 strip, climb base arc (R 5, flatwise)
           op(-48.8, -12.5, 20), op(-48.8, -12, 33), op(-48.6, -7, 42), op(-48.8, -4.25, 49.5)] + \
          [cu0 - left * Ru * math.cos(math.radians(t)) + up * Ru * math.sin(math.radians(t)) for t in (150, 120, 90, 60, 30, 0)] + [ch0 + up * 4.5, ch0]   # 19-22 climb (quarter twist); 23-28 U-turn; 29-30
    bundle('PWM0_ESC_lead', pts, WR['esc_signal'], CH0, 'HAT PWM0 -> ESC signal; red V+ removed (doc)', 'esc_signal', 'Plug_JR_ch0_ESC', 'servo_lead',
           wkeys=[(2, slot_w), (5, slot_w), (9, -left), (15, -left), (16, -left), (20, fwd), (21, fwd)])
    # Steering servo lead: servo's rear face -> rearward under the plate, over the motor and its heatsink -> up through the
    # rear-right slot (behind the Pi) -> along the rear of the stack at mid-height -> U-turn into the ch1 plug from above.
    # (The plate window is not an opening: the adapter bar runs under all of it.)
    # v3: width along fwd (the three conductors side by side along the car) from the slot to the plug; under the plate the
    # transported frame stands the lead on edge (h -8 +/- 2.54, the upper conductor 0.8 mm below the plate). The only edgewise
    # bend is the entry into the slot, a 6.5 mm arc (inner conductor 6.5 - 2.54); the turns to the run behind the stack and up
    # to the climb are flatwise (R 4). v2's conductors were collinear under the plate (penetration 1.28 mm).
    sv = E('servo_lead')
    u1, v1 = PI['pwm'][1]
    pts = [sv, sv + [-5, -2, 8], np.array([sv[0] - 17, -33, D['tub_bottom_z'] + 42]), op(35, -5, -9), op(35, -22, -9)] + \
          [op(35, -27 - 6.5 * math.sin(math.radians(t)), -2.5 - 6.5 * math.cos(math.radians(t))) for t in (0, 22.5, 45, 67.5, 90)] + \
          [op(35, -33.5, 2), op(35, -33.5, 8)] + [op(31 + 4 * math.cos(math.radians(t)), -33.5, 9 + 4 * math.sin(math.radians(t))) for t in (0, 22.5, 45, 67.5, 90)] + \
          [op(20, -33.5, 13), op(-4, -33.5, 14)] + [op(-10 - 4 * math.sin(math.radians(t)), -33.5, 18 - 4 * math.cos(math.radians(t))) for t in (0, 22.5, 45, 67.5, 90)] + \
          [op(-14, -33.5, 26), op(-14.5, -30, 32), op(-15.5, -20, 38), op(-16, -12, 44), op(-16, -5, 50), op(-16.5, -4.5, 58), op(-19, -4.25, 64.5), op(-24, -4.25, 65), op(-28.5, -4.25, 59.5),
           ch1 + up * 9, ch1 + up * 4.5, ch1]
    bundle('PWM1_steering_lead', pts, WR['servo_lead'], CH1, 'HAT PWM1 -> steering servo (doc; lead colours assumed)', 'servo_lead', 'Plug_JR_ch1_servo', 'servo_lead',
           wkeys=[(9, fwd), (11, fwd), (16, fwd), (17, fwd), (18, fwd), (19, fwd), (24, fwd), (25, fwd), (27, fwd)])
    # Tail LED jumpers: F-F housings on the module pins (Back bracket) -> forward over the plate's rear -> down into the DuPont housings.
    for j, (name, mat, housing) in enumerate(LED):
        a = E('LED_' + name)
        b = led_pins[name]
        pts = [a, a + up * 4, a + up * 9 + fwd * 3, op(-10 + j * 4, -48, 44), op(-16 + j * 3, -26, 46), b + up * 10 - fwd * 9, b + up * 8 - fwd * 2.5, b + up * 4, b]
        cable('Tail_LED_jumper_' + name, pts, WR['jumper'], mat, 'HAT ch2/ch3/ch4 PWM + GND -> KY-016 tail LED (position estimated)', 'LED_' + name, housing, 'jumper', contact_a='LED_' + name, contact_b=housing)
    # Balance lead: leaves the pack's rear end (photo), up through the rear-left slot, into the JST-XH contacts (red / white / black
    # at 2.5 mm; 2.2 mm in the slot); the white middle wire stops at the housing.
    bal = E('battery_balance')
    for j, (name, mat) in enumerate([('red', red), ('white_UNCONNECTED', white), ('black', black)]):
        key = name.split('_')[0]
        tgt = E('JST_bat_' + key)
        off = np.array([0, -(1 - j) * 2.2, 0])
        base = [bal, bal + [-8, 4, 3], slot_point('rear_left', -8), slot_point('rear_left', 2)]
        pts = [p + off for p in base] + [tgt - fwd * 4, tgt]
        cable('Balance_' + name, pts, WR['balance'], mat, '3-pin balance lead (JST-XH) -> VIN pigtail; white middle wire not connected', 'battery_balance', 'JST_bat_' + key, 'balance', contact_b='JST_bat_' + key, run_offset=off, lead='Balance')
    # Pigtail (v3 route): JST hat-side contacts -> 4 mm forward, U-turn back along the JST housing's left side (the corridor
    # between the Pi standoff at (-42.8, -4) and the housing: red at x_plate -37.1 / h 6.5 beside black at -39.3 / h 4.5) ->
    # climbs behind the stack at (-37.1, -20) / (-39.3, -17.5) -> across to the car's left above the HAT (h_hat_top + 3) ->
    # forward outboard of the HAT -> quarter arcs (red 4.4 mm about the black's 3 mm, one outboard of the other) into the VIN
    # terminal's outboard wire entries, horizontally. Terminal position and +/- order are assumed (no HAT silkscreen seen).
    # v2 ran the pigtail across the plate under the Pi at y_plate 2 and up the stack's left side at x -52.5; its two wires
    # crossed on the final climb and both arcs shared one radius about one x, so the red wire's approach ran through the
    # black's arc (penetration 0.85 mm, GPT-6-Astra's audit).
    ht = PI['h_hat_top'] + 3
    for name, mat, tgt in [('red', red, 'VIN_plus'), ('black', black, 'VIN_minus')]:
        a = E('JST_hat_' + name)
        b = E(tgt)
        vt = S['hat_vin_terminal_plate_xy'][1] + (2.54 if name == 'red' else -2.54)     # the terminal entry's y_plate (plus at +2.54, minus at -2.54)
        if name == 'red':
            xr, hr, yc, Ra, xa, Rl = -37.1, 6.5, -20.0, 4.4, -52.9, 3.8
        else:
            xr, hr, yc, Ra, xa, Rl = -39.3, 4.5, -17.5, 3.0, -51.5, 2.5
        cx = (-29.5 if name == 'red' else -34.5) - Rl                               # U-turn: semicircle from the JST contact (the black run then jogs 0.2 mm right of its loop's end)
        loop = [op(cx + Rl * math.cos(math.radians(t)), -2.12 + Rl * math.sin(math.radians(t)), 4.5 + (hr - 4.5) * min(1.0, t / 90.0)) for t in (45, 90, 135, 180)]
        pts = [a, a + fwd * 4] + loop + [op(xr, -6, hr), op(xr, -14, hr), op(xr, yc, hr + 2.5), op(xr, yc, 20), op(xr, yc, ht - 3), op(xr - 3, yc, ht),
               op(-46, yc, ht), op(xa, yc + 3, ht), op(xa, (vt - Ra) / 2 + yc / 2, ht)] + \
              [op(-48.5 + Ra * math.cos(math.radians(t)), vt - Ra + Ra * math.sin(math.radians(t)), ht) for t in (180, 157.5, 135, 112.5, 90)] + [b]
        cable('VIN_pigtail_' + name, pts, WR['balance'], mat, 'JST pigtail -> HAT VIN ' + ('+' if name == 'red' else '-') + ' (terminal position and polarity order assumed)', 'JST_hat_' + name, tgt, 'balance', contact_a='JST_hat_' + name, contact_b=tgt, lead='VIN_pigtail')
    # Battery main lead: rear end of the pack, a round loop up and over onto the 2-pin connector on the pack (v2: radius >= 3 x OD).
    for name, mat, a, b in [('pos', red, 'battery_main_pos', 'con2_bat_pos'), ('neg', black, 'battery_main_neg', 'con2_bat_neg')]:
        pa, pb = E(a), E(b)
        pts = [pa, pa + [-5, 0, .5], pa + [-8, 0, 3], pa + [-8.5, 0, 7.5], pa + [-5, 0, 12], pb + [-5.5, 0, 3.2], pb + [-2, 0, 1.7], pb]
        cable('Battery_main_' + name, pts, WR['battery_main'], mat, 'battery 2-pin main lead -> connector on the pack (photo)', a, b, 'battery_main')
    strap_top = A['battery_z'] + 14
    for name, mat, a, b in [('pos', red, 'con2_esc_pos', 'esc_power_pos'), ('neg', black, 'con2_esc_neg', 'esc_power_neg')]:
        pa, pb = E(a), E(b)
        pts = [pa, pa + [6, 0, 2], np.array([A['battery_x'], pa[1], strap_top + 3.5]), np.array([A['battery_x'] + 22, pa[1], strap_top + 1.5]), np.array([pb[0] - 5, pa[1], pb[2] + 7.5]), pb + [-1.5, 0, 4.5], pb + [-.3, 0, 1.8], pb]
        cable('ESC_power_lead_' + name, pts, WR['battery_main'], mat, 'connector -> ESC power input', a, b, 'battery_main')
    # Motor leads: brush tabs (outboard-lower quadrant of the front end-bell) -> across in front of the end-bell -> into the bullets
    # (lying across the car over the spine) along their axis; the ESC's leads leave the bullets' other ends and curve forward into
    # the ESC's rear face (photo #14).
    # pos (outer tab) runs along x 84 in front of the end-bell into the inner bullet (y -1) through a 5 mm arc; neg (inner tab)
    # climbs outboard of it at x 87.5 into the outer bullet (y -7) through a 4.5 mm arc (v3; 4.2 in v2) that ends on the bullet
    # axis and continues 2 mm into the heat-shrink along it. v3: the v2 lead ended exactly where the arc met the axis, and the
    # spline's end extrapolation kinked there (2.32 mm measured against 3.3 required, in a 4.2 mm arc); the straight run inside
    # the heat-shrink gives the spline its true end tangent, and the arc is sampled every 11.25 deg.
    def arc_xy(cx, cy, R, z0, z1, angs=(180, 157.5, 135, 112.5, 90)):
        return [np.array([cx + R * math.cos(math.radians(t)), cy + R * math.sin(math.radians(t)), z0 + (z1 - z0) * (180 - t) / 90]) for t in angs]
    for name, mat in [('pos', orange), ('neg', black)]:
        a, b = E('motor_' + name), E('bullet_' + name + '_motor_side')
        if name == 'pos':
            pts = [a, np.array([84, -31, 37.3]), np.array([84, -22, 38.4]), np.array([84, -13, 39.0])] + arc_xy(89, b[1] - 5, 5, 39.1, 39.7) + [np.array([90.5, b[1], b[2]]), b]
        else:
            Rn = 4.5
            pts = [a, np.array([85.5, -26.5, 30.5]), np.array([87.5, -21.5, 34.5]), np.array([b[0] - Rn, -16.5, 38.6]), np.array([b[0] - Rn, b[1] - Rn - 2.2, b[2] - .1])] + \
                  arc_xy(b[0], b[1] - Rn, Rn, b[2], b[2], angs=tuple(np.arange(180, 89.9, -11.25))) + [b + [2, 0, 0]]
        cable('Motor_lead_' + name, pts, WR['motor'], mat, 'motor brush tab -> bullet (photos #14 #15)', 'motor_' + name, 'bullet_' + name + '_motor_side', 'motor', contact_b='bullet_' + name + '_motor_side')
        a, b = E('bullet_' + name + '_esc_side'), E('esc_motor_' + name)
        if name == 'neg':
            pts = [a, a + [6, 1, -.3], np.array([b[0] - 1, -3.5, 38.8]), np.array([b[0] + 1, 0, 37.8]), np.array([b[0] + .8, 3, 36.8]), b]
        else:
            pts = [a, a + [2.5, .4, -.1], np.array([b[0] - 1.2, .6, 39]), np.array([b[0], 2.6, 38]), np.array([b[0] + .2, 4.3, 36.8]), b]
        cable('ESC_motor_lead_' + name, pts, WR['motor'], mat, 'bullet -> ESC brushed output (rear face, photo #14)', 'bullet_' + name + '_esc_side', 'esc_motor_' + name, 'motor', contact_a='bullet_' + name + '_esc_side')
    # CSI ribbon (v2 route, four legs, three folds): up out of the Pi's connector (leaning 0.6 mm away from the cooler's last fin),
    # bends flatwise toward the car's left and runs under the HAT over the cooler, past the HAT's left end, down to the plate's
    # left strip; FOLD 1 -> forward along the plate's left edge; FOLD 2 at the plate's front -> climbs diagonally inboard over the
    # upright's shelf and its block; FOLD 3 on the car's centreline -> forward over the upright's sloping beam and up behind the
    # camera face into the FFC connector from below. No edgewise bends: every direction change in the ribbon's plane is a fold.
    a = E('CSI_pi')
    b = E('CSI_camera')
    cu = PI['csi_u']
    cv = PI['csi_v'] + PI['csi_exit_dv']
    hpt = PI['h_pi_top']
    leg1 = {'pts': [a, op(cu + 1, cv, hpt + 6), op(cu + 1, cv, hpt + 7.8), op(cu + .6, cv, hpt + 9.3), op(cu - .5, cv, hpt + 10.4), op(cu - 2, cv, hpt + 10.8), op(cu - 12, cv, hpt + 10.8), op(-30, cv, hpt + 10.8), op(-44, cv, hpt + 10.8),
                    op(-47.5, cv, hpt + 9.8), op(-49.3, cv, hpt + 6.5), op(-49.6, cv, 12.5), op(-49.8, cv, 9), op(-50.5, cv, 6.5), op(-52.3, cv, 4.67), op(-54.8, cv, 4.0), op(-56.5, cv, 4.0)], 'w0': fwd, 'w1': None}
    leg2 = {'pts': [op(-56.5, cv, 4.0), op(-56.5, 25, 4.0), op(-56.5, 46, 4.0)], 'w0': left, 'w1': None}
    p2 = op(-56.5, 46, 4.0)
    h3 = fr(119.6, 0, 8.1) - p2                   # plan-view direction to the centreline fold; every leg-3 waypoint lies on this line
    h3 /= np.linalg.norm(h3)
    leg3 = {'pts': [p2, p2 + h3 * 8, p2 + h3 * 20 + up * 7.7, p2 + h3 * 35 + up * 20.7, p2 + h3 * 48 + up * 31.7, fr(119.6, 0, 38.2)], 'w0': np.cross(up, h3), 'w1': None}
    leg4 = {'pts': [fr(119.6, 0, 38.2), fr(130.6, 0, 38.4), fr(136.6, 0, 40.7), fr(139.1, 0, 45.2), b], 'w0': left, 'w1': PI['cam_left']}
    ribbon('CSI_white_16mm_ribbon', [leg1, leg2, leg3, leg4], 'Raspberry Pi CSI -> camera module (20-25 cm ribbon, doc; route assumed)', 'CSI_pi', 'CSI_camera')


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
        # v3: 0.02 mm longer toward the battery piece (its rear face 0.02 mm inside the battery box, the far face unchanged): the two
        # boxes abutted on x = 98 with one exactly shared STL vertex (98, 6.5, tub floor + 3), which fused them into one
        # vertex-connected component (GPT-6-Astra, 10-27). A 0.02 mm overlap only grows the compound (conservative).
        obox('COLLISION_esc', (ex - .01, ey, ez), (A['esc_length'] + .02, A['esc_width'], A['esc_height']), source='ESC_case (+0.02 mm toward the battery piece, v3: no shared vertex)')
        sx, sy, sz = (A['servo_' + a] for a in 'xyz')
        obox('COLLISION_servo', (sx, sy, sz), (A['servo_length'], A['servo_width'], A['servo_height']), source='Steering_servo')
    if P['collision']['include_electronics_stack']['value']:
        cu, cv = S['pi_board_centre_plate_xy']
        h0 = 0
        h1 = PI['h_pin_top'] + 4
        o = deck_box('COLLISION_pi_hat_stack', (cu - 5, cv, (h0 + h1) / 2), (85, 56.5, h1 - h0), None, COLLISION, 'collision', 0)
        cpiece(o, 'box', 'Pi + standoffs + HAT + pins + plugs over the Pi footprint, plate top to plug tops')
        C, Rc = camera_pose()
        o = box('COLLISION_camera_module', C - PI['cam_fwd'] * 6, (12, 27, 26), None, COLLISION, 'collision', 0, rot=euler_of(Rc))
        cpiece(o, 'box', 'camera board + lens barrel envelope (follows the deck roll)')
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


def seg_min_dist(P_, Q_):
    """Exact minimum distance between two polylines (mm): every segment pair, interior stationary point or one of the four
    boundary minima (v3, same-lead penetration test). Returns (distance, point on P, point on Q)."""
    a, u = P_[:-1], P_[1:] - P_[:-1]
    b, v = Q_[:-1], Q_[1:] - Q_[:-1]
    d = a[:, None, :] - b[None, :, :]
    uu = (u * u).sum(1)[:, None]
    vv = (v * v).sum(1)[None, :]
    uv = (u[:, None, :] * v[None, :, :]).sum(2)
    ud = (u[:, None, :] * d).sum(2)
    vd = (v[None, :, :] * d).sum(2)
    den = uu * vv - uv * uv
    with np.errstate(divide='ignore', invalid='ignore'):
        s0 = (uv * vd - vv * ud) / den
        t0 = (uu * vd - uv * ud) / den
        cands = [(s0, t0, (den > 1e-12) & (s0 >= 0) & (s0 <= 1) & (t0 >= 0) & (t0 <= 1))]
        for f in (0.0, 1.0):
            cands.append((np.full(den.shape, f), np.clip((vd + f * uv) / vv, 0, 1), np.ones(den.shape, bool)))
            cands.append((np.clip((f * uv - ud) / uu, 0, 1), np.full(den.shape, f), np.ones(den.shape, bool)))
    best = np.full(den.shape, np.inf)
    bs = np.zeros(den.shape)
    bt = np.zeros(den.shape)
    for s, t, ok in cands:
        s = np.nan_to_num(s)
        t = np.nan_to_num(t)
        delta = d + s[..., None] * u[:, None, :] - t[..., None] * v[None, :, :]
        dist = np.sqrt((delta * delta).sum(2))
        dist[~ok] = np.inf
        better = dist < best
        best = np.where(better, dist, best)
        bs = np.where(better, s, bs)
        bt = np.where(better, t, bt)
    i, j = np.unravel_index(int(np.argmin(best)), best.shape)
    return float(best[i, j]), a[i] + bs[i, j] * u[i], b[j] + bt[i, j] * v[j]


def check_model(write=True):
    """v2 checks. Per cable: ends (contact axes where a contact exists, else the part anchor within 1 mm + the lead's run offset),
    clearance to every solid part (face-wide for the ribbon: 9 samples across its width, thickness included), bend radius,
    ribbon folds / twist / edgewise turns, cable-versus-cable clearance, ribbon length. Nothing is enforced; everything is written.
    v3: plus the same-lead test: the conductors of one flat lead (and the two pigtail wires) may touch but not penetrate each
    other: exact centreline distance >= r_a + r_b (penetration depth > 0.001 mm fails), for every pair of a lead."""
    from mathutils.bvhtree import BVHTree
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    CLEAR = W['clearance_mm']['value']
    excluded = ('CSI_blue_stiffener', 'Motor_bullet', 'Plug_', 'Jumper_housing', 'Balance_JST', 'Tail_LED_leg', 'Tail_LED_jumper_housing', 'Motor_tab', 'HAT_VIN_screw',
                'HAT_VIN_wire_entry', 'HAT_PWM_', 'GPIO_pin', 'Pi_CSI_connector', 'Camera_FFC')
    solids = [o for o in BASE.children_recursive if o.type == 'MESH' and o not in list(COLLISION.objects) and o not in CABLES and not o.name.startswith(excluded)]

    def bvh_of(o):
        me = o.evaluated_get(dg).to_mesh()
        verts = [o.matrix_world @ v.co for v in me.vertices]
        polys = [tuple(p.vertices) for p in me.polygons]
        if not polys:
            return None
        tree = BVHTree.FromPolygons(verts, polys)
        bb = np.array([[v.x, v.y, v.z] for v in verts]) / M
        return (o, tree, bb.min(0) - 3, bb.max(0) + 3)
    trees = []
    for o in solids:
        try:
            t = bvh_of(o)
            if t:
                trees.append(t)
        except Exception as e:
            print('BVH skip', o.name, e)
    cable_trees = []
    for o in CABLES:
        try:
            t = bvh_of(o)
            if t:
                cable_trees.append(t)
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

    def probe(points, cums, total, need, skip_mm=6.0):
        viol = []
        for p, s in zip(points, cums):
            if s < skip_mm or total - s < skip_mm:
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
                    viol.append({'at_mm': [round(float(x), 1) for x in p], 'part': so.name, 'distance_mm': round(dmm, 3), 'inside': bool(ins)})
        return viol

    def contact_check(end, cname):
        e = ANCHORS[cname]
        c = np.array(e.matrix_world.translation) / M
        ax = np.array(e['contact_axis'], float)
        d = np.array(end, float) - c
        axial = float(np.dot(d, ax))
        lateral = float(np.linalg.norm(d - ax * axial))
        return {'contact': cname, 'pin': str(e.get('pin', '')), 'lateral_mm': round(lateral, 3), 'axial_mm': round(axial, 3), 'ok': bool(lateral <= 0.3 and -0.5 <= axial <= float(e['contact_housing_mm']))}

    def ribbon_checks(o):
        S_ = np.array(o['samples'], float)
        Wd = np.array(o['widths'], float)
        legs = []
        i0 = 0
        for k, n in enumerate(list(o['leg_sizes'])):
            P_, Wl = S_[i0:i0 + n], Wd[i0:i0 + n]
            i0 += n
            seg = np.diff(P_, axis=0)
            L = np.linalg.norm(seg, axis=1)
            T = seg / np.maximum(L[:, None], 1e-9)
            flat_r, edge_deg, worst, edge_at = 1e9, 0.0, 0.0, None
            for i in range(1, len(T)):
                ang = math.acos(float(np.clip(np.dot(T[i - 1], T[i]), -1, 1)))
                if ang < 1e-6:
                    continue
                bvec = T[i] - T[i - 1]
                bvec /= np.linalg.norm(bvec)
                fe = abs(float(np.dot(bvec, Wl[i])))            # edgewise fraction of this turn (in the ribbon's own plane)
                radius = (L[i - 1] + L[i]) / 2 / (2 * math.sin(ang / 2))
                if fe < .5:
                    flat_r = min(flat_r, radius)
                e = math.degrees(ang) * fe
                edge_deg += e
                if e > worst:
                    worst, edge_at = e, P_[i]
            twist = float(o['leg_twist_deg'][k])
            length = float(L.sum())
            rate = abs(twist) / max(length, 1e-6) * 10
            legs.append({'leg': k, 'length_mm': round(length, 1), 'twist_deg': round(twist, 1), 'twist_deg_per_10mm': round(rate, 2), 'min_flatwise_bend_radius_mm': round(float(flat_r), 2),
                         'edgewise_turn_deg_total': round(edge_deg, 2), 'worst_edgewise_turn_at_mm': [round(float(x), 1) for x in edge_at] if edge_at is not None else None,
                         'ok': bool(flat_r >= 2.0 and edge_deg <= 5.0 and rate <= 60)})
        return {'folds': json.loads(o['folds']), 'legs': legs, 'all_legs_ok': all(l['ok'] for l in legs),
                'rule': 'flatwise bend radius >= 2 mm (FFC, ~15 x thickness); edgewise turn <= 5 deg per leg (a direction change in the ribbon plane needs a fold); twist <= 60 deg per 10 mm'}

    report = {'dispute_set': DISPUTE, 'deck_roll_deg': D['deck_roll_deg'], 'cables': [], 'summary': {}}
    n_conn = n_clear = n_cont = n_cont_ok = 0
    worst_clear = []
    cc_all = []
    for o in CABLES:
        pts = sample_cable(o)
        ends = np.array(o['ends'], float)
        r = float(o['wire_radius_mm'])
        need = r + CLEAR
        L = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        conn = []
        for k, (end, aname, cname) in enumerate([(ends[0], o['anchor_a'], o.get('contact_a', '')), (ends[1], o['anchor_b'], o.get('contact_b', ''))]):
            if cname:
                c = contact_check(end, cname)
                c['end'] = 'ab'[k]
                n_cont += 1
                n_cont_ok += c['ok']
                conn.append(c)
            else:
                a = apos(aname)
                off = np.array(o.get('offset_mm', [0, 0, 0]), float)
                dist = min(np.linalg.norm(end - a), np.linalg.norm(end - a - off), np.linalg.norm(end - a + off))
                conn.append({'end': 'ab'[k], 'anchor': aname, 'distance_mm': round(float(dist), 3), 'ok': bool(dist <= 1.0)})
        conn_ok = all(c['ok'] for c in conn)
        n_conn += conn_ok
        if o['kind'] == 'ribbon':
            S_ = np.array(o['strip_samples'], float)
            H_ = np.array(o['strip_halfwidths'], float)
            cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(S_, axis=0), axis=1))])
            points, cums = [], []
            for i in range(len(S_)):
                for f in np.linspace(-1, 1, 9):
                    points.append(S_[i] + H_[i] * f)
                    cums.append(cum[i])
            viol = probe(points, cums, cum[-1], need)
            probe_pts, probe_cums, probe_total = points, cums, cum[-1]
        else:
            cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
            viol = probe(list(pts), list(cum), cum[-1], need)
            probe_pts, probe_cums, probe_total = list(pts), list(cum), cum[-1]
        # cable versus cable: this cable's samples against every other lead's surface (siblings of one flat lead may touch)
        cc = []
        for oo, tree, lo_, hi_ in cable_trees:
            if oo is o or oo['lead'] == o['lead']:
                continue
            best = None
            for p in probe_pts:
                if np.any(p < lo_) or np.any(p > hi_):
                    continue
                loc, nrm, idx, dist = tree.find_nearest(Vector(p * M))
                if loc is None:
                    continue
                dmm = dist / M
                if best is None or dmm < best[0]:
                    best = (dmm, p)
            if best is not None and best[0] < need:
                cc.append({'other': oo.name, 'surface_distance_mm': round(float(best[0]), 3), 'required_mm': round(need, 3), 'at_mm': [round(float(x), 1) for x in best[1]]})
        cc_all.extend([(o.name, c['other'], c['surface_distance_mm']) for c in cc])
        mbr, mat_ = min_bend_radius(pts, where=True)
        rec = {'name': o.name, 'net': o['electrical_net'], 'kind': o['kind'], 'lead': o['lead'], 'length_mm': round(L, 1), 'ends': conn, 'connected': bool(conn_ok),
               'min_bend_radius_mm': round(float(mbr), 2), 'min_bend_at_mm': [round(float(x), 1) for x in mat_] if mat_ is not None else None,
               'bend_radius_ok': bool(mbr >= W['min_bend_radius_factor']['value'] * 2 * r) if o['kind'] != 'ribbon' else None,
               'clearance_required_mm': round(need, 3), 'clearance_violations': viol[:6], 'n_clearance_violations': len(viol), 'cable_vs_cable': cc}
        if o['kind'] == 'ribbon':
            lo, hi = W['nets']['CSI']['length_spec_mm']
            rec['length_mm'] = round(float(o['length_mm']), 1)
            rec['length_in_spec'] = bool(lo <= o['length_mm'] <= hi)
            rec['face_wide_samples'] = len(probe_pts)
            rec['ribbon'] = ribbon_checks(o)
            rec['bend_radius_ok'] = rec['ribbon']['all_legs_ok']
        n_clear += (len(viol) == 0)
        if viol:
            worst_clear.append((o.name, len(viol), viol[0]['part'], viol[0]['distance_mm']))
        report['cables'].append(rec)
    # v3: same-lead penetration (exact polyline distances; touching allowed, penetration > 0.001 mm is a failure)
    same = []
    round_ = [o for o in CABLES if o['kind'] != 'ribbon']
    for i, o in enumerate(round_):
        for oo in round_[i + 1:]:
            if oo['lead'] != o['lead']:
                continue
            dist, pa, pb = seg_min_dist(np.array(o['samples'], float), np.array(oo['samples'], float))
            gap = dist - float(o['wire_radius_mm']) - float(oo['wire_radius_mm'])
            same.append({'lead': str(o['lead']), 'a': o.name, 'b': oo.name, 'centreline_distance_mm': round(dist, 4), 'surface_gap_mm': round(gap, 4),
                         'penetration_mm': round(max(0.0, -gap), 4), 'at_mm': [round(float(x), 2) for x in (pa + pb) / 2], 'ok': bool(gap >= -1e-3)})
    report['same_lead_pairs'] = same
    rib = next((c for c in report['cables'] if c['kind'] == 'ribbon'), None)
    report['summary'] = {'cables': len(CABLES), 'connected': int(n_conn), 'contacts': int(n_cont), 'contacts_on_axis': int(n_cont_ok), 'clear_of_parts': int(n_clear),
                         'cables_with_violations': worst_clear, 'cable_vs_cable_violations': cc_all,
                         'same_lead_pairs': len(same), 'same_lead_penetrations': [(s['a'], s['b'], s['penetration_mm']) for s in same if not s['ok']],
                         'min_same_lead_surface_gap_mm': (min(s['surface_gap_mm'] for s in same) if same else None),
                         'tail_led_marker_mm': [round(D['tail_led_' + a], 4) for a in 'xyz'],
                         'bend_radius_fail': [c['name'] for c in report['cables'] if c['bend_radius_ok'] is False],
                         'ribbon': None if rib is None else {'length_mm': rib['length_mm'], 'in_spec': rib['length_in_spec'], 'folds': len(rib['ribbon']['folds']), 'legs_ok': rib['ribbon']['all_legs_ok'],
                                                             'min_flatwise_radius_mm': min(l['min_flatwise_bend_radius_mm'] for l in rib['ribbon']['legs']),
                                                             'max_edgewise_turn_deg': max(l['edgewise_turn_deg_total'] for l in rib['ribbon']['legs']),
                                                             'max_twist_deg_per_10mm': max(l['twist_deg_per_10mm'] for l in rib['ribbon']['legs'])}}
    print('CHECKS', json.dumps(report['summary']), flush=True)
    for c in report['cables']:
        if not c['connected'] or c['n_clearance_violations'] or c['cable_vs_cable']:
            print('  ', c['name'], 'conn', c['connected'], [e for e in c['ends'] if not e['ok']], 'viol', c['n_clearance_violations'], c['clearance_violations'][:2], 'cc', c['cable_vs_cable'][:2], flush=True)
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
    # v3: surface shells = faces connected through shared edges (a vertex shared by two closed surfaces does not join them);
    # vertex-connected components = the union-find above (v2's "shells"). Both are reported; they differ when two pieces touch at
    # a vertex, as the battery and ESC boxes did in v2 (50 surfaces / 49 components).
    fparent = list(range(len(faces)))

    def ffind(x):
        while fparent[x] != x:
            fparent[x] = fparent[fparent[x]]
            x = fparent[x]
        return x
    edge_faces = collections.defaultdict(list)
    for i, f in enumerate(faces):
        for k in range(3):
            edge_faces[tuple(sorted((int(f[k]), int(f[(k + 1) % 3]))))].append(i)
    for fs in edge_faces.values():
        for i in fs[1:]:
            ra, rb = ffind(fs[0]), ffind(i)
            if ra != rb:
                fparent[ra] = rb
    shells = collections.defaultdict(list)
    for i in range(len(faces)):
        shells[ffind(i)].append(i)
    shell_verts = [set(faces[ix].ravel().tolist()) for ix in shells.values()]
    shared = [{'shells': [i, j], 'shared_vertices': len(a & b)} for i, a in enumerate(shell_verts) for j, b in enumerate(shell_verts) if j > i and a & b]
    shell_vols = [float(np.sum(np.einsum('ij,ij->i', tri[ix, 0], np.cross(tri[ix, 1], tri[ix, 2]))) / 6) for ix in shells.values()]
    vols = [float(np.sum(np.einsum('ij,ij->i', tri[ix, 0], np.cross(tri[ix, 1], tri[ix, 2]))) / 6) for ix in comps.values()]
    lo, hi = vertices.min(0), vertices.max(0)
    centroid = np.zeros(3)
    vtot = 0
    for ix in comps.values():
        v = float(np.sum(np.einsum('ij,ij->i', tri[ix, 0], np.cross(tri[ix, 1], tri[ix, 2]))) / 6)
        c = tri[ix].reshape(-1, 3).mean(0)
        centroid += c * v
        vtot += v
    rep = {'triangles': int(n), 'bytes': len(b), 'nonmanifold_edges': len(bad), 'surface_shells_edge_connected': len(shell_vols), 'vertex_connected_components': len(vols),
           'shells_sharing_a_vertex': shared, 'shells': len(shell_vols),
           'shells_note': 'shells = closed surfaces (edge-connected); vertex_connected_components joins surfaces that share a vertex (v2 reported that number as "shells")',
           'all_volumes_positive': all(v > 0 for v in shell_vols) and all(v > 0 for v in vols), 'min_volume_m3': min(shell_vols), 'bounds_min_m': lo.tolist(), 'bounds_max_m': hi.tolist(),
           'dimensions_m': (hi - lo).tolist(), 'width_matches_params': abs((hi - lo)[1] - D['overall_width'] / 1000) < 1e-4, 'volume_centroid_m': (centroid / vtot).tolist(), 'compound_volume_m3': vtot}
    rep['pass'] = bool(rep['nonmanifold_edges'] == 0 and rep['all_volumes_positive'] and rep['width_matches_params'] and -1e-4 <= lo[2] <= 1e-4 and not shared)
    rep['width_matches_params'] = bool(rep['width_matches_params'])
    print('COLLISION', json.dumps({k: rep[k] for k in ('triangles', 'surface_shells_edge_connected', 'vertex_connected_components', 'shells_sharing_a_vertex', 'nonmanifold_edges', 'all_volumes_positive', 'pass')}), flush=True)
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
    C, Rc = camera_pose()
    eul = euler_of(Rc)
    sim['camera_position_m'] = [round(float(x) / 1000, 6) for x in C]
    sim['camera_pitch_deg'] = round(math.degrees(eul.y), 4) if abs(D['deck_roll_deg']) > 1e-9 else D['camera_pitch_deg']
    sim['camera_pitch_rad'] = math.radians(sim['camera_pitch_deg'])
    sim['camera_roll_deg'] = round(math.degrees(eul.x), 4)
    sim['camera_yaw_deg'] = round(math.degrees(eul.z), 4)
    sim['camera_pose_note'] = 'YAML lens pose (fitted with roll 0) carried rigidly through dimensions.deck_roll_deg about the deck datum; camera_link = x optical, pitch down positive'
    sim['deck_roll_deg'] = D['deck_roll_deg']
    sim['plate_top_centre_z_m'] = round(D['plate_top_z'] / 1000, 6)
    sim['plate_top_left_edge_z_m'] = round(dt((-53.75, 0, 16), 'plate')[2] / 1000, 6)
    sim['plate_top_right_edge_z_m'] = round(dt((53.75, 0, 16), 'plate')[2] / 1000, 6)
    resolved['dimensions'].setdefault('deck_roll_deg', {'value': 0.0, 'sd': 4.0, 'unit': 'deg', 'source': [3, 5, 6], 'method': 'engineering allowance', 'status': 'assumed'})
    resolved['dimensions']['deck_roll_deg']['value'] = D['deck_roll_deg']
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
    sim['tail_led_marker_m'] = [round(D['tail_led_' + a] / 1000, 6) for a in 'xyz']
    sim['tail_led_marker_note'] = 'ESTIMATE (not photographed): LED tip on the back bracket, derived from the placement (dimensions.tail_led_x/y/z are written from it, sd ' + '/'.join(str(P['dimensions']['tail_led_' + a]['sd']) for a in 'xyz') + ' mm); follows the deck roll'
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


def cyclorama(yaw_deg):
    """Seamless backdrop for the stage set (v2): a floor that sweeps up into a curved wall behind the car, so no table edge
    can show at any framing. Replaces the wood table; the HDRI and the three softboxes stay (the earlier hero's lighting)."""
    if 'Studio_table' in bpy.data.objects:
        bpy.data.objects['Studio_table'].hide_render = True
    mat = material('Cyclorama matte', (.50, .515, .53), 0, .9)
    prof = [(s, 0.0) for s in np.linspace(-6.0, 1.0, 6)]
    R = 1.0
    prof += [(1.0 + R * math.sin(t), R * (1 - math.cos(t))) for t in np.linspace(0, math.pi / 2, 12)[1:]]
    prof.append((1.0 + R, 4.0))
    yaw = math.radians(yaw_deg)
    cs, sn = math.cos(yaw), math.sin(yaw)
    vs = []
    for s, z in prof:
        for y in (-6.0, 6.0):
            vs.append((s * cs - y * sn, s * sn + y * cs, z))
    faces = [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(prof) - 1)]
    me = bpy.data.meshes.new('Cyclorama_mesh')
    me.from_pydata(vs, [], faces)
    me.update()
    for p in me.polygons:
        p.use_smooth = True
    o = bpy.data.objects.new('Studio_cyclorama', me)
    STUDIO.objects.link(o)
    o.data.materials.append(mat)
    o['stage_group'] = 'studio'
    return o


def visible_corners(lift_scale=0.0):
    """World-space bound-box corners (m) of every renderable part, optionally at its exploded position."""
    pts = []
    for o in BASE.children_recursive:
        if o.type not in {'MESH', 'CURVE', 'FONT'} or o in list(COLLISION.objects) or o.hide_render or o in CABLES or o.name.startswith('CSI_blue_stiffener'):
            continue                     # parts only: the exploded cables are re-routed between the lifted anchors and stay inside this envelope
        lift = float(o.get('assembly_lift_mm', 10)) * lift_scale * M
        for c in o.bound_box:
            p = o.matrix_world @ Vector(c)
            pts.append((p.x, p.y, p.z + lift))
    return np.array(pts)


def frame_camera(cam, pts, az_deg, el_deg, margin, aspect, lens=50):
    """Place `cam` (lens mm) on the direction (az, el) from the centre of `pts` at the distance where every point fits inside the
    frame with `margin` (fraction) to spare. Returns the target (m)."""
    from bpy_extras.object_utils import world_to_camera_view
    s = bpy.context.scene
    s.render.resolution_x, s.render.resolution_y = aspect
    cam.data.type = 'PERSP'
    cam.data.lens = lens
    cam.data.sensor_fit = 'HORIZONTAL'
    cam.data.shift_x = cam.data.shift_y = 0
    az, el = math.radians(az_deg), math.radians(el_deg)
    d = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    lo, hi = pts.min(0), pts.max(0)
    target = Vector(((lo + hi) / 2).tolist())
    corners = [Vector(p.tolist()) for p in pts]

    def fits(dist):
        cam.location = target + d * dist
        cam.rotation_euler = (target - cam.location).to_track_quat('-Z', 'Y').to_euler()
        bpy.context.view_layer.update()
        for p in corners:
            v = world_to_camera_view(s, cam, p)
            if not (margin <= v.x <= 1 - margin and margin <= v.y <= 1 - margin):
                return False
        return True
    a, b = .15, 6.0
    for _ in range(40):
        m = (a + b) / 2
        if fits(m):
            b = m
        else:
            a = m
    fits(b)
    return target


MOUNT_GUIDES = []        # (object name, mount point mm) filled by stage_renders from the built model


def mount_points():
    """The main mounting points: where each lifted part sits in the assembled car (one dashed guide each)."""
    R = D['wheel_radius']
    WB = D['wheelbase']
    pts = []
    for label, x in [('rear', 0), ('front', WB)]:
        for sy, side in [(1, 'L'), (-1, 'R')]:
            pts.append((f'Tyre_{label[0].upper()}{side}_rubber', (x, sy * D[label + '_track'] / 2, R)))
            tx, tz = x + D['tower_' + label + '_offset'], D['tower_' + label + '_z']
            pts.append((f'Shock_{label}_{side}_blue_body', (tx, sy * D['tower_span'] / 2, tz)))
        pts.append((f'Shock_tower_{label}_crossbar', (x + D['tower_' + label + '_offset'], 0, D['tower_' + label + '_z'] - 4)))
    for name, x, h in [('rear', D['rear_pin_x'], 0), ('front', D['rear_pin_x'] + D['body_pin_pitch'], 2)]:
        pts.append(('PiMount_adapter_exact_STL', (x, 0, D['pin_rear_top_z'] + h)))
    pts.append(('PiMount_plate_exact_STL', dt((0, 0, 12), 'plate')))
    pts.append(('PiMount_front_exact_STL', dt((0, 46, 5.5), 'front')))
    pts.append(('PiMount_back_exact_STL', dt((0, -44, 5.5), 'back')))
    holes = S['plate_pi_holes_xy']
    for hx, hy in holes:
        pts.append(('Raspberry_Pi_4_PCB_85x56_transverse', on_plate(hx, hy, 0)))
    for hx, hy in [holes[0], [holes[1][0], holes[2][1]]]:
        pts.append(('Waveshare_Servo_Driver_HAT_PCB_65x56p5', on_plate(hx, hy, PI['h_pi_top'])))
    pts.append(('Camera_Module_2_nominal_PCB', tuple(camera_pose()[0])))
    pts.append(('Tail_LED_KY016_module_ESTIMATE', dt((0, -70, 4 + 22), 'back')))
    for part in ('motor', 'battery', 'esc', 'servo'):
        nm = {'motor': 'Motor_540_size_can', 'battery': 'LiPo_blue_wrapped_pack', 'esc': 'ESC_case', 'servo': 'Steering_servo'}[part]
        pts.append((nm, (A[part + '_x'], A[part + '_y'], A[part + '_z'] - (A['motor_diameter'] / 2 if part == 'motor' else A[part + '_height'] / 2))))
    return pts


EXPLODED_LABELS = [('Raspberry_Pi_4_PCB_85x56_transverse', 'Raspberry Pi 4B, transverse on three matching plate holes; fourth board corner on an unscrewed spacer (assumed; nominal board)'),
                   ('Waveshare_Servo_Driver_HAT_PCB_65x56p5', 'Servo Driver HAT (PCA9685), 22 mm stacking header (layout nominal)'),
                   ('Camera_Module_2_nominal_PCB', 'camera module behind the upright\'s face (lens pose = CAD aperture + 4 mm)'),
                   ('Tail_LED_KY016_module_ESTIMATE', 'tail RGB LED on the back bracket: ESTIMATE, not photographed'),
                   ('PiMount_front_exact_STL', 'PiMount front upright (user CAD)'), ('PiMount_back_exact_STL', 'PiMount back bracket (user CAD)'),
                   ('PiMount_plate_exact_STL', 'PiMount plate (user CAD): 3 slots, window over the bar'), ('PiMount_adapter_exact_STL', 'PiMount adapter bar on the two body pins (user CAD)'),
                   ('Shock_tower_front_crossbar', 'shock towers'), ('Shock_front_L_blue_body', 'oil shocks (4)'), ('Tyre_FL_rubber', 'pin-spike tyres, swept rims (fitted radius / width)'),
                   ('ESC_case', 'ESC (final type unknown)'), ('Steering_servo', 'steering servo'), ('LiPo_blue_wrapped_pack', '2S LiPo pack, leads out of its rear end (photo)'),
                   ('Motor_540_size_can', 'brushed 540-size motor + heatsink'), ('Chassis_tub_floor', 'WLToys R7 chassis tub (fitted outline)'),
                   ('CSI_white_16mm_ribbon', 'CSI ribbon, routed as a creased FFC (route assumed)')]


def stage_renders(cam):
    """v2 stage set: one auto-framed 50 mm camera for the three stages (front-left three-quarter), a seamless cyclorama, the
    exploded view with every part lifted along +z (assembly_lift_mm x --lift-scale), dashed guides only at the main mounting
    points, label anchors written for the 2D composer; then a hero close-up with its own camera."""
    s = bpy.context.scene
    stage_samples = 16 if opts.quick else (opts.samples or P['render'].get('stage_samples', 160))
    AZ, EL = 38.0, 23.0
    cyclorama(AZ + 180)
    baseline_visibility(True)
    pts = np.concatenate([visible_corners(0.0), visible_corners(opts.lift_scale)])
    res = tuple(P['render'].get('stage_resolution_v2', [1500, 1700]))
    target = frame_camera(cam, pts, AZ, EL, .05, res)
    cam_info = {'lens_mm': 50, 'azimuth_deg': AZ, 'elevation_deg': EL, 'location_m': list(cam.location), 'target_m': list(target), 'resolution': list(res), 'lift_scale': opts.lift_scale}
    (OUT / 'renders' / 'stage_camera.json').write_text(json.dumps(cam_info, indent=1))
    s.cycles.samples = stage_samples
    stages = set(opts.stages.split(','))
    # stage 1: chassis, wheels, suspension, deck parts and the tub internals; no Pi / HAT / camera board / LED / cables
    baseline_visibility(False)
    if '1' in stages:
        render('stage_1_normal.png', *res)
    # stage 2: exploded
    baseline_visibility(True)
    originals = {o.name: o.location.copy() for o in BASE.children_recursive if o.type != 'EMPTY' and o not in list(COLLISION.objects) and o not in CABLES}
    lifts = {}
    for name in originals:
        o = bpy.data.objects[name]
        lifts[name] = float(o.get('assembly_lift_mm', 10)) * opts.lift_scale
        o.location.z += lifts[name] * M
    guide_mat = material('Assembly guide graphite', (.10, .14, .18), 0, .7)
    gv, gf = [], []
    ring = [(math.cos(2 * math.pi * k / 6) * .22, math.sin(2 * math.pi * k / 6) * .22) for k in range(6)]
    n_guides = 0
    for name, mount in mount_points():
        lift = lifts.get(name, 0)
        if lift <= 0:
            continue
        n_guides += 1
        for z in np.arange(0, lift, 7):
            z1 = min(z + 3.5, lift)
            k = len(gv)
            for zz in (z, z1):
                for dx, dy in ring:
                    gv.append((mount[0] + dx, mount[1] + dy, mount[2] + zz))
            gf.append(tuple(k + i for i in range(5, -1, -1)))
            gf.append(tuple(k + 6 + i for i in range(6)))
            for i in range(6):
                gf.append((k + i, k + (i + 1) % 6, k + 6 + (i + 1) % 6, k + 6 + i))
    if gv:
        g = mesh('Dashed_assembly_guides_mounting_points', gv, gf, guide_mat, GUIDES, 'guides', 0)
        g.parent = None
        g.hide_render = False
    build_wiring('exploded')
    for o in CABLES:
        o.hide_render = bool(opts.no_exploded_cables)
    for o in WIRING.objects:
        if o.name.startswith('CSI_blue_stiffener'):
            o.hide_render = bool(opts.no_exploded_cables)
    bpy.context.view_layer.update()
    from bpy_extras.object_utils import world_to_camera_view
    labels = []
    for name, text in EXPLODED_LABELS:
        o = bpy.data.objects.get(name)
        if o is None:
            continue
        if name == 'CSI_white_16mm_ribbon':
            if opts.no_exploded_cables:
                continue
            smp = np.array(o['samples'], float)
            p = Vector((smp[len(smp) // 2] * M).tolist())
        else:
            p = o.matrix_world @ (sum((Vector(c) for c in o.bound_box), Vector()) / 8)
        v = world_to_camera_view(s, cam, p)
        labels.append({'object': name, 'text': text, 'x': v.x * res[0], 'y': (1 - v.y) * res[1], 'depth': v.z})
    (OUT / 'renders' / 'stage_2_exploded.labels.json').write_text(json.dumps({'resolution': list(res), 'guides': n_guides, 'lift_scale': opts.lift_scale, 'labels': labels}, indent=1))
    if '2' in stages:
        render('stage_2_exploded.png', *res)
    for name, pos in originals.items():
        bpy.data.objects[name].location = pos
    for o in GUIDES.objects:
        o.hide_render = True
    build_wiring('assembled')
    baseline_visibility(True)
    if '3' in stages:
        render('stage_3_complete.png', *res)
    # hero close-up: its own, tighter camera on the assembled car
    if 'h' in stages:
        hero_res = (1800, 1350)
        frame_camera(cam, visible_corners(0.0), 33.0, 20.0, .035, hero_res)
        render('hero_complete.png', *hero_res, 16 if opts.quick else (opts.samples or P['render'].get('hero_samples', 192)))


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
