"""Visual-detail layer for build_piracer.py (--detail). Geometry and materials only: no dimension here feeds the params.

Modelled from the photos in ~/Pictures/PiCar (#8-16 bare chassis, #2-7 deck): pin-spike tyres, 5-spoke rims, blue anodised
shocks with coil springs, A-arms and links, finned motor, wrapped battery, ESC with leads, the ribbed black tub.
Scene: Poly Haven CC0 HDRI + wood table texture (assets/, see assets/SOURCES.md), key + rim light, AgX, light DoF.
"""
from __future__ import annotations

import math
import os

import bpy
import mathutils

HERE = os.path.dirname(os.path.abspath(__file__)); ASSETS = os.path.join(HERE, "assets")


# ----------------------------------------------------------------------------- materials (PBR)
def _new(name):
    m = bpy.data.materials.get(name)
    if m: return m, None
    m = bpy.data.materials.new(name); m.use_nodes = True
    return m, m.node_tree.nodes["Principled BSDF"]


def _bump(m, p, kind, scale, strength, detail=2.0, axis=None):
    nt = m.node_tree; n = nt.nodes
    tc = n.new("ShaderNodeTexCoord")
    if kind == "wave":
        t = n.new("ShaderNodeTexWave"); t.inputs["Scale"].default_value = scale; t.wave_type = "BANDS"; t.bands_direction = axis or "Z"
        t.inputs["Distortion"].default_value = 0.3; t.inputs["Detail"].default_value = 1.0
    else:
        t = n.new("ShaderNodeTexNoise"); t.inputs["Scale"].default_value = scale; t.inputs["Detail"].default_value = detail
    nt.links.new(tc.outputs["Object"], t.inputs["Vector"])
    b = n.new("ShaderNodeBump"); b.inputs["Strength"].default_value = strength; b.inputs["Distance"].default_value = 0.2
    nt.links.new(t.outputs["Fac" if kind == "wave" else "Fac"], b.inputs["Height"]); nt.links.new(b.outputs["Normal"], p.inputs["Normal"])


def _set(p, **kw):
    for k, v in kw.items():
        key = {"color": "Base Color", "rough": "Roughness", "metal": "Metallic", "spec": "Specular IOR Level", "coat": "Coat Weight",
               "sss": "Subsurface Weight", "alpha": "Alpha", "ior": "IOR", "emit": "Emission Color", "emit_s": "Emission Strength"}[k]
        if key in p.inputs: p.inputs[key].default_value = v


def materials():
    """Create (or fetch) the PBR materials, overriding the simple ones of the same name. Colours sampled from the photos."""
    M = {}
    m, p = _new("rubber");
    if p: _set(p, color=(0.045, 0.045, 0.047, 1), rough=0.72, spec=0.35); _bump(m, p, "noise", 3.0, 0.25, 3.0)
    M["rubber"] = m
    m, p = _new("rim");
    if p: _set(p, color=(0.55, 0.56, 0.58, 1), rough=0.38, metal=0.85)
    M["rim"] = m
    m, p = _new("chassis_black");
    if p: _set(p, color=(0.018, 0.018, 0.02, 1), rough=0.5, spec=0.45); _bump(m, p, "noise", 8.0, 0.12, 2.0)
    M["chassis_black"] = m
    m, p = _new("plastic_black");
    if p: _set(p, color=(0.015, 0.015, 0.016, 1), rough=0.42, spec=0.5)
    M["plastic_black"] = m
    m, p = _new("anodised_blue");
    if p: _set(p, color=(0.03, 0.28, 0.85, 1), rough=0.28, metal=0.9)
    M["anodised_blue"] = m
    m, p = _new("spring_steel");
    if p: _set(p, color=(0.75, 0.76, 0.78, 1), rough=0.3, metal=1.0)
    M["spring_steel"] = m
    m, p = _new("pla_white");
    if p: _set(p, color=(0.93, 0.93, 0.9, 1), rough=0.42, sss=0.12, spec=0.4); _bump(m, p, "wave", 4.0, 0.3, axis="Z")
    M["pla_white"] = m
    m, p = _new("pcb_green");
    if p: _set(p, color=(0.02, 0.22, 0.09, 1), rough=0.45, spec=0.5, coat=0.3)
    M["pcb_green"] = m
    m, p = _new("steel");
    if p: _set(p, color=(0.82, 0.82, 0.84, 1), rough=0.18, metal=1.0)
    M["steel"] = m
    m, p = _new("motor_silver");
    if p: _set(p, color=(0.7, 0.71, 0.72, 1), rough=0.32, metal=0.95); _bump(m, p, "noise", 20.0, 0.05, 1.0)
    M["motor_silver"] = m
    m, p = _new("lipo_blue");
    if p: _set(p, color=(0.03, 0.1, 0.78, 1), rough=0.3, spec=0.6, coat=0.4)
    M["lipo_blue"] = m
    m, p = _new("power_orange");
    if p: _set(p, color=(0.95, 0.33, 0.03, 1), rough=0.45)
    M["power_orange"] = m
    m, p = _new("power_black");
    if p: _set(p, color=(0.02, 0.02, 0.02, 1), rough=0.45)
    M["power_black"] = m
    m, p = _new("power_red");
    if p: _set(p, color=(0.8, 0.05, 0.03, 1), rough=0.45)
    M["power_red"] = m
    m, p = _new("wire_brown");
    if p: _set(p, color=(0.25, 0.1, 0.03, 1), rough=0.45)
    M["wire_brown"] = m
    m, p = _new("ribbon_white");
    if p: _set(p, color=(0.85, 0.85, 0.8, 1), rough=0.5, sss=0.05)
    M["ribbon_white"] = m
    m, p = _new("heatshrink");
    if p: _set(p, color=(0.9, 0.6, 0.3, 1), rough=0.25, alpha=0.55, ior=1.4)
    M["heatshrink"] = m
    m, p = _new("brass");
    if p: _set(p, color=(0.8, 0.62, 0.25, 1), rough=0.3, metal=1.0)
    M["brass"] = m
    m, p = _new("label_white");
    if p: _set(p, color=(0.8, 0.8, 0.75, 1), rough=0.6)
    M["label_white"] = m
    m, p = _new("led_blue");
    if p: _set(p, color=(0.5, 0.65, 1.0, 1), rough=0.2, alpha=0.7, emit=(0.2, 0.4, 1.0, 1), emit_s=2.0)
    M["led_blue"] = m
    return M


# ----------------------------------------------------------------------------- geometry helpers
def _link(o, coll):
    for c in o.users_collection: c.objects.unlink(o)
    coll.objects.link(o); return o


def _join(objs, name):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs: o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]; bpy.ops.object.join(); o = bpy.context.active_object; o.name = name
    o.data.materials.clear()   # booleans leave an empty slot 0; the caller appends the real material
    return o


def _cyl(c, r, h, axis="z", verts=32, name="c", rot=None):
    rotd = {"z": (0, 0, 0), "y": (math.pi / 2, 0, 0), "x": (0, math.pi / 2, 0)}[axis]
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=h, location=c, rotation=rot or rotd, vertices=verts); o = bpy.context.active_object; o.name = name
    return o


def _box(c, s, name="b", rot=None):
    bpy.ops.mesh.primitive_cube_add(size=1, location=c); o = bpy.context.active_object; o.name = name; o.scale = s
    if rot: o.rotation_euler = rot
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True); return o


def _smooth(o, angle=35):
    try: bpy.ops.object.shade_smooth_by_angle(angle=math.radians(angle))
    except Exception:
        try: bpy.ops.object.shade_auto_smooth(angle=math.radians(angle))
        except Exception: pass


def _bevel(o, w, seg=3):
    b = o.modifiers.new("bevel", "BEVEL"); b.width = w; b.segments = seg; b.limit_method = "ANGLE"; return o


# ----------------------------------------------------------------------------- parts
def tyre(name, c, R, W, M, coll):
    """Pin-spike tyre: smooth carcass + 4 rows of square blocks, rounded shoulders."""
    x, y, z = c; parts = []
    car = _cyl(c, R - 3.6, W, axis="y", verts=64, name=name + "_carcass"); _bevel(car, 4.0, 5)
    bpy.context.view_layer.objects.active = car; bpy.ops.object.modifier_apply(modifier="bevel")
    bore = _cyl(c, R - 5.2, W + 2, axis="y", verts=64, name="bore")   # the tyre is a tube over the rim
    bm = car.modifiers.new("b", "BOOLEAN"); bm.operation = "DIFFERENCE"; bm.object = bore
    bpy.context.view_layer.objects.active = car; bpy.ops.object.modifier_apply(modifier="b"); bpy.data.objects.remove(bore, do_unlink=True)
    _smooth(car, 30); parts.append(car)
    rows = [(-W * 0.36, 0.78), (-W * 0.13, 1.0), (W * 0.13, 1.0), (W * 0.36, 0.78)]
    n_ar = 22; blk = 3.6
    for ri, (dy, sc) in enumerate(rows):
        for k in range(n_ar):
            a = 2 * math.pi * (k + 0.5 * (ri % 2)) / n_ar
            rr = R - 3.6 - 0.2 + (3.6 * sc) / 2 - (0.8 if sc < 1 else 0)
            cc = (x + rr * math.cos(a), y + dy, z + rr * math.sin(a))
            b = _box(cc, (blk * sc, blk * sc, 3.6 * sc), name="blk")
            b.rotation_euler = (0, -a, 0)
            if sc < 1: b.rotation_euler = mathutils.Euler((math.copysign(0.45, dy), -a, 0)).to_matrix().to_euler()
            parts.append(b)
    o = _join(parts, name); o.data.materials.append(M["rubber"]); _link(o, coll); return o


def rim(name, c, R, W, M, coll, outer_sign):
    """5-spoke rim (open spokes read like the photo's oval-window dish), hex hub nut. outer_sign = +1 for the car's left wheels."""
    x, y, z = c; r_rim = R - 4.5; parts = []
    ring = _cyl(c, r_rim, W * 0.82, axis="y", verts=64, name="ring"); parts.append(ring)
    inner = _cyl(c, r_rim - 1.6, W * 0.82 + 1, axis="y", verts=64, name="cut")
    bm = ring.modifiers.new("b", "BOOLEAN"); bm.operation = "DIFFERENCE"; bm.object = inner
    bpy.context.view_layer.objects.active = ring; bpy.ops.object.modifier_apply(modifier="b"); bpy.data.objects.remove(inner, do_unlink=True)
    yf = y + outer_sign * (W * 0.82 / 2 - 1.5)
    hubd = _cyl((x, yf, z), 8.0, 2.2, axis="y", verts=32, name="hubdisc"); parts.append(hubd)
    for k in range(5):
        a = 2 * math.pi * k / 5 + 0.3; rr = (7.0 + r_rim - 1.0) / 2; ln = r_rim - 1.0 - 7.0 + 2.0
        sp = _box((x + rr * math.cos(a), yf, z + rr * math.sin(a)), (ln, 2.2, 6.5), name="spoke"); sp.rotation_euler = (0, -a, 0); parts.append(sp)
    hub = _cyl((x, yf + outer_sign * 1.5, z), 5.5, 5.0, axis="y", verts=24, name="hub"); parts.append(hub)
    o = _join(parts, name); o.data.materials.append(M["rim"]); _smooth(o, 40); _link(o, coll)
    nut = _cyl((x, yf + outer_sign * 4.5, z), 3.4, 3.0, axis="y", verts=6, name=name.replace("rim", "hub_nut")); nut.data.materials.append(M["steel"]); _link(nut, coll)
    return o


def shock(name, top, bot, M, coll):
    """Blue anodised body + cap, steel coil spring, eyelets."""
    top = mathutils.Vector(top); bot = mathutils.Vector(bot); d = top - bot; n = d.length; u = d / n
    q = u.to_track_quat("Z", "Y"); parts_blue = []; e = q.to_euler()
    body = _cyl(bot + u * (n * 0.32), 3.2, n * 0.62, rot=e, verts=24, name="body"); parts_blue.append(body)
    cap = _cyl(top - u * 4.0, 4.6, 8.0, rot=e, verts=24, name="cap"); parts_blue.append(cap)
    low = _cyl(bot + u * 3.0, 4.6, 6.0, rot=e, verts=24, name="low"); parts_blue.append(low)
    eye_t = _cyl(top + u * 1.0, 2.6, 4.0, rot=(q @ mathutils.Euler((math.pi / 2, 0, 0)).to_quaternion()).to_euler(), verts=16, name="eye"); parts_blue.append(eye_t)
    eye_b = _cyl(bot - u * 1.0, 2.6, 4.0, rot=(q @ mathutils.Euler((math.pi / 2, 0, 0)).to_quaternion()).to_euler(), verts=16, name="eye"); parts_blue.append(eye_b)
    o = _join(parts_blue, name); o.data.materials.append(M["anodised_blue"]); _smooth(o); _link(o, coll)
    # spring: a poly helix with bevel
    cu = bpy.data.curves.new(name + "_spring", "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = 0.7; cu.bevel_resolution = 3
    turns = 7; pts_n = turns * 16; sp = cu.splines.new("POLY"); sp.points.add(pts_n - 1)
    r_s = 4.8; z0 = 6.0; z1 = n - 8.0
    for i in range(pts_n):
        t = i / (pts_n - 1); a = 2 * math.pi * turns * t
        local = mathutils.Vector((r_s * math.cos(a), r_s * math.sin(a), z0 + (z1 - z0) * t))
        p = bot + q @ local; sp.points[i].co = (p.x, p.y, p.z, 1.0)
    so = bpy.data.objects.new(name + "_spring", cu); so.data.materials.append(M["spring_steel"]); coll.objects.link(so)
    return o


def a_arm(name, inner_f, inner_r, outer, M, coll, thick=4.0):
    """Lower A-arm: two legs from the inner pivots to the outer hub, with a bridge; plus the hub carrier block."""
    legs = []
    for p in (inner_f, inner_r):
        p = mathutils.Vector(p); o = mathutils.Vector(outer); d = o - p
        b = _box((p + o) / 2, (d.length, 5.0, thick), name="leg"); b.rotation_euler = (0, 0, math.atan2(d.y, d.x)); legs.append(b)
    mid = (mathutils.Vector(inner_f) + mathutils.Vector(inner_r)) / 2; o = mathutils.Vector(outer)
    br = _box(((mid + o) / 2 + mathutils.Vector((0, 0, 0))), (abs(inner_f[0] - inner_r[0]) * 0.5, 5.0, thick), name="bridge"); legs.append(br)
    car = _box((o.x, o.y, o.z + 8), (12.0, 7.0, 22.0), name="carrier"); legs.append(car)
    j = _join(legs, name); j.data.materials.append(M["chassis_black"]); _bevel(j, 0.8, 2); _link(j, coll); return j


def rod(name, a, b, r, M, coll, mat="chassis_black"):
    a = mathutils.Vector(a); b = mathutils.Vector(b); d = b - a
    o = _cyl((a + b) / 2, r, d.length, rot=d.to_track_quat("Z", "Y").to_euler(), verts=12, name=name); o.data.materials.append(M[mat]); _link(o, coll); return o


def screw(name, c, M, coll, r=1.8, axis="z"):
    o = _cyl(c, r, 1.2, axis=axis, verts=16, name=name); o.data.materials.append(M["steel"]); _bevel(o, 0.4, 2); _link(o, coll); return o


def motor(name, c, M, coll):
    """540-size can along x, silver, with a 24-fin blue heatsink sleeve on the rear half, end-bell slots, pinion."""
    x, y, z = c
    can = _cyl(c, 12.0, 46.0, axis="x", verts=48, name=name); can.data.materials.append(M["motor_silver"]); _smooth(can); _link(can, coll)
    cap = _cyl((x + 24, y, z), 11.5, 2.5, axis="x", verts=48, name=name + "_endbell"); cap.data.materials.append(M["motor_silver"]); _link(cap, coll)
    pin = _cyl((x + 27.5, y, z), 4.5, 5.0, axis="x", verts=20, name=name + "_pinion"); pin.data.materials.append(M["brass"]); _link(pin, coll)
    fins = []
    sleeve = _cyl((x - 10, y, z), 13.0, 22.0, axis="x", verts=48, name="sleeve"); fins.append(sleeve)
    for k in range(26):
        a = 2 * math.pi * k / 26
        f = _box((x - 10, y + 15.0 * math.cos(a), z + 15.0 * math.sin(a)), (22.0, 0.9, 5.0), name="fin"); f.rotation_euler = (a, 0, 0); fins.append(f)
    hs = _join(fins, name + "_heatsink"); hs.data.materials.append(M["anodised_blue"]); _link(hs, coll)
    return can


def battery(name, c, M, coll):
    x, y, z = c
    b = _box(c, (48.0, 24.0, 18.0), name=name); _bevel(b, 3.0, 4); b.data.materials.append(M["lipo_blue"]); _smooth(b); _link(b, coll)
    cage = []
    for dx in (-16, 0, 16):
        cage.append(_box((x + dx, y, z + 9.5), (3.0, 26.0, 2.0), name="bar"))
    for dy in (-12.5, 12.5):
        cage.append(_box((x, y + dy, z + 2), (50.0, 2.0, 20.0), name="wall"))
    cg = _join(cage, name + "_cage"); cg.data.materials.append(M["chassis_black"]); _link(cg, coll)
    return b


def esc(name, c, M, coll):
    x, y, z = c
    b = _box(c, (28.0, 30.0, 14.0), name=name); _bevel(b, 1.5, 3); b.data.materials.append(M["plastic_black"]); _link(b, coll)
    lab = _box((x, y - 2, z + 7.1), (20.0, 20.0, 0.3), name=name + "_label"); lab.data.materials.append(M["label_white"]); _link(lab, coll)
    for k, dy in enumerate((-6, 0, 6)):   # heat-shrunk bullet connectors on the motor side
        h = _cyl((x - 20, y + dy, z + 4), 2.4, 16.0, axis="x", verts=16, name=f"{name}_shrink{k}"); h.data.materials.append(M["heatshrink"]); _link(h, coll)
    return b


def tub(name, P, M, coll):
    """Black tub: floor, side walls with a lip, centre spine, cross ribs, screw bosses with chrome screws."""
    x0, x1 = P["chassis_x_rear"], P["chassis_x_front"]; w = P["tub_width"]; h = P["tub_height"]; gc = P["ground_clearance"]
    L = x1 - x0; xc = (x0 + x1) / 2; parts = []
    parts.append(_box((xc, 0, gc + 1.5), (L, w, 3.0), name="floor"))
    for s in (1, -1):
        parts.append(_box((xc, s * (w / 2 - 1.5), gc + h / 2), (L, 3.0, h), name="wall"))
        parts.append(_box((xc, s * (w / 2 - 4), gc + h - 1), (L, 8.0, 2.0), name="lip"))
    parts.append(_box((xc, 0, gc + 3 + 6), (L * 0.9, 6.0, 12.0), name="spine"))
    for xr in (x0 + 0.25 * L, x0 + 0.5 * L, x0 + 0.75 * L):
        parts.append(_box((xr, 0, gc + 3 + 3), (4.0, w - 6, 6.0), name="rib"))
    o = _join(parts, name); o.data.materials.append(M["chassis_black"]); _bevel(o, 0.6, 2); _link(o, coll)
    for xr in (x0 + 0.2 * L, x0 + 0.5 * L, x0 + 0.8 * L):
        for s in (1, -1):
            screw(f"{name}_screw_{xr:.0f}_{s}", (xr, s * (w / 2 - 4), gc + h + 0.1), M, coll)
    return o


def ribbon(name, pts, M, coll, width=16.0):
    """Flat CSI ribbon through the points (a curve extruded sideways, kept horizontal)."""
    cu = bpy.data.curves.new(name, "CURVE"); cu.dimensions = "3D"; cu.extrude = width / 2; cu.bevel_depth = 0.12; cu.twist_mode = "Z_UP"
    sp = cu.splines.new("NURBS"); sp.points.add(len(pts) - 1)
    for p, xyz in zip(sp.points, pts): p.co = (*xyz, 1.0)
    sp.use_endpoint_u = True; sp.order_u = min(4, len(pts))
    o = bpy.data.objects.new(name, cu); o.data.materials.append(M["ribbon_white"]); coll.objects.link(o); o["ends"] = [list(pts[0]), list(pts[-1])]
    return o


def wire(name, pts, r, M, coll, mat, offset=(0, 0, 0)):
    cu = bpy.data.curves.new(name, "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = r; cu.bevel_resolution = 4
    sp = cu.splines.new("NURBS"); sp.points.add(len(pts) - 1)
    for p, xyz in zip(sp.points, pts): p.co = (xyz[0] + offset[0], xyz[1] + offset[1], xyz[2] + offset[2], 1.0)
    sp.use_endpoint_u = True; sp.order_u = min(4, len(pts))
    o = bpy.data.objects.new(name, cu); o.data.materials.append(M[mat]); coll.objects.link(o); o["ends"] = [list(pts[0]), list(pts[-1])]
    return o


# ----------------------------------------------------------------------------- scene
def scene(sc, samples):
    """HDRI world, wood table, key + rim light, AgX, Cycles CPU + OIDN."""
    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True; sc.cycles.adaptive_threshold = 0.015; sc.cycles.use_denoising = True
    try: sc.cycles.denoiser = "OPENIMAGEDENOISE"; sc.cycles.denoising_use_gpu = False
    except Exception: pass
    sc.cycles.max_bounces = 8; sc.cycles.transparent_max_bounces = 12; sc.cycles.caustics_reflective = False; sc.cycles.caustics_refractive = False
    try: sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Base Contrast"
    except Exception: pass
    sc.view_settings.exposure = 0.35
    w = bpy.data.worlds.new("hdri"); sc.world = w; w.use_nodes = True; nt = w.node_tree; n = nt.nodes
    bg = n["Background"]; env = n.new("ShaderNodeTexEnvironment"); hdr = os.path.join(ASSETS, "studio_small_09_2k.hdr")
    if os.path.exists(hdr):
        env.image = bpy.data.images.load(hdr); nt.links.new(env.outputs["Color"], bg.inputs["Color"]); bg.inputs["Strength"].default_value = 0.9
        mp = n.new("ShaderNodeMapping"); tc = n.new("ShaderNodeTexCoord"); mp.inputs["Rotation"].default_value = (0, 0, math.radians(140))
        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"]); nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    else:
        bg.inputs[0].default_value = (0.6, 0.6, 0.62, 1); bg.inputs[1].default_value = 0.8
    for o in [o for o in bpy.data.objects if o.type == "LIGHT"]: bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.object.light_add(type="AREA", location=(300, -350, 520)); k = bpy.context.object; k.name = "key"; k.data.energy = 320000; k.data.size = 400
    k.rotation_euler = (mathutils.Vector((80, 0, 40)) - k.location).to_track_quat("-Z", "Y").to_euler(); k.data.color = (1.0, 0.95, 0.88)
    bpy.ops.object.light_add(type="AREA", location=(-350, 300, 300)); r = bpy.context.object; r.name = "rim"; r.data.energy = 90000; r.data.size = 250
    r.rotation_euler = (mathutils.Vector((80, 0, 60)) - r.location).to_track_quat("-Z", "Y").to_euler(); r.data.color = (0.85, 0.9, 1.0)
    sc.render.film_transparent = False


def table(coll, M):
    bpy.ops.mesh.primitive_plane_add(size=1600, location=(80, 0, -0.05)); g = bpy.context.active_object; g.name = "table"
    m = bpy.data.materials.new("wood"); m.use_nodes = True; nt = m.node_tree; n = nt.nodes; p = n["Principled BSDF"]
    tc = n.new("ShaderNodeTexCoord"); mp = n.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (1 / 1200.0, 1 / 1200.0, 1.0)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    def img(fname, cs="sRGB"):
        f = os.path.join(ASSETS, fname)
        if not os.path.exists(f): return None
        t = n.new("ShaderNodeTexImage"); t.image = bpy.data.images.load(f); t.image.colorspace_settings.name = cs; t.projection = "FLAT"
        nt.links.new(mp.outputs["Vector"], t.inputs["Vector"]); return t
    d = img("wood_table_001_diff_2k.jpg")
    if d:
        hsv = n.new("ShaderNodeHueSaturation"); hsv.inputs["Value"].default_value = 0.55; hsv.inputs["Saturation"].default_value = 1.1   # the photos' table is darker
        nt.links.new(d.outputs["Color"], hsv.inputs["Color"]); nt.links.new(hsv.outputs["Color"], p.inputs["Base Color"])
    else: p.inputs["Base Color"].default_value = (0.12, 0.07, 0.04, 1)
    r = img("wood_table_001_rough_2k.jpg", "Non-Color")
    if r: nt.links.new(r.outputs["Color"], p.inputs["Roughness"])
    else: p.inputs["Roughness"].default_value = 0.45
    nm = img("wood_table_001_nor_gl_2k.jpg", "Non-Color")
    if nm:
        nmap = n.new("ShaderNodeNormalMap"); nmap.inputs["Strength"].default_value = 0.6; nt.links.new(nm.outputs["Color"], nmap.inputs["Color"]); nt.links.new(nmap.outputs["Normal"], p.inputs["Normal"])
    p.inputs["Coat Weight"].default_value = 0.25; p.inputs["Coat Roughness"].default_value = 0.25
    g.data.materials.append(m); _link(g, coll); return g


def dof(cam, target, fstop=9.0):
    cam.data.dof.use_dof = True; cam.data.dof.focus_distance = (mathutils.Vector(target) - cam.location).length; cam.data.dof.aperture_fstop = fstop
    cam.data.sensor_width = 36.0
