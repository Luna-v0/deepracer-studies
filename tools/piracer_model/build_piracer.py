"""Parametric Blender model of the user's PiRacer (WLToys R7 buggy chassis + PiMount deck + Pi 4 stack).

Run headless, CPU only (Cycles on CPU; no GPU is touched):
    blender -b -P build_piracer.py -- [--out DIR] [--params piracer_params.yaml] [--no-render] [--assembly] [--overlay] [--samples N]

Frames (all mm inside Blender, scene unit scale 0.001 so exports are in metres):
  * base_link / car frame: x forward, y left, z up, origin = rear-axle centre projected on the ground (genesis URDF convention:
    base_link -> chassis offset is a pure z translation, wheels at x=0 rear / x=L front).
  * The deck CAD (adapter bar frame: x right, y forward, z up) is placed by the deck_* parameters.
Every dimension is a named parameter read from piracer_params.yaml (value only); the yaml carries uncertainty + source.
Two collections: "piracer_dim" (the dimensional model that feeds the sim params) and, with --assembly, "piracer_assembly"
(the completed car with electronics and routed cables; illustrative only, see the report's legend).
--overlay renders the dimensional model from the photo camera poses in out/poses.yaml (bar frame) and out/fit_top.yaml
(car frame) with a transparent film; measure/postprocess.py composites them over the photos.
"""
from __future__ import annotations

import json
import math
import os
import sys

import bpy
import mathutils

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import detail as DT   # visual-detail layer (--detail); never feeds the params

DETAIL = False

HERE = os.path.dirname(os.path.abspath(__file__))
DRAWINGS = os.path.expanduser("~/.SecretProjects/physical-pi-car/drawings")
RPI_STL = os.path.expanduser("~/.cache/claude-agent-scratch/manager-scratchpad-2026-10-16-to-18/pimount/rpi4.stl")
PHOTO_W, PHOTO_H = 6936, 9248   # EXIF-transposed photo size; overlays render at 1/4


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {"out": os.path.join(HERE, "out"), "params": os.path.join(HERE, "piracer_params.yaml"), "render": True,
           "assembly": False, "overlay": False, "stages": False, "detail": False, "hero": False, "samples": 48}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--out": out["out"] = argv[i + 1]; i += 1
        elif a == "--params": out["params"] = argv[i + 1]; i += 1
        elif a == "--samples": out["samples"] = int(argv[i + 1]); i += 1
        elif a == "--no-render": out["render"] = False
        elif a == "--assembly": out["assembly"] = True
        elif a == "--overlay": out["overlay"] = True
        elif a == "--stages": out["stages"] = True
        elif a == "--detail": out["detail"] = True
        elif a == "--hero": out["hero"] = True
        i += 1
    return out


def load_params(path):
    """Flat dict name -> value from the params yaml (each entry is {value, sd, source, method} or a bare number)."""
    import yaml
    raw = yaml.safe_load(open(path))
    flat = {}
    for section in ("car", "deck", "camera", "electronics", "markers"):
        for k, v in raw.get(section, {}).items():
            flat[k] = v["value"] if isinstance(v, dict) else v
    return flat


# ----------------------------------------------------------------------------- helpers
def mat(name, rgb, rough=0.5, metal=0.0, alpha=1.0):
    m = bpy.data.materials.get(name)
    if m: return m
    m = bpy.data.materials.new(name); m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*rgb, 1); p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    if alpha < 1:
        p.inputs["Alpha"].default_value = alpha
    return m


def set_alpha(name, alpha):
    m = bpy.data.materials.get(name)
    if m: m.node_tree.nodes["Principled BSDF"].inputs["Alpha"].default_value = alpha


def link(obj, coll):
    for c in obj.users_collection: c.objects.unlink(obj)
    coll.objects.link(obj); return obj


def box(name, centre, size, m, coll, rot=None):
    bpy.ops.mesh.primitive_cube_add(size=1, location=centre); o = bpy.context.active_object
    o.name = name; o.scale = size
    if rot: o.rotation_euler = rot
    o.data.materials.append(m); return link(o, coll)


def cyl(name, centre, r, h, m, coll, axis="z", verts=32):
    rot = {"z": (0, 0, 0), "y": (math.pi / 2, 0, 0), "x": (0, math.pi / 2, 0)}[axis]
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=h, location=centre, rotation=rot, vertices=verts)
    o = bpy.context.active_object; o.name = name; o.data.materials.append(m); return link(o, coll)


def torus_tyre(name, centre, R, W, m, coll):
    """Tyre as a cylinder with rounded shoulders: cylinder + bevel modifier."""
    o = cyl(name, centre, R, W, m, coll, axis="y", verts=48)
    b = o.modifiers.new("bevel", "BEVEL"); b.width = min(W * 0.3, R * 0.25); b.segments = 4; b.limit_method = "ANGLE"
    return o


def import_stl(path, name, m, coll, loc=(0, 0, 0), rot=(0, 0, 0), decimate=None):
    try: bpy.ops.wm.stl_import(filepath=path)
    except Exception: bpy.ops.import_mesh.stl(filepath=path)
    o = bpy.context.selected_objects[0]; o.name = name; o.location = loc; o.rotation_euler = rot
    o.data.materials.append(m)
    if decimate:
        d = o.modifiers.new("dec", "DECIMATE"); d.ratio = decimate
        bpy.context.view_layer.objects.active = o; bpy.ops.object.modifier_apply(modifier="dec")
    return link(o, coll)


def empty(name, loc, coll, rot=(0, 0, 0), size=8):
    e = bpy.data.objects.new(name, None); e.empty_display_type = "ARROWS"; e.empty_display_size = size
    e.location = loc; e.rotation_euler = rot; coll.objects.link(e); return e


def bar_to_car(P, p_bar):
    """Adapter-bar frame (x right, y forward, z up) -> car frame, through the fitted deck offset/pitch."""
    xb, yb, zb = p_bar; cp, sp = math.cos(P["deck_pitch"]), math.sin(P["deck_pitch"])
    return (P["deck_dx"] + yb * cp + zb * sp, P["deck_dy"] - xb, P["deck_dz"] - yb * sp + zb * cp)


# ----------------------------------------------------------------------------- dimensional model
def build_dim(P, coll):
    L, Tf, Tr, R, W = P["wheelbase"], P["track_front"], P["track_rear"], P["wheel_radius"], P["tyre_width"]
    rubber = mat("rubber", (0.03, 0.03, 0.03), 0.9); rim = mat("rim", (0.55, 0.55, 0.58), 0.35, 0.9)
    black = mat("chassis_black", (0.05, 0.05, 0.06), 0.6); blue = mat("anodised_blue", (0.1, 0.35, 0.85), 0.3, 0.8)
    pla = mat("pla_white", (0.92, 0.92, 0.9), 0.55); steel = mat("steel", (0.7, 0.7, 0.72), 0.3, 1.0)
    M = DT.materials() if DETAIL else None
    empty("base_link", (0, 0, 0), coll, size=20)
    for name, x, t in (("rear_left", 0, Tr / 2), ("rear_right", 0, -Tr / 2), ("front_left", L, Tf / 2), ("front_right", L, -Tf / 2)):
        c = (x, t, R)
        empty(f"{name}_wheel_joint", c, coll, size=10)
        s = 1 if t > 0 else -1
        if DETAIL:
            DT.tyre(f"{name}_tyre", c, R, W, M, coll); DT.rim(f"{name}_rim", c, R, W, M, coll, s)
        else:
            torus_tyre(f"{name}_tyre", c, R, W, rubber, coll)
            cyl(f"{name}_rim", c, R * 0.62, W * 0.9, rim, coll, axis="y")
            cyl(f"{name}_hub_nut", (x, t + s * W / 2, R), 3.5, 3, steel, coll, axis="y", verts=6)
    for nm, s in (("left", 1), ("right", -1)):
        empty(f"{nm}_steering_hinge", (L, s * (Tf / 2 - P.get("hinge_inset", 12.0)), R), coll, size=8)
    # chassis tub (simplified box) + bulkheads, shock towers, arms, shocks, axles
    cx = P["chassis_x_rear"]; cl = P["chassis_x_front"] - cx
    if DETAIL: DT.tub("chassis_tub", P, M, coll)
    else: box("chassis_tub", (cx + cl / 2, 0, P["ground_clearance"] + P["tub_height"] / 2), (cl, P["tub_width"], P["tub_height"]), black, coll)
    for x, nm in ((0, "rear"), (L, "front")):
        if DETAIL:
            box(f"{nm}_bulkhead", (x, 0, P["ground_clearance"] + 12), (12, P["tub_width"] * 0.55, 24), black, coll)
            tower = box(f"{nm}_shock_tower", (x + (8 if nm == "front" else -8), 0, P["tower_top_z"] - 9), (3, 54, 18), black, coll); DT._bevel(tower, 1.0, 2)
            box(f"{nm}_tower_brace", (x + (4 if nm == "front" else -4), 0, P["tower_top_z"] - 21), (10, 30, 8), black, coll)
        else:
            box(f"{nm}_bulkhead", (x, 0, P["ground_clearance"] + 18), (14, P["tub_width"] * 0.8, 36), black, coll)
            box(f"{nm}_shock_tower", (x + (8 if nm == "front" else -8), 0, P["tower_top_z"] - 12), (4, 62, 24), black, coll)
        for s in (1, -1):
            side = "left" if s > 0 else "right"
            t = Tf if nm == "front" else Tr
            top = mathutils.Vector((x + (8 if nm == "front" else -8), s * 24, P["tower_top_z"]))
            bot = mathutils.Vector((x, s * (P["tub_width"] / 2 + 28), R - 4))
            if DETAIL:
                hub = (x, s * (t / 2 - W / 2 - 5), R)
                DT.a_arm(f"{nm}_{side}_lower_arm", (x + 12, s * (P["tub_width"] / 2 - 2), R - 6), (x - 12, s * (P["tub_width"] / 2 - 2), R - 6), (hub[0], hub[1], R - 6), M, coll)
                DT.rod(f"{nm}_{side}_upper_link", (x + (6 if nm == "front" else -6), s * (P["tub_width"] / 2 + 2), R + 16), (hub[0] + (4 if nm == "front" else -4), hub[1], R + 12), 1.6, M, coll)
                DT.rod(f"{nm}_{side}_axle", (x, s * (P["tub_width"] / 2 - 6), R), (x, hub[1] - s * 2, R), 1.8, M, coll, mat="steel")
                if nm == "front":
                    DT.rod(f"{nm}_{side}_steering_link", (x - 14, s * 12, R + 6), (x - 8, hub[1] - s * 3, R + 4), 1.5, M, coll)
                DT.shock(f"{nm}_{side}_shock", top, bot, M, coll)
            else:
                box(f"{nm}_{side}_lower_arm", (x, s * (P["tub_width"] / 2 + 18), R - 8), (16, 36, 5), black, coll)
                mid = (top + bot) / 2; d = top - bot
                o = cyl(f"{nm}_{side}_shock", mid, 4.5, d.length, blue, coll)
                o.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
                cyl(f"{nm}_{side}_axle", (x, s * t / 4, R), 2.5, t / 2 - W, steel, coll, axis="y")
    # body pins (the adapter bar's sockets drop over them): rear pin at the bar origin, front pin at bar y = 125.8
    for nm, yb, h in (("rear_body_pin", 0.0, 13.0), ("front_body_pin", 125.8, 15.0)):
        base = bar_to_car(P, (0, yb, 0)); base = (base[0], base[1], base[2] - h)
        cyl(nm, (base[0], base[1], base[2] + h / 2), 2.0, h, black, coll)
    for s in (1, -1):   # the two tall body posts standing on the rear shock tower (seen behind the Back bracket in #2, #5, #9)
        cyl(f"rear_post_{'left' if s > 0 else 'right'}", (-18, s * 9, P["tower_top_z"] + 22), 2.5, 44, black, coll)
    # the deck from the user's CAD, in the bar frame placed by the fitted offset
    deck = bpy.data.objects.new("deck_bar_frame", None); deck.empty_display_type = "ARROWS"; deck.empty_display_size = 15
    coll.objects.link(deck); deck.location = bar_to_car(P, (0, 0, 0))
    q = mathutils.Euler((0, -P["deck_pitch"], 0)).to_quaternion() @ mathutils.Euler((0, 0, -math.pi / 2)).to_quaternion()
    deck.rotation_euler = q.to_euler()
    parts = [("deck_adapter_bar", "PiMount-Adapter-R7buggy-v2.stl", (0, 0, 0)), ("deck_plate", "PiMount v1.3-Plate-NoLegs.stl", (0, 62.9, -8)),
             ("deck_front_upright", "PiMount v1.3-Front.stl", (0, 62.9, 4)), ("deck_back_bracket", "PiMount v1.3-Back.stl", (0, 62.9, 4))]
    for nm, f, loc in parts:
        o = import_stl(os.path.join(DRAWINGS, f), nm, pla, coll, loc=loc); o.parent = deck
    # camera: lens centre on the upright's front face; camera_link axes (ROS): x optical, y left, z up; pitch nose-down +
    lens_bar = (0.0, P["lens_y_bar"], P["lens_z_bar"])
    cam = empty("camera_link", bar_to_car(P, lens_bar), coll, size=12)
    cam.rotation_euler = (0, math.radians(P["camera_pitch_deg"]), 0)
    cyl("camera_lens", bar_to_car(P, (0.0, P["lens_y_bar"] + 1.5, P["lens_z_bar"])), 4.0, 5.0, black, coll, axis="x")
    camb = box("camera_board", bar_to_car(P, (0, P["lens_y_bar"] - 3.5, P["lens_z_bar"] + 1)), (1.0, 25.0, 24.0), mat("pcb_green", (0.05, 0.4, 0.18), 0.45), coll)
    camb.rotation_euler = (0, math.radians(P["camera_pitch_deg"]), 0)
    led = bar_to_car(P, (0, -18.6 - 3, 30 - 10))   # tail LED marker: position ESTIMATED (no photo of it mounted)
    o = cyl("tail_led_marker", led, 2.5, 6, mat("led_blue", (0.2, 0.4, 1.0), 0.2), coll, axis="x")
    o["flag"] = "position ESTIMATED (no photo of the LED mounted)"
    return deck


# ----------------------------------------------------------------------------- Pi 4 + HAT stack (10-17 placement)
def build_pi_stack(P, deck, coll, with_rpi=True):
    PLATE_TOP = 8.0; STAND = 11.0; PI_Z = PLATE_TOP + STAND
    green = mat("pcb_green", (0.05, 0.4, 0.18), 0.45); brass = mat("brass", (0.75, 0.6, 0.25), 0.3, 0.9)
    blk = mat("plastic_black", (0.05, 0.05, 0.05), 0.6); hs = mat("heatsink", (0.65, 0.67, 0.7), 0.35, 0.8)
    objs = []
    if with_rpi and os.path.exists(RPI_STL):
        pi = import_stl(RPI_STL, "rpi4", green, coll, loc=(-3.9, 20.6 + 62.9, PI_Z), decimate=0.15)
    else:
        pi = box("rpi4", (-3.9 + 29.5 - 3.5, 62.9 + 20.6 + 2, PI_Z + 0.8), (85, 56, 1.6), green, coll)
    objs.append(pi)
    for i, (x, y) in enumerate([(-42.9, -3.9), (15.15, -3.9), (-42.9, 45.1)]):
        objs.append(cyl(f"standoff_{i}", (x, y + 62.9, PLATE_TOP + STAND / 2), 2.5, STAND, brass, coll))
    objs.append(cyl("spacer_opt", (15.15, 45.1 + 62.9, 11 + (PI_Z - 11) / 2), 2.5, PI_Z - 11, mat("spacer", (0.6, 0.6, 0.6)), coll))
    objs.append(box("heatsink_fan", (-12 - 3.9, -2 + 83.5, PI_Z + 1.4 + 5.5), (42, 40, 11), hs, coll))
    hz = PI_Z + 1.4 + 20
    objs.append(box("servo_hat", (-42.5 + 32.5 - 3.9, 83.5, hz + 0.8), (65, 56.5, 1.6), green, coll))
    objs.append(box("header_stack", (-12.5 - 3.9, 24.5 + 83.5, PI_Z + 1.4 + 10.5), (51, 5, 19.5), blk, coll))
    objs.append(box("hat_servo_pins", (-12 - 3.9, -18 + 83.5, hz + 1.6 + 4.2), (41, 8, 8.5), blk, coll))
    objs.append(box("hat_pca9685", (5 - 3.9, 4 + 83.5, hz + 1.6 + 0.8), (9, 9, 1.5), blk, coll))
    objs.append(box("hat_vin_terminal", (-36 - 3.9, -5 + 83.5, hz + 1.6 + 5), (8, 10, 10), mat("terminal_blue", (0.1, 0.35, 0.75)), coll))
    for o in objs: o.parent = deck
    return {"hat_z_bar": hz + 1.6, "pi_z_bar": PI_Z}


# ----------------------------------------------------------------------------- completed assembly (illustrative)
def bezier_tube(name, pts, radius, m, coll):
    cu = bpy.data.curves.new(name, "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = radius; cu.bevel_resolution = 4
    sp = cu.splines.new("NURBS"); sp.points.add(len(pts) - 1)
    for p, xyz in zip(sp.points, pts): p.co = (*xyz, 1.0)
    sp.use_endpoint_u = True; sp.order_u = min(4, len(pts))
    o = bpy.data.objects.new(name, cu); o.data.materials.append(m); coll.objects.link(o)
    o["ends"] = [list(pts[0]), list(pts[-1])]
    return o


def build_assembly(P, deck, coll, stack):
    """Electronics and cabling on top of the dimensional model. Positions are illustrative (see legend in the report)."""
    silver = mat("motor_silver", (0.75, 0.75, 0.78), 0.3, 0.9); blue = mat("anodised_blue", (0.1, 0.35, 0.85), 0.3, 0.8)
    lipo = mat("lipo_blue", (0.1, 0.2, 0.9), 0.4); blk = mat("plastic_black", (0.05, 0.05, 0.05), 0.6)
    white = mat("servo_white", (0.9, 0.9, 0.88), 0.5); steel = mat("steel", (0.7, 0.7, 0.72), 0.3, 1.0)
    floor = P["ground_clearance"] + 2
    M = DT.materials() if DETAIL else None
    # from the bare-chassis photos (#9 nadir, #14-16 close-ups): motor on the car's RIGHT with the heatsink at its rear end,
    # battery on the LEFT beside it, ESC box ahead of the battery (left), steering servo ahead on the right
    if DETAIL:
        DT.motor("motor_380_brushed", (P["motor_x"], -21, floor + 12), M, coll)
        DT.battery("battery_7v4_lipo", (P["battery_x"], 24, floor + 9), M, coll)
        DT.esc("esc_receiver_box", (P["esc_x"], 18, floor + 8), M, coll)
        sv = box("steering_servo", (P["servo_x"], -34, floor + 9), (23, 12, 18), blk, coll); DT._bevel(sv, 1.0, 2)
        cyl("servo_horn", (P["servo_x"] - 6, -44, floor + 14), 6, 2, white, coll, axis="y")
    else:
        cyl("motor_380_brushed", (P["motor_x"], -21, floor + 12), 12.0, 46, silver, coll, axis="x")
        cyl("motor_heatsink", (P["motor_x"] - 12, -21, floor + 12), 15.0, 20, blue, coll, axis="x")
        box("battery_7v4_lipo", (P["battery_x"], 24, floor + 9), (48, 24, 18), lipo, coll)
        box("esc_receiver_box", (P["esc_x"], 18, floor + 8), (28, 30, 14), blk, coll)
        box("steering_servo", (P["servo_x"], -34, floor + 9), (23, 12, 18), blk, coll)
        cyl("servo_horn", (P["servo_x"] - 6, -44, floor + 14), 6, 2, white, coll, axis="y")
    led = bar_to_car(P, (0, -18.6 - 3, 20)); cyl("tail_led_holder", led, 4.5, 4, blk, coll, axis="x")
    hat_z = stack["hat_z_bar"]; pi_z = stack["pi_z_bar"]
    cam_board = bar_to_car(P, (0, P["lens_y_bar"] - 4, P["lens_z_bar"] - 10))
    pi_csi = bar_to_car(P, (10, 62.9 + 30, pi_z + 2))
    mid1 = bar_to_car(P, (0, 180, 40)); mid2 = bar_to_car(P, (6, 130, 24))
    hat_ch = {ch: bar_to_car(P, (-20 + 4 * ch, 83.5 - 18, hat_z + 9)) for ch in range(6)}
    slot_l = bar_to_car(P, (-42.5, 85.4, 8)); slot_bl = bar_to_car(P, (-35, 34, 8))
    srv = (P["servo_x"] + 12, -34, floor + 14); esc = (P["esc_x"], 18, floor + 16); bat = (P["battery_x"] + 24, 24, floor + 12)
    vin = bar_to_car(P, (-36 - 3.9, -5 + 83.5, hat_z + 8))
    csi = [cam_board, mid1, mid2, pi_csi]
    servo_pts = [srv, (srv[0] - 10, -30, floor + 36), slot_bl, (slot_bl[0], slot_bl[1], slot_bl[2] + 30), hat_ch[1]]
    escsig_pts = [esc, (esc[0], 30, floor + 36), slot_l, (slot_l[0], slot_l[1], slot_l[2] + 30), hat_ch[0]]
    batmain_pts = [bat, (bat[0] + 10, 26, floor + 24), (esc[0] - 14, 20, floor + 16)]
    balance_pts = [bat, (bat[0] + 6, 30, floor + 40), (vin[0], vin[1] + 16, vin[2] - 16), vin]
    motor_pts = [(esc[0] - 14, 10, floor + 18), (P["motor_x"] + 30, -6, floor + 26), (P["motor_x"] + 24, -21, floor + 14)]
    led_pts = [led, (led[0] - 4, 0, led[2] + 16), bar_to_car(P, (-10, -5, 30)), hat_ch[3]]
    if DETAIL:
        DT.ribbon("cable_csi_ribbon_camera_to_pi", csi, M, coll)
        for k, (mt, off) in enumerate((("wire_brown", (0, 0, 0)), ("power_red", (0, 1.4, 0.6)), ("power_orange", (0, 2.8, 0)))):
            DT.wire("cable_servo_to_hat_ch1" + ("" if k == 0 else f"_{k}"), servo_pts, 0.65, M, coll, mt, off)
        for k, (mt, off) in enumerate((("power_black", (0, 0, 0)), ("ribbon_white", (0, 1.4, 0.6)))):   # red removed per the doc
            DT.wire("cable_esc_signal_to_hat_ch0" + ("" if k == 0 else f"_{k}"), escsig_pts, 0.65, M, coll, mt, off)
        DT.wire("cable_battery_main_to_esc", batmain_pts, 1.3, M, coll, "power_orange"); DT.wire("cable_battery_main_to_esc_1", batmain_pts, 1.3, M, coll, "power_black", (0, 2.8, 0))
        DT.wire("cable_battery_balance_to_hat_vin", balance_pts, 0.7, M, coll, "power_red"); DT.wire("cable_battery_balance_to_hat_vin_1", balance_pts, 0.7, M, coll, "power_black", (0, 1.5, 0.4))
        DT.wire("cable_esc_to_motor", motor_pts, 1.3, M, coll, "power_orange"); DT.wire("cable_esc_to_motor_1", motor_pts, 1.3, M, coll, "power_black", (0, 0, 2.8))
        for k, (mt, off) in enumerate((("power_red", (0, 0, 0)), ("power_black", (0, 1.4, 0)), ("ribbon_white", (0, 2.8, 0)), ("power_orange", (0, 4.2, 0)))):
            DT.wire("cable_led_to_hat_ch2_4" + ("" if k == 0 else f"_{k}"), led_pts, 0.6, M, coll, mt, off)
    else:
        bezier_tube("cable_csi_ribbon_camera_to_pi", csi, 1.2, mat("ribbon_white", (0.85, 0.85, 0.8), 0.6), coll)
        bezier_tube("cable_servo_to_hat_ch1", servo_pts, 1.1, mat("servo_lead", (0.9, 0.55, 0.1), 0.6), coll)
        bezier_tube("cable_esc_signal_to_hat_ch0", escsig_pts, 1.1, mat("esc_lead", (0.9, 0.9, 0.9), 0.6), coll)
        bezier_tube("cable_battery_main_to_esc", batmain_pts, 1.3, mat("power_red", (0.85, 0.1, 0.1), 0.5), coll)
        bezier_tube("cable_battery_balance_to_hat_vin", balance_pts, 1.0, mat("power_black", (0.08, 0.08, 0.08), 0.5), coll)
        bezier_tube("cable_esc_to_motor", motor_pts, 1.3, mat("power_red", (0.85, 0.1, 0.1), 0.5), coll)
        bezier_tube("cable_led_to_hat_ch2_4", led_pts, 0.9, mat("jumper_green", (0.2, 0.7, 0.3), 0.6), coll)
    for x, y in [(0, 112.57), (-20.25, 107.23), (20.25, 107.23), (0, 13.24), (-20.25, 18.58), (20.25, 18.58)]:
        p = bar_to_car(P, (x, y, 12.5)); cyl(f"screw_M2p5_{x:+.0f}_{y:.0f}", p, 2.3, 1.5, steel, coll)


# ----------------------------------------------------------------------------- scene / render / export
def setup_scene(samples):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene; sc.unit_settings.system = "METRIC"; sc.unit_settings.scale_length = 0.001; sc.unit_settings.length_unit = "MILLIMETERS"
    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = samples; sc.cycles.use_denoising = True
    try: sc.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception: pass
    prefs = bpy.context.preferences.addons.get("cycles")
    if prefs: prefs.preferences.compute_device_type = "NONE"
    sc.render.image_settings.file_format = "JPEG"; sc.render.image_settings.quality = 92
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.86, 0.87, 0.9, 1); w.node_tree.nodes["Background"].inputs[1].default_value = 0.8
    bpy.ops.object.light_add(type="SUN", location=(200, -200, 400)); s = bpy.context.object; s.data.energy = 3.0
    s.rotation_euler = (math.radians(35), math.radians(10), math.radians(40))
    bpy.ops.object.light_add(type="AREA", location=(-250, 250, 300)); a = bpy.context.object; a.data.energy = 90000; a.data.size = 300
    if DETAIL: DT.scene(sc, samples)
    return sc


def ground(coll):
    if DETAIL: return DT.table(coll, DT.materials())
    bpy.ops.mesh.primitive_plane_add(size=600, location=(80, 0, -0.05)); g = bpy.context.active_object; g.name = "ground_plane"
    g.data.materials.append(mat("ground", (0.32, 0.22, 0.16), 0.9)); return link(g, coll)


def set_camera(cam_loc, target, lens, res, ortho=None):
    sc = bpy.context.scene
    for o in [o for o in bpy.data.objects if o.type == "CAMERA"]: bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.object.camera_add(location=cam_loc); cam = bpy.context.object
    cam.rotation_euler = (mathutils.Vector(target) - cam.location).to_track_quat("-Z", "Y").to_euler()
    if ortho: cam.data.type = "ORTHO"; cam.data.ortho_scale = ortho
    else: cam.data.lens = lens
    cam.data.clip_end = 5000; sc.camera = cam
    sc.render.resolution_x, sc.render.resolution_y = res
    if DETAIL and not ortho: DT.dof(cam, target, fstop=9.0)
    return cam


def render(name, cam_loc, target, lens, out_dir, res=(1600, 1200), ortho=None, labels=None):
    """Render; with `labels` = {object name: text}, also write <name>.labels.json with the 2D anchor of each object."""
    cam = set_camera(cam_loc, target, lens, res, ortho); sc = bpy.context.scene
    sc.render.filepath = os.path.join(out_dir, name); bpy.ops.render.render(write_still=True)
    if labels:
        from bpy_extras.object_utils import world_to_camera_view
        out = []
        for oname, text in labels.items():
            o = bpy.data.objects.get(oname)
            if o is None: continue
            corners = [o.matrix_world @ mathutils.Vector(c) for c in o.bound_box] if o.type != "EMPTY" else [o.matrix_world.translation]
            top = max(corners, key=lambda v: v.z); ctr = sum(corners, mathutils.Vector()) / len(corners)
            anchor = (ctr + top) / 2
            v = world_to_camera_view(sc, cam, anchor)
            out.append({"object": oname, "text": text, "x": v.x * res[0], "y": (1 - v.y) * res[1]})
            if o.type == "CURVE" and "ends" in o:
                for k, e in enumerate(o["ends"]):
                    ve = world_to_camera_view(sc, cam, mathutils.Vector(e)); out[-1][f"end{k}"] = [ve.x * res[0], (1 - ve.y) * res[1]]
        json.dump(out, open(os.path.join(out_dir, name + ".labels.json"), "w"), indent=1)


EXPLODE_SCALE = 1.0


def explode(P, deck, on=True):
    """Move groups apart for the exploded view (reversible by calling with on=False)."""
    s = (1 if on else -1) * EXPLODE_SCALE
    def mv(name, d):
        o = bpy.data.objects.get(name)
        if o: o.location = (o.location[0] + s * d[0], o.location[1] + s * d[1], o.location[2] + s * d[2])
    for w in ("rear_left", "rear_right", "front_left", "front_right"):
        sign = 1 if "left" in w else -1
        for part in ("tyre", "rim", "hub_nut", "wheel_joint"): mv(f"{w}_{part}", (0, sign * 45, 0))
    for o in bpy.data.objects:
        if o.name.startswith("chassis_tub"): mv(o.name, (0, 0, -22))
    for nm in ("motor_380_brushed", "motor_heatsink", "battery_7v4_lipo", "esc_receiver_box", "steering_servo", "servo_horn"): mv(nm, (0, 0, 18))
    mv("deck_bar_frame", (0, 0, 60))                      # the whole deck + stack (children follow)
    # inside the bar frame (child locations): x_bar right, y_bar forward, z up
    mv("deck_plate", (0, 0, 22)); mv("deck_front_upright", (0, 40, 44)); mv("deck_back_bracket", (0, -35, 44))
    for nm in ("rpi4", "standoff_0", "standoff_1", "standoff_2", "spacer_opt", "heatsink_fan"): mv(nm, (0, 0, 55))
    for nm in ("servo_hat", "header_stack", "hat_servo_pins", "hat_pca9685", "hat_vin_terminal"): mv(nm, (0, 0, 95))
    mv("camera_board", (40, 0, 104)); mv("camera_lens", (40, 0, 104)); mv("camera_link", (40, 0, 104))
    mv("tail_led_marker", (-35, 0, 104)); mv("tail_led_holder", (-35, 0, 104))
    for nm in ("rear_body_pin", "front_body_pin"): mv(nm, (0, 0, 14))
    for o in bpy.data.objects:
        if o.name.startswith("screw_M2p5"): mv(o.name, (0, 0, 60 + 40))
        if o.name.startswith("cable_"): o.hide_render = on


def overlay_renders(P, out_dir, samples):
    """Render the dimensional model from each photo's solved camera pose with a transparent film (1/4 photo resolution)."""
    import numpy as np, yaml
    sc = bpy.context.scene; sc.render.film_transparent = True; sc.cycles.samples = max(16, samples // 2)
    sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGBA"
    res = (PHOTO_W // 4, PHOTO_H // 4)
    for o in bpy.data.objects:
        if o.name.startswith("cable_") or o.name.startswith("ground_plane"): o.hide_render = True
    cp, sp = math.cos(P["deck_pitch"]), math.sin(P["deck_pitch"])
    A = np.array([[0, cp, sp], [-1, 0, 0], [0, -sp, cp]]); d = np.array([P["deck_dx"], P["deck_dy"], P["deck_dz"]])
    jobs = []
    pf = os.path.join(out_dir, "poses.yaml")
    if os.path.exists(pf):
        for stem, pz in yaml.safe_load(open(pf)).items():
            rv = np.array(pz["rvec"]); th = np.linalg.norm(rv); k = rv / th if th > 0 else rv
            Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            R = np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx
            Rb = R @ np.linalg.inv(A); tb = np.array(pz["tvec"]) - Rb @ d
            jobs.append((stem, Rb, tb, pz["f_px"]))
    tf = os.path.join(out_dir, "fit_top.yaml")
    if os.path.exists(tf):
        ft = yaml.safe_load(open(tf)); rv = np.array(ft["pose"][:3]); th = np.linalg.norm(rv); k = rv / th
        Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R = np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx
        jobs.append(("20261018_170653", R, np.array(ft["pose"][3:6]), ft["params"]["f"]["value"]))
    bare = [o for o in bpy.data.objects if any(o.name.startswith(k) for k in ("deck_", "rpi4", "standoff", "spacer", "heatsink_fan", "servo_hat", "header_stack", "hat_", "camera_", "tail_led", "screw_"))]
    for stem, R, t, f in jobs:
        for o in bare: o.hide_render = (stem == "20261018_170653")   # #9 is the bare chassis: hide the deck and the stack
        for o in [o for o in bpy.data.objects if o.type == "CAMERA"]: bpy.data.objects.remove(o, do_unlink=True)
        C = -R.T @ t; Rbl = R.T @ np.diag([1, -1, -1])
        M = mathutils.Matrix.Identity(4)
        for i in range(3):
            for j in range(3): M[i][j] = float(Rbl[i, j])
            M[i][3] = float(C[i])
        bpy.ops.object.camera_add(); cam = bpy.context.object; cam.matrix_world = M
        cam.data.sensor_fit = "HORIZONTAL"; cam.data.sensor_width = 36.0; cam.data.lens = f * 36.0 / PHOTO_W; cam.data.clip_end = 5000
        sc.camera = cam; sc.render.resolution_x, sc.render.resolution_y = res
        sc.render.filepath = os.path.join(out_dir, f"overlay_model_{stem}.png"); bpy.ops.render.render(write_still=True)
        print("OVERLAY", stem, "cam centre", C.round(1))


STACK_NAMES = ("rpi4", "standoff_", "spacer_opt", "heatsink_fan", "servo_hat", "header_stack", "hat_", "camera_board", "camera_lens", "tail_led_marker")


def world_positions():
    bpy.context.view_layer.update()
    return {o.name: o.matrix_world.translation.copy() for o in bpy.data.objects if o.type in ("MESH", "CURVE")}


def guide_lines(before, after, coll, dash=6.0, gap=4.0):
    """Thin dashed lines from each exploded part back to its mount point."""
    m = mat("guide", (0.15, 0.15, 0.15), 0.8)
    made = []
    for name, p1 in after.items():
        p0 = before.get(name)
        if p0 is None or (p1 - p0).length < 5 or name.startswith("cable_"): continue
        d = p1 - p0; n = d.length; u = d / n; t = 0.0; k = 0
        while t + dash <= n:
            c = p0 + u * (t + dash / 2)
            bpy.ops.mesh.primitive_cylinder_add(radius=0.45, depth=dash, location=c, vertices=6); o = bpy.context.active_object
            o.name = f"guide_{name}_{k}"; o.rotation_euler = u.to_track_quat("Z", "Y").to_euler(); o.data.materials.append(m)
            link(o, coll); made.append(o); t += dash + gap; k += 1
    return made


def stages(P, deck, out_dir, samples):
    """Three renders from one camera: 1 normal (no electronics), 2 exploded (everything), 3 complete."""
    sc = bpy.context.scene; sc.cycles.samples = samples
    sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGB"
    L = P["wheelbase"]; res = (2000, 1500)
    global EXPLODE_SCALE
    EXPLODE_SCALE = 0.8
    cam = dict(cam_loc=(L / 2 + 400, 370, 400), target=(L / 2 + 12, 0, 108), lens=50, res=res)
    stack = [o for o in bpy.data.objects if any(o.name.startswith(k) for k in STACK_NAMES)]
    asm = bpy.data.collections.get("piracer_assembly"); asm_objs = list(asm.objects) if asm else []
    keep = ("screw_", "motor_", "battery_", "esc_receiver", "steering_servo", "servo_horn")   # on the car in the photos
    electronics = [o for o in asm_objs if not o.name.startswith(keep)]
    # 1 normal: chassis + wheels + deck + screws only
    for o in stack + electronics: o.hide_render = True
    set_camera(**cam); sc.render.filepath = os.path.join(out_dir, "stage_1_normal.png"); bpy.ops.render.render(write_still=True)
    for o in stack + electronics: o.hide_render = False
    # 2 exploded: everything lifted, cables hidden, guide lines
    before = world_positions(); explode(P, deck, True); after = world_positions()
    gcoll = bpy.data.collections.new("guides"); sc.collection.children.link(gcoll); guides = guide_lines(before, after, gcoll)
    set_camera(**cam); sc.render.filepath = os.path.join(out_dir, "stage_2_exploded.png"); bpy.ops.render.render(write_still=True)
    for o in guides: bpy.data.objects.remove(o, do_unlink=True)
    explode(P, deck, False); EXPLODE_SCALE = 1.0
    # 3 complete
    set_camera(**cam); sc.render.filepath = os.path.join(out_dir, "stage_3_complete.png"); bpy.ops.render.render(write_still=True)


def hero(P, out_dir, samples):
    sc = bpy.context.scene; sc.cycles.samples = samples; L = P["wheelbase"]
    sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGB"
    cam = set_camera((L / 2 + 600, 600, 330), (L / 2 + 30, -12, 55), 85, (2400, 1600))
    if DETAIL: DT.dof(cam, (L / 2 + 30, -12, 55), fstop=7.0)
    sc.render.filepath = os.path.join(out_dir, "hero_complete.png"); bpy.ops.render.render(write_still=True)


LABELS_EXPLODED = {
    "front_left_tyre": "tyre 60 mm dia x 27 mm (x4)", "chassis_tub": "chassis tub (simplified)", "front_left_shock": "shocks (x4)",
    "front_shock_tower": "front shock tower", "deck_adapter_bar": "adapter bar (user CAD v2)", "deck_plate": "PiMount plate",
    "deck_front_upright": "camera upright (Front bracket)", "deck_back_bracket": "Back bracket", "rpi4": "Raspberry Pi 4",
    "servo_hat": "Waveshare Servo HAT (PCA9685)", "heatsink_fan": "heatsink / fan", "camera_board": "Pi camera module",
    "tail_led_marker": "tail RGB LED (position assumed)", "motor_380_brushed": "brushed motor + heatsink", "battery_7v4_lipo": "7.4 V Li-ion pack",
    "esc_receiver_box": "ESC / receiver box", "steering_servo": "steering servo", "front_body_pin": "body pins (x2)",
    "standoff_0": "M2.5 standoffs (x3)", "screw_M2p5_+0_113": "M2.5 screws (x6)", "rear_post_left": "rear bumper posts",
}
LABELS_WIRING = {
    "cable_csi_ribbon_camera_to_pi": "CSI ribbon: camera -> Pi (doc)",
    "cable_servo_to_hat_ch1": "servo lead -> HAT ch1 (doc)",
    "cable_esc_signal_to_hat_ch0": "ESC signal -> HAT ch0, no red (doc)",
    "cable_battery_main_to_esc": "battery 2-pin -> ESC (doc)",
    "cable_battery_balance_to_hat_vin": "balance lead -> HAT VIN (doc)",
    "cable_esc_to_motor": "ESC -> motor (photo #15)",
    "cable_led_to_hat_ch2_4": "LED -> HAT ch2/3/4 (doc; pos. assumed)",
    "servo_hat": "Servo HAT", "esc_receiver_box": "ESC", "battery_7v4_lipo": "battery", "motor_380_brushed": "motor",
    "steering_servo": "servo", "camera_board": "camera", "tail_led_marker": "LED",
}


def main():
    global DETAIL
    A = _args(); os.makedirs(A["out"], exist_ok=True); DETAIL = A["detail"]
    P = load_params(A["params"]); sc = setup_scene(A["samples"])
    if DETAIL: DT.materials()   # the PBR set must exist before the simple mat() fallbacks are created
    dim = bpy.data.collections.new("piracer_dim"); sc.collection.children.link(dim)
    deck = build_dim(P, dim)
    stack = build_pi_stack(P, deck, dim)
    if A["assembly"]:
        asm = bpy.data.collections.new("piracer_assembly"); sc.collection.children.link(asm)
        build_assembly(P, deck, asm, stack)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(A["out"], "piracer.blend"))
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(filepath=os.path.join(A["out"], "piracer.glb"), export_format="GLB", use_selection=True, export_apply=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in bpy.data.objects:
        if o.type == "MESH" and any(o.name.startswith(k) for k in ("rear_left_tyre", "rear_right_tyre", "front_left_tyre", "front_right_tyre", "chassis_tub", "deck_plate", "deck_front_upright", "deck_back_bracket", "deck_adapter_bar")):
            o.select_set(True)
    try: bpy.ops.wm.stl_export(filepath=os.path.join(A["out"], "piracer_collision.stl"), export_selected_objects=True, global_scale=0.001, apply_modifiers=True)
    except Exception: bpy.ops.export_mesh.stl(filepath=os.path.join(A["out"], "piracer_collision.stl"), use_selection=True, global_scale=0.001)
    if A["overlay"]:
        overlay_renders(P, A["out"], A["samples"]); print("DONE overlays"); return
    if A["stages"] or A["hero"]:
        ground(dim)
        if A["stages"]: stages(P, deck, A["out"], A["samples"])
        if A["hero"]: hero(P, A["out"], A["samples"])
        print("DONE stages"); return
    if A["render"]:
        g = ground(dim); L = P["wheelbase"]; c = (L / 2, 0, 40)
        render("render_iso.jpg", (L / 2 + 330, -300, 230), c, 50, A["out"])
        render("render_side.jpg", (L / 2, -600, 45), (L / 2, 0, 45), 50, A["out"], ortho=320)
        render("render_front.jpg", (L + 600, 0, 45), (L, 0, 45), 50, A["out"], ortho=260)
        render("render_top.jpg", (L / 2 + 20, 0, 700), (L / 2 + 20, 0, 0), 50, A["out"], ortho=360)
        if A["assembly"]:
            render("assembly_iso.jpg", (L / 2 + 300, -330, 240), c, 50, A["out"], res=(2000, 1500))
            render("assembly_side.jpg", (L / 2, -600, 50), (L / 2, 0, 50), 50, A["out"], ortho=330)
            render("assembly_top.jpg", (L / 2 + 20, 0, 700), (L / 2 + 20, 0, 0), 50, A["out"], ortho=360)
            # wiring view: structure semi-transparent so the cables and their ends read
            for m, a in (("pla_white", 0.15), ("chassis_black", 0.12), ("pcb_green", 0.2), ("heatsink", 0.15), ("plastic_black", 0.25)):
                set_alpha(m, a)
            hidden = [o for o in bpy.data.objects if any(k in o.name for k in ("_tyre", "_rim", "_hub_nut", "_shock", "_lower_arm", "_axle", "_bulkhead", "rear_post", "body_pin"))]
            for o in hidden: o.hide_render = True
            render("assembly_wiring.jpg", (L / 2 + 110, -300, 360), (L / 2 + 40, 0, 50), 50, A["out"], res=(2000, 1500), labels=LABELS_WIRING)
            for o in hidden: o.hide_render = False
            for m in ("pla_white", "chassis_black", "pcb_green", "heatsink", "plastic_black"): set_alpha(m, 1.0)
            explode(P, deck, True)
            render("assembly_exploded.jpg", (L / 2 + 480, -480, 400), (L / 2 + 10, 0, 125), 50, A["out"], res=(2000, 1500), labels=LABELS_EXPLODED)
            explode(P, deck, False)
        bpy.data.objects.remove(g, do_unlink=True)
    print("DONE", A["out"])


if __name__ == "__main__":
    main()
