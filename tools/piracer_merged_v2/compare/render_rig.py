"""Matched renders of one PiRacer model with the piracer_compare rig (same cameras, suns, world, grid), plus two close-ups.

    [DEVICE=GPU] ../run_blender.sh compare/render_rig.py <model.blend> -- --model fable|astra|merged [--views iso,side,top,rear,closeup_L,closeup_R] [--samples 192] [--device GPU] [--out DIR]

Copied from tools/piracer_compare/scripts/render_compare.py (2026-10-22) and extended: a third model key `merged`
(Astra-style collections, metres) and the close-up views of the HAT / ESC / servo area. The original rig definitions are
unchanged so the iso/side/top/rear frames stay pixel-comparable with piracer_compare/renders/A/*.png.
"""
import json
import math
import os
import sys

import bpy
import mathutils

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def arg(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


MODEL = arg("--model"); SAMPLES = int(arg("--samples", "192")); DEVICE = arg("--device", "CPU").upper()
DEVICE_USED = []
VIEWS = arg("--views", "iso,side,top,rear,closeup_L,closeup_R").split(",")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__)))
OUT = arg("--out", os.path.join(ROOT, "renders")); os.makedirs(OUT, exist_ok=True)
U = {"fable": 1.0, "astra": 0.001, "merged": 0.001}[MODEL]          # Blender units per mm

# ----------------------------------------------------------------------------- the rig (mm, base_link frame)  [unchanged]
PPMM = 4.0
ORTHO_RES = (1200, 800)
PERSP_RES = (1200, 900)
TARGET = (100.0, 0.0, 62.0)


def persp(az_deg, el_deg, dist, target=TARGET, lens=50.0, res=PERSP_RES):
    a, e = math.radians(az_deg), math.radians(el_deg)
    loc = (target[0] + dist * math.cos(e) * math.cos(a), target[1] + dist * math.cos(e) * math.sin(a), target[2] + dist * math.sin(e))
    return {"type": "PERSP", "loc": loc, "target": target, "lens": lens, "res": res}


RIG = {
    "iso": persp(40.0, 24.0, 540.0),
    "rear": persp(-145.0, 9.0, 540.0),
    "side": {"type": "ORTHO", "centre": (100.0, 0.0, 72.0), "forward": (0, -1, 0), "up": (0, 0, 1), "res": ORTHO_RES},
    "front": {"type": "ORTHO", "centre": (100.0, 0.0, 72.0), "forward": (-1, 0, 0), "up": (0, 0, 1), "res": ORTHO_RES},
    "top": {"type": "ORTHO", "centre": (100.0, 0.0, 0.0), "forward": (0, 0, -1), "up": (0, -1, 0), "res": ORTHO_RES},
    # new: close-ups of the deck stack, ESC (left) and servo (right) from above-behind each side, 50 mm lens at 300 mm
    "closeup_L": persp(150.0, 36.0, 300.0, target=(82.0, 8.0, 80.0)),
    "closeup_R": persp(-125.0, 36.0, 300.0, target=(88.0, -6.0, 80.0)),
}
SUNS = [("key", (0.55, 0.45, 0.70), 3.2, 12.0), ("fill", (-0.60, -0.55, 0.58), 1.1, 35.0), ("top", (0.0, 0.0, 1.0), 0.6, 45.0)]
WORLD_GREY = 0.62; WORLD_STRENGTH = 0.55


def model_objects():
    keep = []
    for o in bpy.data.objects:
        cols = {c.name for c in o.users_collection}
        if o.type in ("CAMERA", "LIGHT"): continue
        if MODEL in ("astra", "merged") and (cols & {"99_STUDIO", "Exploded_guides", "90_COLLISION"}): continue
        if MODEL == "fable" and not (cols & {"piracer_dim", "piracer_assembly"}): continue
        keep.append(o)
    return keep


def prepare_scene():
    for o in list(bpy.data.objects):
        cols = {c.name for c in o.users_collection}
        if o.type in ("CAMERA", "LIGHT") or (MODEL in ("astra", "merged") and cols & {"99_STUDIO", "Exploded_guides"}):
            bpy.data.objects.remove(o, do_unlink=True)
    objs = model_objects()
    for o in bpy.data.objects:
        o.hide_render = True
    for o in objs:
        o.hide_render = False
    for o in bpy.data.objects:
        if any(c.name == "90_COLLISION" for c in o.users_collection): o.hide_render = True
    return sorted(o.name for o in objs if not o.hide_render and o.type != "EMPTY")


def setup_render():
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"
    prefs = bpy.context.preferences.addons.get("cycles")
    if DEVICE == "GPU":
        cp = prefs.preferences; chosen = None
        for backend in ("OPTIX", "CUDA"):
            try:
                cp.compute_device_type = backend; (cp.refresh_devices() if hasattr(cp, "refresh_devices") else cp.get_devices())
                if [d for d in cp.devices if d.type == backend]: chosen = backend; break
            except TypeError: continue
        if chosen is None: raise SystemExit("no OPTIX/CUDA device")
        for d in cp.devices: d.use = (d.type == chosen)
        sc.cycles.device = "GPU"
        print("CYCLES DEVICE", chosen, [d.name for d in cp.devices if d.use], flush=True)
        DEVICE_USED.append(chosen + ": " + ", ".join(d.name for d in cp.devices if d.use))
    elif prefs:
        prefs.preferences.compute_device_type = "NONE"; DEVICE_USED.append("CPU")
    sc.cycles.samples = SAMPLES; sc.cycles.use_adaptive_sampling = True; sc.cycles.adaptive_threshold = 0.01
    sc.cycles.use_denoising = True
    try: sc.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception: pass
    if hasattr(sc.cycles, "denoising_use_gpu"): sc.cycles.denoising_use_gpu = False
    sc.cycles.max_bounces = 8; sc.cycles.diffuse_bounces = 3; sc.cycles.glossy_bounces = 4; sc.cycles.transparent_max_bounces = 8
    sc.cycles.caustics_reflective = False; sc.cycles.caustics_refractive = False
    sc.cycles.seed = 0
    sc.render.film_transparent = False; sc.render.resolution_percentage = 100
    sc.render.pixel_aspect_x = sc.render.pixel_aspect_y = 1
    sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "None"
    sc.view_settings.exposure = 0.0; sc.view_settings.gamma = 1.0
    sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGB"; sc.render.image_settings.color_depth = "8"
    sc.render.use_motion_blur = False
    w = bpy.data.worlds.new("compare_world"); sc.world = w; w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    for l in list(bg.inputs[0].links): w.node_tree.links.remove(l)
    bg.inputs[0].default_value = (WORLD_GREY, WORLD_GREY, WORLD_GREY, 1); bg.inputs[1].default_value = WORLD_STRENGTH
    for name, d, strength, ang in SUNS:
        ld = bpy.data.lights.new("cmp_" + name, "SUN"); ld.energy = strength; ld.angle = math.radians(ang)
        o = bpy.data.objects.new("cmp_" + name, ld); sc.collection.objects.link(o)
        o.rotation_euler = mathutils.Vector(d).normalized().to_track_quat("Z", "Y").to_euler()
    return sc


def grid_nodes(nt, coord_socket, axes, base, minor, major, minor_w=0.45, major_w=0.9, below=None):
    n, L = nt.nodes, nt.links
    sep = n.new("ShaderNodeSeparateXYZ"); L.new(coord_socket, sep.inputs[0])

    def math_node(op, a, b=None):
        m = n.new("ShaderNodeMath"); m.operation = op
        for i, v in enumerate((a, b)):
            if v is None: continue
            if isinstance(v, (int, float)): m.inputs[i].default_value = v
            else: L.new(v, m.inputs[i])
        return m.outputs[0]

    def lines(axis_out, pitch, width):
        t = math_node("DIVIDE", axis_out, pitch); t = math_node("ADD", t, 0.5); t = math_node("FRACT", t)
        t = math_node("SUBTRACT", t, 0.5); t = math_node("ABSOLUTE", t); t = math_node("MULTIPLY", t, pitch)
        return math_node("LESS_THAN", t, width / 2)
    outs = {"x": sep.outputs[0], "y": sep.outputs[1], "z": sep.outputs[2]}
    mi = ma = None
    for a in axes:
        l1 = lines(outs[a], 10.0, minor_w); l5 = lines(outs[a], 50.0, major_w)
        mi = l1 if mi is None else math_node("MAXIMUM", mi, l1)
        ma = l5 if ma is None else math_node("MAXIMUM", ma, l5)

    def mix(fac, a, b_rgb):
        m = n.new("ShaderNodeMix"); m.data_type = "RGBA"; m.blend_type = "MIX"
        fin = [s for s in m.inputs if s.name == "Factor" and s.type == "VALUE"][0]
        ain = [s for s in m.inputs if s.name == "A" and s.type == "RGBA"][0]
        bin_ = [s for s in m.inputs if s.name == "B" and s.type == "RGBA"][0]
        res = [s for s in m.outputs if s.name == "Result" and s.type == "RGBA"][0]
        L.new(fac, fin)
        if isinstance(a, tuple): ain.default_value = (*a, 1)
        else: L.new(a, ain)
        bin_.default_value = (*b_rgb, 1)
        return res
    col = mix(ma, mix(mi, base, minor), major)
    if below is not None:
        col = mix(math_node("LESS_THAN", outs[below[0]], 0.0), col, below[1])
    return col


def mm_coords(nt):
    n = nt.nodes; tc = n.new("ShaderNodeTexCoord"); vm = n.new("ShaderNodeVectorMath"); vm.operation = "SCALE"
    nt.links.new(tc.outputs["Object"], vm.inputs[0]); vm.inputs["Scale"].default_value = 1.0 / U
    return vm.outputs["Vector"]


def make_ground():
    me = bpy.data.meshes.new("cmp_ground"); s = 1500.0 * U
    me.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)])
    o = bpy.data.objects.new("cmp_ground", me); bpy.context.scene.collection.objects.link(o)
    m = bpy.data.materials.new("cmp_ground_grid"); m.use_nodes = True; nt = m.node_tree
    p = nt.nodes["Principled BSDF"]; p.inputs["Roughness"].default_value = 0.85
    col = grid_nodes(nt, mm_coords(nt), ("x", "y"), base=(0.50, 0.50, 0.50), minor=(0.40, 0.40, 0.40), major=(0.28, 0.28, 0.28))
    nt.links.new(col, p.inputs["Base Color"]); me.materials.append(m)
    return o


def make_backdrop(kind):
    s = 1500.0 * U; d = 400.0 * U
    if kind == "side":
        verts = [(-s, -d, -s), (s, -d, -s), (s, -d, s), (-s, -d, s)]; axes = ("x", "z")
    else:
        verts = [(-d, -s, -s), (-d, s, -s), (-d, s, s), (-d, -s, s)]; axes = ("y", "z")
    me = bpy.data.meshes.new("cmp_backdrop_" + kind); me.from_pydata(verts, [], [(0, 1, 2, 3)])
    o = bpy.data.objects.new("cmp_backdrop_" + kind, me); bpy.context.scene.collection.objects.link(o)
    m = bpy.data.materials.new("cmp_backdrop_" + kind); m.use_nodes = True; nt = m.node_tree
    for nd in list(nt.nodes): nt.nodes.remove(nd)
    out = nt.nodes.new("ShaderNodeOutputMaterial"); em = nt.nodes.new("ShaderNodeEmission"); em.inputs["Strength"].default_value = 1.0
    col = grid_nodes(nt, mm_coords(nt), axes, base=(0.56, 0.57, 0.58), minor=(0.48, 0.49, 0.50), major=(0.38, 0.39, 0.40), minor_w=0.35, major_w=0.7, below=("z", (0.27, 0.27, 0.27)))
    nt.links.new(col, em.inputs["Color"]); nt.links.new(em.outputs[0], out.inputs["Surface"]); me.materials.append(m)
    o.visible_diffuse = o.visible_glossy = o.visible_transmission = o.visible_volume_scatter = o.visible_shadow = False
    o.hide_render = True
    return o


def camera_for(view):
    r = RIG[view]; sc = bpy.context.scene
    for o in [o for o in bpy.data.objects if o.type == "CAMERA"]: bpy.data.objects.remove(o, do_unlink=True)
    cd = bpy.data.cameras.new("cmp_cam"); cam = bpy.data.objects.new("cmp_cam", cd); sc.collection.objects.link(cam); sc.camera = cam
    cd.sensor_fit = "HORIZONTAL"; cd.sensor_width = 36.0; cd.clip_start = 1.0 * U; cd.clip_end = 6000.0 * U; cd.shift_x = cd.shift_y = 0
    if r["type"] == "PERSP":
        loc = mathutils.Vector(r["loc"]); fwd = (mathutils.Vector(r["target"]) - loc).normalized()
        right = fwd.cross(mathutils.Vector((0, 0, 1))).normalized(); up = right.cross(fwd)
        cd.type = "PERSP"; cd.lens = r["lens"]
    else:
        fwd = mathutils.Vector(r["forward"]).normalized(); up = mathutils.Vector(r["up"]).normalized(); right = fwd.cross(up)
        loc = mathutils.Vector(r["centre"]) - fwd * 1500.0
        cd.type = "ORTHO"; cd.ortho_scale = r["res"][0] / PPMM * U
    R = mathutils.Matrix((right, up, -fwd)).transposed()
    cam.matrix_world = mathutils.Matrix.Translation(loc * U) @ R.to_4x4()
    sc.render.resolution_x, sc.render.resolution_y = r["res"]
    rec = {"type": r["type"], "loc_mm": list(loc), "right": list(right), "up": list(up), "forward": list(fwd), "res": list(r["res"])}
    if r["type"] == "PERSP": rec.update(lens_mm=r["lens"], sensor_width_mm=36.0, target_mm=list(r["target"]))
    else: rec.update(ppmm=PPMM, centre_mm=list(r["centre"]), ortho_scale_mm=r["res"][0] / PPMM)
    return rec


def main():
    shown = prepare_scene()
    setup_render(); make_ground(); backdrops = {k: make_backdrop(k) for k in ("side", "front")}
    rig = {}
    for v in VIEWS:
        for k, b in backdrops.items(): b.hide_render = (k != v)
        rig[v] = camera_for(v)
        bpy.context.scene.render.filepath = os.path.join(OUT, f"{MODEL}_{v}.png")
        print("RENDER", MODEL, v, flush=True); bpy.ops.render.render(write_still=True)
    rig_path = os.path.join(OUT, f"rig_{MODEL}.json")
    if os.path.exists(rig_path):                      # keep the views rendered earlier (a partial --views run only updates its own)
        old = json.load(open(rig_path)).get("rig", {}); old.update(rig); rig = old
    json.dump({"rig": rig, "suns": SUNS, "world": [WORLD_GREY, WORLD_STRENGTH], "samples": SAMPLES, "device": DEVICE_USED, "denoiser": "OIDN (CPU)"},
              open(rig_path, "w"), indent=1)
    json.dump({"shown": shown}, open(os.path.join(OUT, f"{MODEL}_objects.json"), "w"), indent=1)
    print("DONE", MODEL, len(shown), "shown")


main()
