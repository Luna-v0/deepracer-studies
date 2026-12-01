"""Studio renders for car_look_v1 (Cycles, CPU). Same camera angles as styled_v1's rig (build_styled.renders): front 3/4 from the front-left
(0.56, 0.40, 0.30) -> (0.10, 0, 0.10) lens 55, rear 3/4 (-0.50, -0.42, 0.30), front ortho (scale 0.27); side ortho from the left with
scale 0.40 (0.36 in styled_v1: these bodies are longer). Light-grey gradient world, light floor, the model's three softboxes."""
import os, math
import numpy as np
import bpy
from mathutils import Vector, Matrix
import carlib as L
import kit as K

S = 0.001
RES = (1400, 1000)
STYLE = dict(view="Khronos PBR Neutral", exposure=-1.0, world=0.30, key=26.0, fill=8.0, rim=12.0)
for _k in list(STYLE):
    _v = os.environ.get("CL_" + _k.upper())
    if _v:
        STYLE[_k] = _v if _k == "view" else float(_v)
TAG = os.environ.get("CL_TAG", "")


def studio():
    sc = bpy.context.scene
    for o in bpy.data.objects:
        if o.name.startswith(("COLLISION_", "Studio_table")) or any(c.name in ("90_COLLISION", "03_LINKS_ANCHORS_AND_ESTIMATES", "Exploded_guides") for c in o.users_collection):
            o.hide_render = True
    if "CL_floor" not in bpy.data.objects:
        bpy.ops.mesh.primitive_plane_add(size=30.0, location=(0.1, 0, -0.0004))
        fl = bpy.context.active_object; fl.name = "CL_floor"
        fl.data.materials.append(L.mat("CL_floor", (0.80, 0.81, 0.83), 0.55))
    w = sc.world or bpy.data.worlds.new("W"); sc.world = w; w.use_nodes = True
    nt = w.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground"); bg.inputs[1].default_value = STYLE["world"]
    tc = nt.nodes.new("ShaderNodeTexCoord"); sp = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0; ramp.color_ramp.elements[0].color = (0.70, 0.71, 0.74, 1)
    ramp.color_ramp.elements[1].position = 1.0; ramp.color_ramp.elements[1].color = (0.93, 0.935, 0.945, 1)
    nt.links.new(tc.outputs["Window"], sp.inputs[0]); nt.links.new(sp.outputs[1], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], bg.inputs[0]); nt.links.new(bg.outputs[0], out.inputs[0])
    for nm, pw in (("Key_softbox", STYLE["key"]), ("Fill_softbox", STYLE["fill"]), ("Rim_strip", STYLE["rim"])):
        if nm in bpy.data.objects:
            bpy.data.objects[nm].data.energy = pw
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.use_denoising = True
    try:
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    sc.cycles.max_bounces = 6
    vt = [i.identifier for i in sc.view_settings.bl_rna.properties["view_transform"].enum_items]
    for want in (STYLE["view"], "Khronos PBR Neutral", "Standard", "AgX"):
        if want in vt:
            sc.view_settings.view_transform = want; break
    try:
        sc.view_settings.look = "None"
    except Exception:
        pass
    sc.view_settings.exposure = STYLE["exposure"]
    sc.render.film_transparent = False


def cam(name, loc, target, lens=55, ortho=None):
    cd = bpy.data.cameras.get(name) or bpy.data.cameras.new(name)
    o = bpy.data.objects.get(name)
    if o is None:
        o = bpy.data.objects.new(name, cd); bpy.context.scene.collection.objects.link(o)
    o.location = Vector(loc)
    d = Vector(target) - Vector(loc)
    o.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    if ortho:
        cd.type = "ORTHO"; cd.ortho_scale = ortho
    else:
        cd.type = "PERSP"; cd.lens = lens
    cd.clip_start = 0.005; cd.clip_end = 50
    return o


def render(path, camobj, samples=48, res=RES):
    sc = bpy.context.scene
    sc.camera = camobj
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.cycles.samples = samples
    sc.render.filepath = path
    sc.render.image_settings.file_format = "PNG"
    bpy.ops.render.render(write_still=True)
    L.log("render", path)


def place(parts, kit, info):
    col = L.get_col("RENDER_BODY")
    placed = {}
    for nm, o in parts.items():
        c = o.copy(); c.data = o.data.copy(); c.name = "R_" + o.name
        col.objects.link(c)
        c.matrix_world = Matrix.Scale(S, 4)
        c.hide_render = False; c.hide_viewport = False
        rgb = (info or {}).get("part_rgb", {}).get(nm)
        if rgb:
            paint = L.mat(f"paint_{nm}_{'_'.join(str(round(v, 2)) for v in rgb)}", tuple(L.srgb2lin(v) for v in rgb), 0.34, coat=0.15)
            for i, m in enumerate(c.data.materials):
                if m is not None and m.name.endswith("_body"):
                    c.data.materials[i] = paint
        for p in c.data.polygons:
            p.use_smooth = False
        placed[nm] = c
    return placed


def unplace(placed):
    for o in placed.values():
        bpy.data.objects.remove(o, do_unlink=True)


def export_glb(placed, path):
    bpy.ops.object.select_all(action="DESELECT")
    for o in placed.values():
        o.select_set(True)
    try:
        bpy.ops.export_scene.gltf(filepath=path, use_selection=True, export_format="GLB", export_apply=True)
        L.log("glb", path)
    except Exception as e:
        L.log("glb export failed", e)
    bpy.ops.object.select_all(action="DESELECT")


VIEWS = {
    "front34": dict(loc=(0.56, 0.40, 0.30), target=(0.10, 0.0, 0.10), lens=55),
    "rear34": dict(loc=(-0.50, -0.42, 0.30), target=(0.10, 0.0, 0.10), lens=55),
    "side": dict(loc=(0.12, 1.3, 0.09), target=(0.12, 0.0, 0.09), ortho=0.40),
    "front": dict(loc=(1.3, 0.0, 0.10), target=(0.0, 0.0, 0.10), ortho=0.27),
}


def render_set(cid, cdir, placed, A, meta, views, samples=48, preview=False):
    studio()
    outdir = cdir if not preview else os.path.join(os.path.dirname(cdir), "_scratch", "preview"); os.makedirs(outdir, exist_ok=True)
    res = RES if not preview else (700, 500)
    spp = samples if not preview else 16
    for v in views:
        if v == "pov":
            render_pov(cid, outdir, A, meta, spp, preview)
            continue
        c = cam("CL_cam_" + v, **VIEWS[v])
        render(os.path.join(outdir, f"opus_{cid}_{v}{TAG}.png"), c, spp, res)


def render_pov(cid, outdir, A, meta, samples, preview):
    d, r, u = L.cam_frame(A)
    apex = Vector(A["lens"]) * S
    fwd = Vector(d); rgt = Vector(r); upv = Vector(u)
    cd = bpy.data.cameras.get("CL_pov") or bpy.data.cameras.new("CL_pov")
    o = bpy.data.objects.get("CL_pov")
    if o is None:
        o = bpy.data.objects.new("CL_pov", cd); bpy.context.scene.collection.objects.link(o)
    oo = apex + fwd * 0.0022            # at the barrel front (the glass): the barrel itself is not in its own view
    o.matrix_world = Matrix(((rgt.x, upv.x, -fwd.x, oo.x), (rgt.y, upv.y, -fwd.y, oo.y), (rgt.z, upv.z, -fwd.z, oo.z), (0, 0, 0, 1)))
    fh = K.FOV_H + 2 * K.FOV_MARGIN; fv = K.FOV_V + 2 * K.FOV_MARGIN
    cd.type = "PERSP"; cd.sensor_fit = "HORIZONTAL"; cd.angle_x = math.radians(fh); cd.clip_start = 0.0005
    aspect = math.tan(math.radians(fh / 2)) / math.tan(math.radians(fv / 2))
    W = 1400 if not preview else 700; Hh = int(round(W / aspect))
    raw = os.path.join(outdir, f"_pov_raw_{cid}.png")
    render(raw, o, samples, (W, Hh))
    # overlay: the 120 x 80 image frame, the 5-deg margin border, the Family-H band line; pad to 1400 x 1000 with a caption
    from PIL import Image, ImageDraw, ImageFont
    im = Image.open(raw).convert("RGB")
    dr = ImageDraw.Draw(im)
    tx = math.tan(math.radians(K.FOV_H / 2)) / math.tan(math.radians(fh / 2)); ty = math.tan(math.radians(K.FOV_V / 2)) / math.tan(math.radians(fv / 2))
    x0, x1 = W / 2 * (1 - tx), W / 2 * (1 + tx); y0, y1 = Hh / 2 * (1 - ty), Hh / 2 * (1 + ty)
    dr.rectangle([x0, y0, x1, y1], outline=(255, 255, 255), width=3)
    if meta["family"] == "H":
        vb = K.FOV_V / 2 - K.H_BAND_DEG
        yb = Hh / 2 * (1 + math.tan(math.radians(vb)) / math.tan(math.radians(fv / 2)))
        for xx in range(int(x0), int(x1), 24):
            dr.line([xx, yb, min(xx + 12, x1), yb], fill=(255, 140, 0), width=3)
    sc = (1400 / W)
    if sc != 1:
        im = im.resize((1400, int(Hh * sc)))
    canvas = Image.new("RGB", (1400, 1000), (236, 237, 240))
    canvas.paste(im, (0, 0))
    dd = ImageDraw.Draw(canvas)
    try:
        f1 = ImageFont.truetype("/usr/share/fonts/noto/NotoSans-Bold.ttf", 30); f2 = ImageFont.truetype("/usr/share/fonts/noto/NotoSans-Regular.ttf", 24)
    except Exception:
        f1 = f2 = ImageFont.load_default()
    yy = im.size[1] + 24
    dd.text((30, yy), f"opus {cid} {meta['name']} - camera POV (Family {meta['family']})", fill=(20, 20, 24), font=f1)
    lines = [f"Rendered view: 130 x 90 deg (the camera's 120 x 80 deg plus the 5 deg margin); white box = the real 120 x 80 deg image.",
             f"Lens at x {A['lens'][0]:.1f}, z {A['lens'][2]:.1f} mm, pitched {A['cam_pitch_deg']:.1f} deg down (model values)."]
    if meta["family"] == "H":
        lines.append(f"Orange dashes = the allowed hood band limit ({K.H_BAND_DEG:.0f} deg above the bottom edge). Sim/training images need the same fixed mask.")
    else:
        lines.append("Family C: nothing of the body may enter the box or the 5 deg border around it.")
    for i, s in enumerate(lines):
        dd.text((30, yy + 46 + 34 * i), s, fill=(40, 40, 46), font=f2)
    canvas.save(os.path.join(outdir, f"opus_{cid}_pov.png"))
    os.remove(raw)
    L.log("pov", os.path.join(outdir, f"opus_{cid}_pov.png"))


def render_exploded(cid, cdir, placed, info, samples=48):
    studio()
    offs = info.get("explode", {})
    saved = {nm: o.matrix_world.copy() for nm, o in placed.items()}
    for nm, o in placed.items():
        dx, dy, dz = offs.get(nm, (0, 0, 0))
        o.matrix_world = Matrix.Translation(Vector((dx * S, dy * S, dz * S))) @ o.matrix_world
    c = cam("CL_cam_expl", (0.66, 0.52, 0.46), (0.12, 0.0, 0.13), lens=42)
    render(os.path.join(cdir, f"opus_{cid}_exploded.png"), c, samples, RES)
    for nm, o in placed.items():
        o.matrix_world = saved[nm]
