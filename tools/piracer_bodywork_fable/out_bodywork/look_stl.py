"""Import the exported print-orientation STLs into an empty scene and render them (CPU Cycles) to confirm they are the right parts.
Usage: ./run_blender.sh out_bodywork/look_stl.py -- out_bodywork/stl out_bodywork/renders/stl_check.png"""
import bpy, sys, os, math
from mathutils import Vector
argv = sys.argv[sys.argv.index("--") + 1:]
stl_dir, out = argv[0], argv[1]
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
names = ["CAGE", "NOSE", "BUMPER_LOWER", "BUMPER_UPPER", "KEEPER_L", "KEEPER_R"]
x = 0.0
for nm in names:
    bpy.ops.wm.stl_import(filepath=os.path.join(stl_dir, nm + ".stl"))
    o = bpy.context.selected_objects[0]; o.name = nm
    for v in o.data.vertices:
        v.co *= 0.001          # the file is in mm; scene in m
    xs = [v.co.x for v in o.data.vertices]; ys = [v.co.y for v in o.data.vertices]
    o.location = (x - min(xs), -min(ys), 0)
    x += (max(xs) - min(xs)) + 0.02
    m = bpy.data.materials.new(nm); m.diffuse_color = (0.8, 0.5, 0.2, 1) if "BUMPER" in nm else (0.3, 0.32, 0.36, 1)
    o.data.materials.append(m)
    print(nm, "verts", len(o.data.vertices), "tris", len(o.data.polygons), "size mm", round((max(xs) - min(xs)) * 1000, 1), round((max(ys) - min(ys)) * 1000, 1), round(max(v.co.z for v in o.data.vertices) * 1000 - min(v.co.z for v in o.data.vertices) * 1000, 1))
# floor + light + camera
bpy.ops.mesh.primitive_plane_add(size=3, location=(x / 2, 0.07, -0.0005))
w = bpy.data.worlds.new("W"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[1].default_value = 1.0
l = bpy.data.lights.new("L", "SUN"); l.energy = 3.0; lo = bpy.data.objects.new("L", l); sc.collection.objects.link(lo); lo.rotation_euler = (0.9, 0.3, 0.6)
cd = bpy.data.cameras.new("C"); cam = bpy.data.objects.new("C", cd); sc.collection.objects.link(cam)
target = Vector((x / 2, 0.06, 0.03)); cam.location = target + Vector((0.05, -0.42, 0.30))
cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler(); cd.lens = 40
sc.camera = cam; sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = 32
sc.render.resolution_x = 1400; sc.render.resolution_y = 800; sc.render.filepath = out
bpy.ops.render.render(write_still=True)
print("WROTE", out)
