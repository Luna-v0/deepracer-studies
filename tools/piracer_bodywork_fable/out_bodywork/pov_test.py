"""Debug: render the camera's point of view from the lens apex with an explicit camera matrix (no to_track_quat)."""
import bpy, json, math, os, sys
import numpy as np
from mathutils import Vector, Matrix
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
d = json.load(open(os.path.join(HERE, "checks.json")))
D = d["derived"]
# body frame -> vehicle from the deck pose in the log
import bodywork_params as P
dims = json.load(open(os.path.join(os.path.dirname(bpy.data.filepath), "..", "model", "out", "piracer_params.yaml")))["dimensions"] if False else None
a = math.radians(-0.9692); r = 0.0
Ry = np.array([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]])
R = Ry
t = np.array([11.0932 + 62.9 + 0.3881, 0.0, 69.7834]) + R @ np.array([0, 0, 8.0])
apex = (R @ np.array(D["lens_apex_B"]) + t) * 0.001
ax = R @ np.array(D["camera_axis_B"])
f = Vector(ax).normalized()
rgt = f.cross(Vector((0, 0, 1))).normalized()
up = rgt.cross(f).normalized()
M = Matrix(((rgt.x, up.x, -f.x, apex[0] + f.x * 0.0002), (rgt.y, up.y, -f.y, apex[1] + f.y * 0.0002), (rgt.z, up.z, -f.z, apex[2] + f.z * 0.0002), (0, 0, 0, 1)))
cd = bpy.data.cameras.new("POVTEST"); cam = bpy.data.objects.new("POVTEST", cd)
bpy.context.scene.collection.objects.link(cam)
cam.matrix_world = M
cd.sensor_fit = "HORIZONTAL"; cd.angle_x = math.radians(130); cd.clip_start = 0.001
sc = bpy.context.scene; sc.camera = cam
sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = 16
aspect = math.tan(math.radians(65)) / math.tan(math.radians(45))
sc.render.resolution_x = 1000; sc.render.resolution_y = int(1000 / aspect); sc.render.resolution_percentage = 100
sc.render.filepath = os.path.join(HERE, "..", "runtime", "pov_test.png")
bpy.ops.render.render(write_still=True)
print("apex", apex, "axis", f, "cam matrix", M)
