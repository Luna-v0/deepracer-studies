"""Small CSG toolkit on top of Blender mesh booleans (Blender 5.2, headless). All inputs in mm; meshes are built in mm and
scaled to metres only at placement/export time. Solids are closed meshes built from primitives; booleans use the EXACT solver."""
import bpy, bmesh, math
from mathutils import Vector, Matrix

_n = [0]


def _name(prefix):
    _n[0] += 1
    return f"{prefix}_{_n[0]:04d}"


def mesh_object(name, verts, faces, collection=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata([Vector(v) for v in verts], [], faces)
    me.validate(verbose=False)
    me.update()
    o = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(o)
    return o


def box(x0, x1, y0, y1, z0, z1, name="box", collection=None):
    """Axis-aligned box (any order of bounds)."""
    x0, x1 = sorted((x0, x1)); y0, y1 = sorted((y0, y1)); z0, z1 = sorted((z0, z1))
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return mesh_object(_name(name), v, f, collection)


def prism_xy(poly, z0, z1, name="prism", collection=None):
    """Polygon in XY (counter-clockwise), extruded from z0 to z1."""
    n = len(poly)
    v = [(x, y, z0) for x, y in poly] + [(x, y, z1) for x, y in poly]
    f = [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
    for i in range(n):
        j = (i + 1) % n
        f.append((i, j, n + j, n + i))
    return mesh_object(_name(name), v, f, collection)


def prism_xz(poly, y0, y1, name="prismxz", collection=None):
    """Polygon in XZ (counter-clockwise when viewed from +Y... we just build it and fix normals), extruded from y0 to y1."""
    n = len(poly)
    v = [(x, y0, z) for x, z in poly] + [(x, y1, z) for x, z in poly]
    f = [tuple(range(n)), tuple(reversed(range(n, 2 * n)))]
    for i in range(n):
        j = (i + 1) % n
        f.append((i, n + i, n + j, j))
    o = mesh_object(_name(name), v, f, collection)
    recalc_normals(o)
    return o


def prism_yz(poly, x0, x1, name="prismyz", collection=None):
    n = len(poly)
    v = [(x0, y, z) for y, z in poly] + [(x1, y, z) for y, z in poly]
    f = [tuple(range(n)), tuple(reversed(range(n, 2 * n)))]
    for i in range(n):
        j = (i + 1) % n
        f.append((i, n + i, n + j, j))
    o = mesh_object(_name(name), v, f, collection)
    recalc_normals(o)
    return o


def cylinder(cx, cy, z0, z1, d, name="cyl", n=48, collection=None, axis="z"):
    """Cylinder along z (default) or x/y: for axis 'x' the args are (cy, cz, x0, x1); for 'y' (cx, cz, y0, y1)."""
    r = d / 2
    ring = [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n)) for i in range(n)]
    if axis == "z":
        v = [(cx + a, cy + b, z0) for a, b in ring] + [(cx + a, cy + b, z1) for a, b in ring]
    elif axis == "x":
        v = [(z0, cx + a, cy + b) for a, b in ring] + [(z1, cx + a, cy + b) for a, b in ring]
    else:
        v = [(cx + a, z0, cy + b) for a, b in ring] + [(cx + a, z1, cy + b) for a, b in ring]
    f = [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
    for i in range(n):
        j = (i + 1) % n
        f.append((i, j, n + j, n + i))
    o = mesh_object(_name(name), v, f, collection)
    recalc_normals(o)
    return o


def recalc_normals(o):
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(o.data)
    bm.free()
    o.data.update()


def concat(objs, name="concat"):
    """Concatenate several (disjoint) meshes into one object without booleans. Removes the inputs."""
    bm = bmesh.new()
    for o in objs:
        bm.from_mesh(o.data)
    me = bpy.data.meshes.new(_name(name))
    bm.to_mesh(me)
    bm.free()
    out = bpy.data.objects.new(me.name, me)
    objs[0].users_collection[0].objects.link(out)
    for o in objs:
        bpy.data.objects.remove(o, do_unlink=True)
    return out


def offset_convex(poly, d):
    """Offset a convex CCW polygon inward by d (d>0) / outward (d<0); d may be a per-edge list. Returns a new polygon."""
    n = len(poly)
    ds = d if isinstance(d, (list, tuple)) else [d] * n
    lines = []
    for i in range(n):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % n]
        ex, ey = x1 - x0, y1 - y0
        L = math.hypot(ex, ey)
        nx, ny = -ey / L, ex / L      # inward normal for CCW
        lines.append((nx, ny, nx * x0 + ny * y0 + ds[i]))   # n.p = c
    out = []
    for i in range(n):
        a1, b1, c1 = lines[(i - 1) % n]
        a2, b2, c2 = lines[i]
        det = a1 * b2 - a2 * b1
        if abs(det) < 1e-9:
            out.append(poly[i]); continue
        x = (c1 * b2 - c2 * b1) / det
        y = (a1 * c2 - a2 * c1) / det
        out.append((x, y))
    return out


def _bool(target, tool, op, keep_tool=False):
    m = target.modifiers.new("b", "BOOLEAN")
    m.operation = op
    m.object = tool
    try:
        m.solver = "EXACT"
    except Exception:
        pass
    try:
        m.use_self = False
        m.use_hole_tolerant = True
    except Exception:
        pass
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.modifier_apply(modifier=m.name)
    if not keep_tool:
        bpy.data.objects.remove(tool, do_unlink=True)
    return target


FAILED = []


def safe_bool(target, tool, op, keep_tool=False, label=""):
    """Boolean with a guard: if the result is empty or loses >95 % of its volume on a DIFFERENCE/UNION, restore and record."""
    before = target.data.copy()
    v0 = volume_mm3(target)
    _bool(target, tool, op, keep_tool=True)
    v1 = volume_mm3(target)
    bad = len(target.data.vertices) == 0 or (op != "INTERSECT" and v1 < 0.05 * v0)
    if bad:
        old = target.data
        target.data = before
        bpy.data.meshes.remove(old)
        FAILED.append((label or tool.name, op, v0, v1))
        print(f"[csg] boolean {op} with {tool.name} ({label}) FAILED (vol {v0:.0f} -> {v1:.0f}); restored", flush=True)
    else:
        bpy.data.meshes.remove(before)
    if not keep_tool:
        bpy.data.objects.remove(tool, do_unlink=True)
    return target


def difference_each(target, tools, label=""):
    """One guarded DIFFERENCE per tool (tools may overlap each other)."""
    for t in tools:
        safe_bool(target, t, "DIFFERENCE", label=label or t.name)
    return target


def union(target, tool, keep_tool=False):
    return _bool(target, tool, "UNION", keep_tool)


def difference(target, tool, keep_tool=False):
    return _bool(target, tool, "DIFFERENCE", keep_tool)


def intersect(target, tool, keep_tool=False):
    return _bool(target, tool, "INTERSECT", keep_tool)


def join_union_all(objs, name="union"):
    """Union a list of solids into one object (sequential booleans)."""
    base = objs[0]
    for o in objs[1:]:
        union(base, o)
    base.name = name
    return base


def copy_obj(o, name=None):
    c = o.copy()
    c.data = o.data.copy()
    if name:
        c.name = name
    for col in o.users_collection:
        col.objects.link(c)
    return c


def mirror_y(o):
    """Return a mirrored copy about the XZ plane (Y -> -Y) with correct normals."""
    c = copy_obj(o, o.name + "_m")
    bm = bmesh.new()
    bm.from_mesh(c.data)
    for v in bm.verts:
        v.co.y = -v.co.y
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(c.data)
    bm.free()
    return c


def transform_mesh(o, M):
    """Bake a Matrix into the mesh data (vertices), leaving the object matrix identity."""
    bm = bmesh.new()
    bm.from_mesh(o.data)
    for v in bm.verts:
        v.co = M @ v.co
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(o.data)
    bm.free()
    o.data.update()


def gable_box(x0, x1, y0, y1, z0, z1, gable_axis, gable_dir, run, name="gbox", collection=None):
    """A box cutter for an opening in a wall, with a 45-degree gable on one end so the opening has no flat bridge when printed.
    gable_axis: 'z' (the gable is added at the +z or -z end of the box, rising along z over 'run'); gable_dir +1/-1.
    The gable's ridge runs along the wall's thickness axis; 'run' = half the opening span across which the roof slopes."""
    b = box(x0, x1, y0, y1, z0, z1, name, collection)
    if gable_axis == "z":
        # the opening spans (x0..x1) or (y0..y1) across; we make the roof a triangle over the wider in-wall direction
        if (x1 - x0) >= (y1 - y0):
            # wall is thin in y; triangle in XZ
            if gable_dir > 0:
                tri = [(x0, z1), (x1, z1), ((x0 + x1) / 2, z1 + run)]
            else:
                tri = [(x0, z0), ((x0 + x1) / 2, z0 - run), (x1, z0)]
            t = prism_xz(tri, y0, y1, name + "_g", collection)
        else:
            if gable_dir > 0:
                tri = [(y0, z1), (y1, z1), ((y0 + y1) / 2, z1 + run)]
            else:
                tri = [(y0, z0), ((y0 + y1) / 2, z0 - run), (y1, z0)]
            t = prism_yz(tri, x0, x1, name + "_g", collection)
        union(b, t)
    elif gable_axis == "x":
        # gable along x (print direction = x), triangle in XY or XZ
        if (z1 - z0) >= (y1 - y0):
            if gable_dir > 0:
                tri = [(x1, z0), (x1 + run, (z0 + z1) / 2), (x1, z1)]
            else:
                tri = [(x0, z0), (x0, z1), (x0 - run, (z0 + z1) / 2)]
            t = prism_xz(tri, y0, y1, name + "_g", collection)
        else:
            if gable_dir > 0:
                tri = [(x1, y0), (x1, y1), (x1 + run, (y0 + y1) / 2)]
            else:
                tri = [(x0, y0), (x0 - run, (y0 + y1) / 2), (x0, y1)]
            t = prism_xy(tri, z0, z1, name + "_g", collection)
        union(b, t)
    return b


def bbox(o):
    xs = [v.co.x for v in o.data.vertices]; ys = [v.co.y for v in o.data.vertices]; zs = [v.co.z for v in o.data.vertices]
    return (min(xs), max(xs)), (min(ys), max(ys)), (min(zs), max(zs))


def volume_mm3(o):
    bm = bmesh.new()
    bm.from_mesh(o.data)
    v = bm.calc_volume(signed=True)
    bm.free()
    return abs(v)


def cleanup(o, dist=1e-3):
    """Merge coincident vertices and drop degenerate faces left by the booleans."""
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=dist)
    bmesh.ops.dissolve_degenerate(bm, dist=dist, edges=bm.edges)
    bad = [e for e in bm.edges if not e.is_manifold]
    if bad:
        try:
            bmesh.ops.holes_fill(bm, edges=bad, sides=8)
        except Exception:
            pass
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(o.data)
    bm.free()
    o.data.update()


def is_manifold(o):
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bad = sum(1 for e in bm.edges if not e.is_manifold)
    bm.free()
    return bad == 0, bad


def plane_split_x(o, x, keep):
    """Cut a closed mesh by the plane X = x with bmesh bisect and cap the cut (robust where a boolean with a box is not).
    keep = 'above' keeps X > x, 'below' keeps X < x. Returns o (modified in place)."""
    bm = bmesh.new()
    bm.from_mesh(o.data)
    geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
    res = bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-4, plane_co=(x, 0, 0), plane_no=(1, 0, 0),
                                 clear_outer=(keep == "below"), clear_inner=(keep == "above"))
    cut_edges = [e for e in res["geom_cut"] if isinstance(e, bmesh.types.BMEdge)]
    if cut_edges:
        try:
            bmesh.ops.edgenet_fill(bm, edges=cut_edges)
        except Exception:
            try:
                bmesh.ops.holes_fill(bm, edges=cut_edges, sides=0)
            except Exception:
                pass
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(o.data)
    bm.free()
    o.data.update()
    return o
