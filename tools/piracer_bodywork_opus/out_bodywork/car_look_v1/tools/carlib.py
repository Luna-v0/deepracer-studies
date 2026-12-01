"""car_look_v1 (Opus) shared library, runs inside Blender 5.2 (CPU). Vehicle frame V of the model: base_link = rear axle centre on the
ground, x forward, y left, z up; everything here is in mm (the model scene is in metres: x 1000 on the way in, x 0.001 on the way out).
Pieces: monotone profiles (PCHIP) + their disc erosion (inner walls), rounded-polygon sections, lofts, prisms, Manifold/Exact booleans
with material transfer, camera-pyramid solids, car extraction (classes as styled_v1's classify()), surface sampling, binary STL.
Loft/prism helpers follow styled_v1/styled_geom.py (copied idea: station = (x, [(y, z)...]), quads + caps)."""
import math, struct, os
import numpy as np
import bpy, bmesh
from mathutils import Vector, Matrix

LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    LOG.append(s)
    print("[carlook]", s, flush=True)


# ------------------------------------------------------------------------------------------------------------------ profiles
def pchip(pts):
    """Monotone cubic through control points [(x, y), ...] (x strictly increasing). Returns f(x) (numpy-vectorised, clamped ends)."""
    xk = np.array([p[0] for p in pts], float); yk = np.array([p[1] for p in pts], float)
    n = len(xk)
    if n == 1:
        return lambda x: np.full_like(np.asarray(x, float), yk[0])
    h = np.diff(xk); d = np.diff(yk) / h
    m = np.zeros(n)
    for i in range(1, n - 1):
        if d[i - 1] * d[i] <= 0:
            m[i] = 0.0
        else:
            w1 = 2 * h[i] + h[i - 1]; w2 = h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    m[0] = d[0] if n == 2 else 0.5 * d[0]
    m[-1] = d[-1] if n == 2 else 0.5 * d[-1]

    def f(x):
        x = np.asarray(x, float); xc = np.clip(x, xk[0], xk[-1])
        i = np.clip(np.searchsorted(xk, xc) - 1, 0, n - 2)
        t = (xc - xk[i]) / h[i]
        h00 = 2 * t ** 3 - 3 * t ** 2 + 1; h10 = t ** 3 - 2 * t ** 2 + t; h01 = -2 * t ** 3 + 3 * t ** 2; h11 = t ** 3 - t ** 2
        return h00 * yk[i] + h10 * h[i] * m[i] + h01 * yk[i + 1] + h11 * h[i] * m[i + 1]
    return f


def as_fn(v):
    if callable(v):
        return v
    if isinstance(v, (list, tuple)) and len(v) and isinstance(v[0], (list, tuple)):
        return pchip(v)
    c = float(v)
    return lambda x: np.full_like(np.asarray(x, float), c)


def dilate(fn, x0, x1, t, step=0.25):
    """Disc dilation of the region under y = fn(x), x in [x0, x1], by t: defined on [x0 - t, x1 + t] (rounded growth past the ends)."""
    xs = np.arange(x0 - t, x1 + t + step * 0.5, step)
    src = np.arange(x0, x1 + step * 0.5, step); ys = fn(src)
    out = np.full_like(xs, -np.inf)
    for j, xp in enumerate(src):
        dx = xs - xp
        m = np.abs(dx) <= t
        cand = np.where(m, ys[j] + np.sqrt(np.maximum(t * t - dx * dx, 0.0)), -np.inf)
        out = np.maximum(out, cand)
    return lambda x: np.interp(np.asarray(x, float), xs, out)


def erode(fn, x0, x1, t, step=0.25):
    """Disc erosion of the region under y = fn(x) on [x0, x1] by radius t (the inner wall of a top line / plan line at a true
    perpendicular thickness t). Returns a sampled function."""
    if t <= 0:
        return fn
    xs = np.arange(x0, x1 + step * 0.5, step)
    ys = fn(xs)
    k = int(math.ceil(t / step))
    out = np.full_like(ys, np.inf)
    for j in range(-k, k + 1):
        dx = j * step
        if abs(dx) > t:
            continue
        sh = np.roll(ys, -j)
        valid = np.ones_like(ys, bool)
        if j > 0:
            valid[-j:] = False
        elif j < 0:
            valid[:-j] = False
        cand = np.where(valid, sh - math.sqrt(max(t * t - dx * dx, 0.0)), np.inf)
        out = np.minimum(out, cand)
    return lambda x: np.interp(np.asarray(x, float), xs, out)


# ------------------------------------------------------------------------------------------------------------------ sections
def rounded_polygon(verts, radii, k_arc=6, k_edge=3):
    """Convex CCW polygon (list of (y, z)) with a fillet of radius r at each vertex; fixed point count = n * (k_arc + 1 + k_edge)."""
    n = len(verts); V = [np.array(v, float) for v in verts]
    arcs = []
    for i in range(n):
        A = V[i - 1]; P = V[i]; B = V[(i + 1) % n]
        u = A - P; lu = np.linalg.norm(u); w = B - P; lw = np.linalg.norm(w)
        r = float(radii[i])
        if lu < 1e-6 or lw < 1e-6 or r <= 0.05:
            arcs.append([P.copy() for _ in range(k_arc + 1)]); continue
        u /= lu; w /= lw
        ang = math.acos(max(-1.0, min(1.0, float(u @ w)))); half = ang / 2
        if half < 1e-3 or abs(half - math.pi / 2) < 1e-4 and False:
            arcs.append([P.copy() for _ in range(k_arc + 1)]); continue
        d = r / math.tan(half)
        dmax = 0.48 * min(lu, lw)
        if d > dmax:
            d = dmax; r = d * math.tan(half)
        T1 = P + u * d; T2 = P + w * d
        bis = u + w; bis /= np.linalg.norm(bis)
        Cc = P + bis * (r / math.sin(half))
        a1 = math.atan2(T1[1] - Cc[1], T1[0] - Cc[0]); a2 = math.atan2(T2[1] - Cc[1], T2[0] - Cc[0])
        da = (a2 - a1 + math.pi) % (2 * math.pi) - math.pi
        arcs.append([Cc + r * np.array([math.cos(a1 + da * s), math.sin(a1 + da * s)]) for s in np.linspace(0, 1, k_arc + 1)])
    out = []
    for i in range(n):
        out += arcs[i]
        a = arcs[i][-1]; b = arcs[(i + 1) % n][0]
        for s in np.linspace(0, 1, k_edge + 2)[1:-1]:
            out.append(a + (b - a) * s)
    return [(float(p[0]), float(p[1])) for p in out]


def box_section(wb, wt, zb, zt, rb, rt, yc=0.0, k_arc=6, k_edge=3):
    """Trapezoid section: half-width wb at the bottom zb, wt at the top zt, bottom/top corner radii, centred at y = yc."""
    zt = max(zt, zb + 0.5)
    verts = [(yc - wb, zb), (yc + wb, zb), (yc + wt, zt), (yc - wt, zt)]
    return rounded_polygon(verts, [rb, rb, rt, rt], k_arc, k_edge)


# ------------------------------------------------------------------------------------------------------------------ mesh objects
def get_col(name):
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name); bpy.context.scene.collection.children.link(c)
    return c


def mesh_obj(name, verts, faces, col, mat=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(f) for f in faces])
    me.update()
    o = bpy.data.objects.new(name, me)
    col.objects.link(o)
    if mat is not None:
        o.data.materials.append(mat)
    fix_normals(o)
    o.hide_render = True
    return o


def fix_normals(o):
    bm = bmesh.new(); bm.from_mesh(o.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if bm.calc_volume(signed=True) < 0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bm.to_mesh(o.data); bm.free(); o.data.update()


def loft(name, stations, col, mat=None):
    """stations: [(x, [(y, z), ...]), ...] (same point count, CCW in (y, z)). Closed solid: quads + two n-gon caps."""
    n = len(stations[0][1]); m = len(stations)
    verts = []
    for x, sec in stations:
        assert len(sec) == n
        verts += [(x, y, z) for y, z in sec]
    faces = []
    for i in range(m - 1):
        for j in range(n):
            k = (j + 1) % n
            faces.append((i * n + j, i * n + k, (i + 1) * n + k, (i + 1) * n + j))
    faces.append(tuple(range(n)))
    faces.append(tuple(reversed(range((m - 1) * n, m * n))))
    return mesh_obj(name, verts, faces, col, mat)


def loft_along(name, axis, stations, col, mat=None):
    """Like loft() but the stations run along 'y' or 'z' (sections in the other two axes, listed as (a, b) = (x, z) for axis y,
    (x, y) for axis z)."""
    n = len(stations[0][1]); m = len(stations)
    verts = []
    for s, sec in stations:
        for a, b in sec:
            verts.append((a, s, b) if axis == "y" else (a, b, s))
    faces = []
    for i in range(m - 1):
        for j in range(n):
            k = (j + 1) % n
            faces.append((i * n + j, i * n + k, (i + 1) * n + k, (i + 1) * n + j))
    faces.append(tuple(range(n)))
    faces.append(tuple(reversed(range((m - 1) * n, m * n))))
    return mesh_obj(name, verts, faces, col, mat)


def prism(name, axis, poly, a0, a1, col, mat=None):
    """Polygon (2-D, any winding) extruded along axis 'x' (poly in (y, z)), 'y' (poly in (x, z)) or 'z' (poly in (x, y)) from a0 to a1."""
    n = len(poly)
    verts = []
    for a in (a0, a1):
        for p, q in poly:
            verts.append((a, p, q) if axis == "x" else (p, a, q) if axis == "y" else (p, q, a))
    faces = [tuple(range(n)), tuple(range(n, 2 * n))]
    for j in range(n):
        k = (j + 1) % n
        faces.append((j, k, n + k, n + j))
    return mesh_obj(name, verts, faces, col, mat)


def box(name, x0, x1, y0, y1, z0, z1, col, mat=None):
    return prism(name, "z", [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], z0, z1, col, mat)


def cylinder(name, axis, c, r, a0, a1, col, mat=None, seg=48):
    """Circular prism; c = centre in the two other axes."""
    poly = [(c[0] + r * math.cos(2 * math.pi * i / seg), c[1] + r * math.sin(2 * math.pi * i / seg)) for i in range(seg)]
    return prism(name, axis, poly, a0, a1, col, mat)


def superellipse(cx, cz, ax, az, n=2.5, seg=64, z_floor=None):
    """Closed (x, z) polygon of a superellipse; if z_floor is given the lower half is replaced by a flat floor at z_floor."""
    pts = []
    for i in range(seg):
        t = 2 * math.pi * i / seg
        c, s = math.cos(t), math.sin(t)
        x = cx + ax * np.sign(c) * abs(c) ** (2.0 / n); z = cz + az * np.sign(s) * abs(s) ** (2.0 / n)
        if z_floor is not None and s < 0:
            continue
        pts.append((x, z))
    if z_floor is not None:
        pts = [(cx + ax, cz)] + [p for p in pts if p[1] > cz + 1e-9] + [(cx - ax, cz)]
        pts = pts + [(cx - ax, z_floor), (cx + ax, z_floor)]
    return pts


# ------------------------------------------------------------------------------------------------------------------ booleans
FAILED = []


def _apply(o, md):
    dg = bpy.context.evaluated_depsgraph_get()
    oe = o.evaluated_get(dg)
    me = bpy.data.meshes.new_from_object(oe)
    o.modifiers.remove(md)
    old = o.data; o.data = me
    bpy.data.meshes.remove(old)
    return o


def is_manifold(o):
    bm = bmesh.new(); bm.from_mesh(o.data)
    bad = sum(1 for e in bm.edges if not e.is_manifold)
    vol = bm.calc_volume(signed=True)
    bm.free()
    return bad == 0, bad, vol


def boolean(o, tool, op, keep_tool=False, solver="MANIFOLD"):
    """o := o (op) tool, materials transferred from the tool. Falls back to EXACT if the Manifold result is empty / not closed."""
    snap = o.data.copy()
    md = o.modifiers.new("bool", "BOOLEAN"); md.operation = op; md.object = tool; md.solver = solver
    md.material_mode = "TRANSFER"
    tool.hide_viewport = False
    _apply(o, md)
    ok, bad, vol = is_manifold(o)
    if (not ok or len(o.data.polygons) == 0) and solver == "MANIFOLD":
        log(f"boolean {op} {o.name} x {tool.name}: manifold solver gave bad={bad} faces={len(o.data.polygons)}; retry EXACT")
        old = o.data; o.data = snap
        bpy.data.meshes.remove(old)
        md = o.modifiers.new("bool", "BOOLEAN"); md.operation = op; md.object = tool; md.solver = "EXACT"
        md.material_mode = "TRANSFER"
        _apply(o, md)
        ok, bad, vol = is_manifold(o)
        if not ok:
            FAILED.append(f"{op} {o.name} x {tool.name}: bad edges {bad}")
            log("  EXACT also not closed: bad", bad)
    else:
        bpy.data.meshes.remove(snap)
    if os.environ.get("CL_DEBUG") and o.name.endswith("_shell"):
        C = np.array([p.center[:] for p in o.data.polygons]); A_ = np.array([p.area for p in o.data.polygons])
        m = (np.abs(C[:, 1]) < 64) & (C[:, 2] > 95) & (C[:, 2] < 150) & (C[:, 0] > 247.95)
        log(f"DBG {op} {tool.name}: proud faces in the windshield zone: {int(m.sum())}, area {A_[m].sum():.0f}")
    if not keep_tool:
        bpy.data.objects.remove(tool, do_unlink=True)
    return o


def union_all(name, objs):
    base = objs[0]; base.name = name
    for t in objs[1:]:
        boolean(base, t, "UNION")
    return base


def clean(o, dist=0.03):
    """Weld vertices closer than dist and dissolve the degenerate slivers the booleans leave (so the STL is watertight as a FILE,
    not only in Blender's vertex topology). Returns (non-manifold edges after, volume change mm3)."""
    bm = bmesh.new(); bm.from_mesh(o.data)
    v0 = bm.calc_volume(signed=True)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=dist)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=dist)
    bad = sum(1 for e in bm.edges if not e.is_manifold)
    v1 = bm.calc_volume(signed=True)
    bm.to_mesh(o.data); bm.free(); o.data.update()
    return bad, v1 - v0


def copy_obj(o, name, col=None):
    c = o.copy(); c.data = o.data.copy(); c.name = name
    (col or o.users_collection[0]).objects.link(c)
    return c


def volume_mm3(o):
    return is_manifold(o)[2]


def bbox(o):
    V = np.array([v.co[:] for v in o.data.vertices])
    return V.min(0), V.max(0)


def mesh_arrays(o, world=False):
    me = o.data
    me.calc_loop_triangles()
    V = np.array([v.co[:] for v in me.vertices], float)
    if world:
        M = np.array(o.matrix_world)
        V = V @ M[:3, :3].T + M[:3, 3]
    T = np.array([t.vertices[:] for t in me.loop_triangles], int)
    return V, T


def transform_mesh(o, M):
    o.data.transform(M); o.data.update()


# ------------------------------------------------------------------------------------------------------------------ materials
def srgb2lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def mat(name, rgb, rough=0.5, metal=0.0, emit=0.0, alpha=1.0, coat=0.0, spec=None):
    m = bpy.data.materials.get(name)
    if m is None:
        m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    try:
        b.inputs["Coat Weight"].default_value = coat
        if spec is not None:
            b.inputs["Specular IOR Level"].default_value = spec
    except Exception:
        pass
    if emit > 0:
        b.inputs["Emission Color"].default_value = (*rgb, 1)
        b.inputs["Emission Strength"].default_value = emit
    if alpha < 1:
        b.inputs["Alpha"].default_value = alpha
    m.diffuse_color = (*rgb, 1)
    return m


# ------------------------------------------------------------------------------------------------------------------ camera pyramid
def cam_frame(A):
    """Optical axis d, camera right r, camera up u (from the model's camera_link when known, else from the pitch)."""
    if "cam_d" in A:
        d = np.array(A["cam_d"], float); r = np.array(A["cam_r"], float); u = np.cross(r, d)
        return d, r, u / np.linalg.norm(u)
    p = math.radians(A["cam_pitch_deg"])
    d = np.array([math.cos(p), 0.0, -math.sin(p)])
    r = np.array([0.0, -1.0, 0.0])        # camera right (looking +x)
    u = np.cross(r, d)                    # camera up
    return d, r, u


def pyramid_planes(A, h_deg, v_up_deg, v_dn_deg):
    """Outward unit normals of the 4 side planes of the view pyramid (right, top, left, bottom) through the apex."""
    d, r, u = cam_frame(A)
    th, tu, tdn = math.tan(math.radians(h_deg)), math.tan(math.radians(v_up_deg)), math.tan(math.radians(v_dn_deg))
    ns = [r - th * d, u - tu * d, -r - th * d, -u - tdn * d]
    return [n / np.linalg.norm(n) for n in ns]


def pyramid_section(A, X, planes, off):
    """Corners (y, z) of the pyramid's cross-section at x = X, each side plane offset outward by off (mm)."""
    apex = np.array(A["lens"])
    pts = []
    for i in range(4):
        n1 = planes[i]; n2 = planes[(i + 1) % 4]
        # n . (p - apex) = off  with p = (X, y, z)
        M = np.array([[n1[1], n1[2]], [n2[1], n2[2]]])
        rhs = np.array([off + n1 @ apex - n1[0] * X, off + n2 @ apex - n2[0] * X])
        y, z = np.linalg.solve(M, rhs)
        pts.append((float(y), float(z)))
    return pts


def pyramid_solid(name, A, x0, x1, h_deg, v_up_deg, v_dn_deg, col, mat=None, off=0.0, apex_back=0.0):
    """Prismatoid between the pyramid's sections at x0 and x1 (off > 0: the outward-offset pyramid; apex_back moves the apex back
    along the optical axis first, for a slightly larger cutter)."""
    Ab = dict(A)
    d, _, _ = cam_frame(A)
    Ab["lens"] = (np.array(A["lens"]) - apex_back * d).tolist()
    planes = pyramid_planes(Ab, h_deg, v_up_deg, v_dn_deg)
    s0 = pyramid_section(Ab, x0, planes, off); s1 = pyramid_section(Ab, x1, planes, off)
    # sections are (y, z) in order right, top, left, bottom corners: make CCW in (y, z)
    def ccw(s):
        a = sum(s[i][0] * s[(i + 1) % 4][1] - s[(i + 1) % 4][0] * s[i][1] for i in range(4))
        return s if a > 0 else list(reversed(s))
    return loft(name, [(x0, ccw(s0)), (x1, ccw(s1))], col, mat)


# ------------------------------------------------------------------------------------------------------------------ car extraction
FRAGILE_PREFIX = ("Pi_", "Raspberry_Pi", "HAT_", "Waveshare", "GPIO_pin", "Camera_", "CSI_", "Plug_JR", "Jumper_housing", "Balance_JST")
TUB_PREFIX = ("LiPo", "Battery_", "ESC_", "Steering_servo")
TYRE_PREFIX = ("Tyre_", "Rim_", "Axle_")
EXCLUDE_PREFIX = ("COLLISION_", "Studio", "Exploded", "Label", "Guide", "anchor_", "Fill_", "Key_", "Rim_strip")
EXCLUDE_COLL = ("90_COLLISION", "99_STUDIO", "Exploded_guides", "03_LINKS_ANCHORS_AND_ESTIMATES")


def classify(o):
    """As styled_v1 (build_bodywork.classify), plus: the CSI ribbon is fragile (the brief), other cables are 'cable'."""
    n = o.name; cols = [c.name for c in o.users_collection]
    if o.type not in ("MESH", "CURVE"):
        return None
    if any(c in EXCLUDE_COLL for c in cols) or n.startswith(EXCLUDE_PREFIX):
        return None
    if n.startswith("CSI_"):
        return "fragile"
    if "Wiring_documented_nets" in cols and o.type == "CURVE":
        return "cable"
    if n.startswith(FRAGILE_PREFIX) or "Jumper_housing" in n:
        return "fragile"
    if n.startswith(TUB_PREFIX):
        return "tub"
    if n.startswith(TYRE_PREFIX):
        return "tyre"
    if n.startswith("PiMount"):
        return "mount"
    return "hard"


def sample_tris(V, T, spacing, rng):
    if len(T) == 0:
        return V.copy()
    a = V[T[:, 0]]; b = V[T[:, 1]]; c = V[T[:, 2]]
    ar = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    tot = ar.sum()
    n = int(min(400000, max(len(T), tot / (spacing * spacing))))
    idx = rng.choice(len(T), size=n, p=ar / tot) if tot > 0 else np.zeros(0, int)
    r1 = np.sqrt(rng.random(n)); r2 = rng.random(n)
    P = (1 - r1)[:, None] * a[idx] + (r1 * (1 - r2))[:, None] * b[idx] + (r1 * r2)[:, None] * c[idx]
    return np.vstack([V, P])


def extract_car(spacing=1.5, seed=3):
    """Every classified object of the open model: world triangles (mm) and surface samples."""
    dg = bpy.context.evaluated_depsgraph_get()
    rng = np.random.default_rng(seed)
    objs = {}
    for o in bpy.data.objects:
        cls = classify(o)
        if cls is None:
            continue
        try:
            oe = o.evaluated_get(dg); me = oe.to_mesh()
        except Exception:
            continue
        if me is None or len(me.vertices) == 0:
            oe.to_mesh_clear(); continue
        me.calc_loop_triangles()
        M = np.array(oe.matrix_world)
        V = np.array([v.co[:] for v in me.vertices], float) @ M[:3, :3].T * 1000 + M[:3, 3] * 1000
        T = np.array([t.vertices[:] for t in me.loop_triangles], int)
        oe.to_mesh_clear()
        S = sample_tris(V, T, spacing, rng)
        objs[o.name] = dict(cls=cls, V=V, T=T, S=S, lo=V.min(0), hi=V.max(0))
    return objs


# ------------------------------------------------------------------------------------------------------------------ STL
def write_stl(path, V, T):
    with open(path, "wb") as f:
        f.write(b"car_look_v1 opus".ljust(80, b" "))
        f.write(struct.pack("<I", len(T)))
        a = V[T[:, 0]]; b = V[T[:, 1]]; c = V[T[:, 2]]
        n = np.cross(b - a, c - a); ln = np.linalg.norm(n, axis=1); ln[ln == 0] = 1; n = n / ln[:, None]
        rec = np.zeros(len(T), dtype=[("n", "<f4", 3), ("a", "<f4", 3), ("b", "<f4", 3), ("c", "<f4", 3), ("x", "<u2")])
        rec["n"] = n; rec["a"] = a; rec["b"] = b; rec["c"] = c
        f.write(rec.tobytes())
