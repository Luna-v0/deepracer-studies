"""Car-body geometry for the car-look concepts (Fable, 2026-11-04). mm, body frame B (plate top centre, X fwd, Y left, Z up).
A body = a loft of closed car cross-sections (rocker, side, shoulder chamfer, pillar with tumblehome, roof corner) whose parameters are
functions of X; the void is the per-edge miter offset of the same sections. Helpers for wheel arches (convex hull of the strict tyre
envelope, dilated), louvred windows, lights, grooves and tongue rings. Imported by build_carlook.py inside Blender."""
import math
import numpy as np
import bodywork_csg as C
import styled_geom as S

NR = 3   # points on the roof-corner ellipse (constant so every station has the same count)


def smooth(t):
    return S.smoothstep(t)


def lerp(a, b, t):
    return a + (b - a) * t


def ramp(x, x0, x1, a, b):
    """a for x<=x0, b for x>=x1, smoothstep between."""
    if x1 == x0:
        return b if x >= x1 else a
    return lerp(a, b, smooth((x - x0) / (x1 - x0)))


def end_round(x, x_end, L, ratio, sign):
    """Plan/elevation rounding factor near an end: 1 away from the end, falling along a quarter ellipse to 'ratio' at the end.
    sign +1: the end is the +X end (x_end is the max), -1: the -X end."""
    d = (x_end - x) * sign
    if d >= L:
        return 1.0
    d = max(0.0, d)
    f = math.sqrt(max(0.0, 1.0 - ((L - d) / L) ** 2))      # 1 at d=L, 0 at d=0
    return ratio + (1.0 - ratio) * f


# ----------------------------------------------------------------------------------------------------------------------- sections
def half_profile(W, zb, rb, zsh, Wg, zbelt, Wgt, zroof, rry, rrz):
    """Left half (y >= 0) of the section from the rocker bottom corner to the roof edge. Constant point count (6 + NR)."""
    rb = min(rb, 0.45 * (zsh - zb), 0.45 * W)
    rry = min(rry, 0.9 * Wgt); rrz = min(rrz, 0.45 * (zroof - zbelt))
    pts = [(W - rb, zb), (W, zb + rb), (W, zsh), (Wg, zbelt), (Wgt, zroof - rrz)]
    for i in range(1, NR + 1):
        a = (math.pi / 2) * i / (NR + 1)
        pts.append((Wgt - rry + rry * math.cos(a), zroof - rrz + rrz * math.sin(a)))
    pts.append((Wgt - rry, zroof))
    return pts


def section(params):
    """Closed section (y, z): the left half from the rocker bottom corner to the roof edge, then its mirror back to the rocker (the
    bottom and the roof are single edges: no collinear centre vertices, so the per-edge miter offset is well defined)."""
    left = half_profile(**params)
    return left + [(-y, z) for (y, z) in reversed(left)]


def section_offsets(n_left, t_side, t_roof, bottom_out=5.0):
    """Per-edge inward offsets for a section() loop of 2*n_left points. Edge i runs from point i to i+1: 0..3 rocker chamfer, side,
    shoulder, pillar (t_side); 4..2*n_left-6 roof corner + roof (t_roof); the mirrored pillar/shoulder/side/rocker (t_side); the last
    edge is the open bottom (offset outward by bottom_out)."""
    n = 2 * n_left
    d = [t_side] * n
    for i in range(4, 2 * n_left - 5):
        d[i] = t_roof
    d[n - 1] = -bottom_out
    return d


def offset_loop(loop, d):
    """Per-edge offset of a closed polygon (miter), positive = inward for a CCW loop (same formula as C.offset_convex; works for mildly
    non-convex loops like the car section)."""
    return C.offset_convex(loop, d)


def is_ccw(loop):
    a = 0.0
    for (x0, y0), (x1, y1) in zip(loop, loop[1:] + loop[:1]):
        a += x0 * y1 - x1 * y0
    return a > 0


def inner_params(p, t_side, t_roof, bottom_out=5.0):
    """Section parameters of the surface offset inward by t_side (sides, shoulder, pillar, rocker) and t_roof (roof); the open bottom
    is lowered by bottom_out. The shoulder and rocker chamfers are shifted so their perpendicular thickness is exactly t_side; the roof
    corner ellipse is concentric with its radii reduced by (t_side, t_roof). Negative t = outward. Same topology as the outer section,
    so the loft stays smooth (no miter jumps)."""
    k = (math.sqrt(2.0) - 1.0) * t_side
    return dict(W=p["W"] - t_side, zb=p["zb"] - bottom_out, rb=p["rb"] + bottom_out + k, zsh=p["zsh"] + k, Wg=p["Wg"] - t_side,
                zbelt=p["zbelt"] + k, Wgt=p["Wgt"] - t_side, zroof=p["zroof"] - t_roof, rry=max(0.5, p["rry"] - t_side), rrz=max(0.5, p["rrz"] - t_roof))


def body_loft(name, x0, x1, pfun, col, step=2.5, inner=None, extra_x=()):
    """Loft of section(pfun(x)) from x0 to x1. inner=(t_side, t_roof) lofts the inward-offset surface (the void, a tongue, a band)."""
    xs = sorted(set([x0, x1] + list(S.xs_between(x0, x1, step)) + [x for x in extra_x if x0 < x < x1]))
    keep = [xs[0]]
    for x in xs[1:]:
        if x - keep[-1] >= 0.3:
            keep.append(x)
    if keep[-1] != x1:
        keep[-1] = x1
    st = []
    for x in keep:
        p = pfun(x)
        if inner is not None:
            p = inner_params(p, inner[0], inner[1])
        loop = section(p)
        if not is_ccw(loop):
            loop = list(reversed(loop))
        st.append((x, loop))
    return S.loft(name, st, col)


# ----------------------------------------------------------------------------------------------------------------------- arches
def convex_hull_2d(pts):
    pts = sorted(set((round(float(x), 3), round(float(y), 3)) for x, y in pts))
    if len(pts) <= 2:
        return pts
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def arch_polygon(env_pts, margin, square=False, zcap=None):
    """XZ convex hull of the swept tyre points (any y), offset outward by 'margin' (straight-edge offset: contains the true round offset).
    square=True: the axis-aligned box of the dilated hull (square arch). zcap: clip the top (never used to shrink below the hull)."""
    hull = convex_hull_2d(env_pts[:, [0, 2]])     # CCW
    off = C.offset_convex(hull, -margin)
    if square:
        xs = [p[0] for p in off]; zs = [p[1] for p in off]
        off = [(min(xs), min(zs)), (max(xs), min(zs)), (max(xs), max(zs)), (min(xs), max(zs))]
    return off


def arch_cutter(poly, y0, y1, col, name="arch"):
    return C.prism_xz(poly, y0, y1, name, col)


def arch_lip(poly, lip_w, y_in, y_out, col, name="archlip"):
    """Ring around the arch opening: outer = poly offset outward by lip_w, inner = poly; extruded y_in..y_out (one side)."""
    outer = C.offset_convex(poly, -lip_w)
    ring = C.prism_xz(outer, y_in, y_out, name + "_o", col)
    ya, yb = min(y_in, y_out) - 1.0, max(y_in, y_out) + 1.0          # the hole must go right through on both sides of the car
    hole = C.prism_xz(poly, ya, yb, name + "_i", col)
    C.difference(ring, hole)
    return ring


# ----------------------------------------------------------------------------------------------------------------------- windows as louvres
def louvre_awning_flat(y_out, z0, h, k, proud, thick, root):
    """Lip above a slot: raked (slope k) outside the wall from y_out to y_out + proud, flat inside the wall over 'root' (so the roots of
    consecutive rows never climb into the row above on a leaning pillar). CCW in (y_local, z)."""
    zc = z0 + h
    yr = y_out - root; yt = y_out + proud
    return [(yr, zc), (y_out, zc), (yt, zc - k * proud), (yt, zc - k * proud + thick), (y_out, zc + thick), (yr, zc + thick)]


def louvre_window(name, x0, x1, side, yfun, tfun, z0, rows, h, pitch, k, proud, lip_t, col, root=2.4, lip_dz=0.15, lip_dx=0.6):
    """Louvred opening on one flank: rows of raked slots with awning lips. The lip sits lip_dz above the slot ceiling and runs lip_dx
    past the slot ends so no lip face is coplanar with a cut face (the EXACT boolean then stays manifold on sloped walls).
    Returns (cutters, lips, open_area_mm2)."""
    cutters = []; lips = []; area = 0.0
    for i in range(rows):
        zz = z0 + i * pitch
        cutters.append(S.wall_loft(f"{name}_c{i}", x0, x1, side, yfun, lambda yo, x=x0, zz=zz: S.louvre_cutter(yo, tfun(x) + 1.0, zz, h, k, reach_in=4.0, reach_out=7.0), col))
        lips.append(S.wall_loft(f"{name}_l{i}", x0 - lip_dx, x1 + lip_dx, side, yfun, lambda yo, zz=zz: louvre_awning_flat(yo, zz + lip_dz, h, k, proud, lip_t, root), col, step=4.3))
        area += (x1 - x0) * h
    return cutters, lips, area


def slot_grid_x(x0, x1, y0, y1, z0, z1, slot_h, bar, col, name="slots", margin=0.0):
    """Horizontal through-slots (along X) in a wall parallel to XZ... generic box slots stacked in Z between z0..z1, x0..x1, through y0..y1."""
    cutters = []; area = 0.0
    z = z0
    while z + slot_h <= z1 + 1e-6:
        cutters.append(C.box(x0, x1, y0, y1, z, z + slot_h, name, col)); area += (x1 - x0) * slot_h
        z += slot_h + bar
    return cutters, area


def slot_grid_y(x0, x1, y0, y1, z0, z1, slot_h, bar, col, name="slotsy"):
    """Slots across the car (along Y) stacked in Z, through x0..x1 (a transverse wall: face, tail)."""
    cutters = []; area = 0.0
    z = z0
    while z + slot_h <= z1 + 1e-6:
        cutters.append(C.box(x0, x1, y0, y1, z, z + slot_h, name, col)); area += (y1 - y0) * slot_h
        z += slot_h + bar
    return cutters, area


def roof_slots(x0, x1, y0, y1, zlo, zhi, slot_w, bar, col, along="y", name="roofslot"):
    """Through-slots in the roof: slots run along Y (across the car) stacked in X, or along X stacked in Y."""
    cutters = []; area = 0.0
    if along == "y":
        x = x0
        while x + slot_w <= x1 + 1e-6:
            cutters.append(C.box(x, x + slot_w, y0, y1, zlo, zhi, name, col)); area += slot_w * (y1 - y0)
            x += slot_w + bar
    else:
        y = y0
        while y + slot_w <= y1 + 1e-6:
            cutters.append(C.box(x0, x1, y, y + slot_w, zlo, zhi, name, col)); area += slot_w * (x1 - x0)
            y += slot_w + bar
    return cutters, area


# ----------------------------------------------------------------------------------------------------------------------- lights / details
def round_recess(x0, x1, y, z, d, col, name="lamp", axis="x"):
    return C.cylinder(y, z, x0, x1, d, name, n=40, collection=col, axis=axis)


def ring_boss(x0, x1, y, z, d_out, d_in, col, name="bezel"):
    o = C.cylinder(y, z, x0, x1, d_out, name + "_o", n=40, collection=col, axis="x")
    i = C.cylinder(y, z, x0 - 1, x1 + 1, d_in + 1.0, name + "_i", n=36, collection=col, axis="x")   # not coincident with the recess wall
    C.difference(o, i)
    return o


def groove_ring(name, x, pfun, col, width=1.0, depth=0.8, zmax=None, t_side=1.6):
    """A shut-line groove around the section at X=x: ring between the outer surface (+0.5 out) and depth in; clipped below zmax."""
    a = body_loft(name + "_o", x - width / 2, x + width / 2, pfun, col, step=width, inner=(-0.5, -0.5))
    b = body_loft(name + "_i", x - width / 2 - 0.7, x + width / 2 + 0.7, pfun, col, step=width + 1.4, inner=(depth, depth))
    C.difference(a, b)
    if zmax is not None:
        C.intersect(a, C.box(x - 2.3, x + 2.3, -300, 300, -300, zmax, name + "_clip", col))
    return a


def tongue_ring(name, x0, x1, pfun, col, off_out, off_in, zmin):
    """Ring between the body surfaces offset inward by off_out and off_in, X x0..x1, Z >= zmin."""
    oo = off_out if isinstance(off_out, (tuple, list)) else (off_out, off_out)
    oi = off_in if isinstance(off_in, (tuple, list)) else (off_in, off_in)
    a = body_loft(name + "_o", x0 - 3.7, x1 + 3.7, pfun, col, step=3.1, inner=oo)
    b = body_loft(name + "_i", x0 - 5.3, x1 + 5.3, pfun, col, step=3.1, inner=oi)
    C.difference(a, b)
    C.intersect(a, C.box(x0, x1, -300, 300, zmin, 300, name + "_clip", col))
    return a


def fov_pyramid_custom(apex, ax, top_deg, bottom_deg, side_deg, length=300.0):
    """Pyramid from the apex: top edge top_deg above the axis, bottom edge bottom_deg below, sides +-side_deg (all in the camera frame)."""
    apex = np.array(apex, float); ax = np.array(ax, float); ax /= np.linalg.norm(ax)
    up0 = np.array([0, 0, 1.0]); right = np.cross(ax, up0); right /= np.linalg.norm(right); up = np.cross(right, ax); up /= np.linalg.norm(up)
    ts = math.tan(math.radians(side_deg)); tt = math.tan(math.radians(top_deg)); tb = math.tan(math.radians(bottom_deg))
    corners = [apex + length * (ax + ts * right + tt * up), apex + length * (ax - ts * right + tt * up),
               apex + length * (ax - ts * right - tb * up), apex + length * (ax + ts * right - tb * up)]
    v = [tuple(apex)] + [tuple(c) for c in corners]
    f = [(1, 2, 3, 4), (0, 2, 1), (0, 3, 2), (0, 4, 3), (0, 1, 4)]
    o = C.mesh_object("FOV_pyramid_custom", v, f)
    C.recalc_normals(o)
    return o


def mouth_polygon(apex, ax, x_face, top_deg, bottom_deg, side_deg):
    """YZ polygon of the pyramid's section at the plane X = x_face."""
    apex = np.array(apex, float); ax = np.array(ax, float); ax /= np.linalg.norm(ax)
    up0 = np.array([0, 0, 1.0]); right = np.cross(ax, up0); right /= np.linalg.norm(right); up = np.cross(right, ax)
    ts = math.tan(math.radians(side_deg)); tt = math.tan(math.radians(top_deg)); tb = math.tan(math.radians(bottom_deg))
    out = []
    for sy, (tv) in ((1, tt), (-1, tt), (-1, -tb), (1, -tb)):
        d = ax + sy * ts * right + tv * up
        t = (x_face - apex[0]) / d[0]
        p = apex + t * d
        out.append((float(p[1]), float(p[2])))
    return out


def cone_z(apex, ax, x, deg_below_axis):
    """Z of the ray 'deg_below_axis' below the optical axis at X = x (B)."""
    apex = np.array(apex, float); ax = np.array(ax, float); ax /= np.linalg.norm(ax)
    up0 = np.array([0, 0, 1.0]); right = np.cross(ax, up0); right /= np.linalg.norm(right); up = np.cross(right, ax)
    d = ax - math.tan(math.radians(deg_below_axis)) * up
    t = (x - apex[0]) / d[0]
    return float(apex[2] + t * d[2])
