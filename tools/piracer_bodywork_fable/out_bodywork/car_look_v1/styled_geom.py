"""Lofted-shell geometry for the styled bodywork (imported by build_styled.py inside Blender). mm, body frame B.
A station = (x, [(y, z), ...]); a loft = quads between consecutive stations + two caps. All helpers return closed solids."""
import math
import bodywork_csg as C


def smoothstep(t):
    t = 0.0 if t < 0 else 1.0 if t > 1 else t
    return t * t * (3 - 2 * t)


def loft(name, stations, col):
    n = len(stations[0][1]); m = len(stations)
    verts = []
    for x, sec in stations:
        assert len(sec) == n, "loft: station point counts differ"
        verts += [(x, y, z) for y, z in sec]
    faces = []
    for i in range(m - 1):
        for j in range(n):
            k = (j + 1) % n
            faces.append((i * n + j, i * n + k, (i + 1) * n + k, (i + 1) * n + j))
    faces.append(tuple(range(n)))
    faces.append(tuple(reversed(range((m - 1) * n, m * n))))
    o = C.mesh_object(name, verts, faces, col)
    C.recalc_normals(o)
    return o


def section6(w, zr, c, zb):
    """Hull cross-section: flat deep bottom (cut away later), vertical sides, 45-deg roof chamfers of width c. CCW in (y, z)."""
    c = min(c, 0.49 * (2 * w), 0.49 * (zr - zb))
    return [(-w, zb), (w, zb), (w, zr - c), (w - c, zr), (-w + c, zr), (-w, zr - c)]


def section_inner(sec, t_side, t_roof):
    """Offset of a section6 inward: bottom 0, sides t_side, chamfers (t_side + t_roof) / 2, roof t_roof."""
    tc = 0.5 * (t_side + t_roof)
    return C.offset_convex(sec, [0.0, t_side, tc, t_roof, tc, t_side])


def xs_between(x0, x1, step):
    n = max(1, int(math.ceil((x1 - x0) / step)))
    return [x0 + (x1 - x0) * i / n for i in range(n + 1)]


def shell_stations(x0, x1, ce0, ce1, wfun, zfun, cfun, zb, inner=None, step=2.5):
    """Stations from x0 to x1. Within ce0 of x0 (ce1 of x1) the width and roof shrink linearly by (ce - d): a 45-deg end chamfer.
    inner = (ts_fun, t_roof) offsets every section inward (the void)."""
    xs = set([x0, x1])
    if ce0 > 0:
        xs.update([x0 + ce0 * 0.5, x0 + ce0])
    if ce1 > 0:
        xs.update([x1 - ce1 * 0.5, x1 - ce1])
    for x in xs_between(x0 + ce0, x1 - ce1, step):
        xs.add(x)
    out = []
    for x in sorted(xs):
        d0 = x - x0; d1 = x1 - x
        shrink = max(0.0, ce0 - d0) if ce0 > 0 else 0.0
        shrink = max(shrink, (ce1 - d1) if ce1 > 0 else 0.0)
        w = wfun(x) - shrink; zr = zfun(x) - shrink
        sec = section6(w, zr, cfun(x), zb)
        if inner is not None:
            ts, tr = inner
            sec = section_inner(sec, ts(x), tr)
        out.append((x, sec))
    return out


def wall_loft(name, x0, x1, side, yfun, sec_fn, col, step=4.0):
    """A solid attached to one side wall (side +1 = left, -1 = right), following the wall's outer face y = yfun(x):
    sec_fn(y_out) -> list of (y, z) points (CCW), one per station; stations every 'step' mm."""
    st = []
    for x in xs_between(x0, x1, step):
        yo = yfun(x)
        pts = [(side * y, z) for y, z in sec_fn(yo)]
        if side < 0:
            pts = list(reversed(pts))
        st.append((x, pts))
    return loft(name, st, col)


def louvre_cutter(y_out, t, z0, h, k, reach_in=3.0, reach_out=4.0):
    """Raked slot through a wall of thickness t whose outer face is at y_out (local, + outward): face opening z0..z0+h at the
    outer face, floor and ceiling dropping outward with slope k (z per mm of y)."""
    yi = y_out - t - reach_in; yo = y_out + reach_out
    fl = lambda y: z0 - k * (y - y_out)
    return [(yi, fl(yi)), (yo, fl(yo)), (yo, fl(yo) + h), (yi, fl(yi) + h)]


def louvre_awning(y_out, z0, h, k, proud, thick, root=0.8):
    """The lip above a slot: its underside continues the slot ceiling outward by 'proud'; vertical thickness 'thick'."""
    ce = lambda y: z0 + h - k * (y - y_out)
    yr = y_out - root; yt = y_out + proud
    return [(yr, ce(yr)), (yt, ce(yt)), (yt, ce(yt) + thick), (yr, ce(yr) + thick)]


def hex_prism(cx, cy, a, z0, z1, name, col):
    """Hexagonal prism, across-flats a, flats parallel to X (pointy along Y), through z0..z1."""
    r = a / math.sqrt(3)
    pts = [(cx + r * math.cos(math.radians(30 + 60 * i)), cy + r * math.sin(math.radians(30 + 60 * i))) for i in range(6)]
    return C.prism_xy(pts, z0, z1, name, col)


def honeycomb(x0, x1, y0, y1, a, web, z0, z1, col, name="hex"):
    """Hex cells (across-flats a, web between cells) filling the rectangle; cells that cross the rectangle are dropped.
    Returns (list of prisms, open area mm2, cell count)."""
    p = a + web                     # across-flats pitch
    r = a / math.sqrt(3)
    dy = p; dx = p * math.sqrt(3) / 2
    cells = []; area = 0.0
    nrow = int((x1 - x0) / dx) + 2
    for i in range(nrow):
        cx = x0 + r + i * dx
        off = 0.5 * p if i % 2 else 0.0
        y = y0 + a / 2 + off
        while y + a / 2 <= y1 + 1e-6:
            if cx - r >= x0 - 1e-6 and cx + r <= x1 + 1e-6 and y - a / 2 >= y0 - 1e-6:
                cells.append(hex_prism(cx, y, a, z0, z1, name, col))
                area += 1.5 * math.sqrt(3) * r * r
            y += dy
    return cells, area, len(cells)
