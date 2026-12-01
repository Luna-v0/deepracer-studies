"""PiRacer bodywork round 4, "more like a real car" (Fable, 2026-11-10). Headless Blender, CPU only.
Usage (from the workspace root piracer_bodywork_fable/):
  ./run_blender.sh out_bodywork/real_car_v2/build_realcar.py -- --concept A|B [--variant astra|fable|roll4] [--checks none|smoke]
        [--renders none|all|front34,side,...] [--quick]
Concepts:
  A  "compact": two-box small car with a real hood (classic Mini / Fiat Panda 4x4 class). HARDWARE CHANGE: the camera moves back
     above the front of the Pi stack, behind the top of the windshield (new bracket); the hood shows at the bottom of a 120 x 80 view.
  B  "kombi": cab-over van in the shape of a VW T2 ("Kombi Clipper"); no hardware change; camera view clear.
Reads the car model and the round-3 helpers from ../car_look_v1 (read-only imports). Writes only under real_car_v2/<concept>/.
Tags: RULE = styling/packaging choice, DERIVED = from the car model. Nothing here is verified on the real car."""
import sys, os, json, math, argparse, time
HERE = os.path.dirname(os.path.abspath(__file__))
CL = os.path.join(os.path.dirname(HERE), "car_look_v1")
sys.path.insert(0, CL)
import bpy, bmesh
import numpy as np
from mathutils import Vector, Matrix
import bodywork_params as P
import bodywork_csg as C
import styled_geom as S
import build_bodywork as BB
import carlook_geom as G_
import bodywork_checks as K
import build_carlook as BC          # sets the strict motion numbers on P (35 deg lock, +15/-10 mm, +3.2 mm width, 5 mm arch margin)

ROOT = os.path.dirname(os.path.dirname(HERE))
log = BB.log
COL = None
VENTS = []          # dict(name, role, area_cm2)
PAINT = []          # (object in B mm, material name): render / GLB only, not printed (vinyl or paint on the print)
T_SIDE, T_ROOF = 1.6, 2.4
GLASS_RECESS = 0.5

MATS = {  # name -> (rgb, roughness)
    "black": ((0.012, 0.012, 0.014), 0.55), "glass": ((0.03, 0.04, 0.05), 0.12), "white": ((0.90, 0.89, 0.85), 0.35),
    "lamp": ((0.95, 0.95, 0.90), 0.15), "amber": ((0.95, 0.42, 0.03), 0.25), "red": ((0.65, 0.02, 0.02), 0.25),
    "chrome": ((0.75, 0.76, 0.78), 0.18), "plate": ((0.85, 0.85, 0.82), 0.5), "grey": ((0.35, 0.35, 0.37), 0.5),
}


def mat(name):
    if name in MATS:
        rgb, r = MATS[name]
        return K._mat("RC_" + name, rgb, r)
    return bpy.data.materials["RC_" + name]


# ----------------------------------------------------------------------------------------------------------------------- small geometry helpers
def round_poly(pts, r, k=5):
    out = []; n = len(pts)
    for i in range(n):
        A = np.array(pts[i - 1], float); B = np.array(pts[i], float); Cc = np.array(pts[(i + 1) % n], float)
        la = np.linalg.norm(A - B); lc = np.linalg.norm(Cc - B)
        u = (A - B) / la; v = (Cc - B) / lc
        ang = math.acos(max(-1.0, min(1.0, float(u @ v))))
        d = min(r / math.tan(ang / 2), 0.45 * min(la, lc)); rr = d * math.tan(ang / 2)
        P1 = B + u * d; P2 = B + v * d; bis = (u + v) / np.linalg.norm(u + v); cen = B + bis * (rr / math.sin(ang / 2))
        a1 = math.atan2(*(P1 - cen)[::-1]); a2 = math.atan2(*(P2 - cen)[::-1])
        da = (a2 - a1 + math.pi) % (2 * math.pi) - math.pi
        for j in range(k + 1):
            a = a1 + da * j / k
            out.append((cen[0] + rr * math.cos(a), cen[1] + rr * math.sin(a)))
    return out


def prism_n(pts3, n, a, b, name):
    """Prism of a planar 3D polygon extruded from a*n to b*n."""
    n = np.array(n, float); n /= np.linalg.norm(n)
    k = len(pts3)
    v = [tuple(np.array(p) + a * n) for p in pts3] + [tuple(np.array(p) + b * n) for p in pts3]
    f = [tuple(range(k)), tuple(reversed(range(k, 2 * k)))]
    for i in range(k):
        j = (i + 1) % k
        f.append((i, j, k + j, k + i))
    o = C.mesh_object(name, v, f, COL)
    C.recalc_normals(o)
    return o


def glass_panel(body, pts3, n, name, matname="glass", depth=GLASS_RECESS, cut=None):
    """Recess a window into the body (depth along -n) and leave a thin paint panel on the recess floor."""
    cutter = prism_n(pts3, n, -depth, 8.0, name + "_cut")
    C.safe_bool(body, cutter, "DIFFERENCE", label=name)
    pan = prism_n(pts3, n, -depth - 0.02, -depth + 0.22, name + "_glass")
    if cut is not None:
        C.safe_bool(pan, C.copy_obj(cut), "DIFFERENCE", label=name + "_ap")
    PAINT.append((pan, matname))
    return pan


def paint_box(x0, x1, y0, y1, z0, z1, matname, name="pb"):
    o = C.box(x0, x1, y0, y1, z0, z1, name, COL); PAINT.append((o, matname)); return o


def paint_disc_x(x0, x1, y, z, d, matname, name="disc"):
    o = C.cylinder(y, z, x0, x1, d, name, 40, COL, axis="x"); PAINT.append((o, matname)); return o


def loft_pf(name, xs, fn):
    st = []
    for x in xs:
        loop = G_.section(fn(x))
        if not G_.is_ccw(loop):
            loop = list(reversed(loop))
        st.append((x, loop))
    return S.loft(name, st, COL)


def shell(name, pf, x0, x1, t_front, t_rear, step=1.0):
    xs = list(np.arange(x0, x1, step)) + [x1]
    outer = loft_pf(name, xs, pf)
    k = T_ROOF
    def inner(x):
        ps = [pf(min(x1, max(x0, x + dx))) for dx in (-k, -k / 2, 0.0, k / 2, k)]
        p = dict(pf(x))
        for key in ("W", "Wg", "Wgt", "zroof", "zbelt", "zsh"):
            p[key] = min(q[key] for q in ps)
        return G_.inner_params(p, T_SIDE, T_ROOF)
    xi = list(np.arange(x0 + t_rear, x1 - t_front, step)) + [x1 - t_front]
    void = loft_pf(name + "_void", xi, inner)
    v0 = C.volume_mm3(outer)
    C.difference(outer, void)                 # unguarded: a thin shell is < 5 % of the solid, which trips safe_bool's guard
    v1 = C.volume_mm3(outer)
    log(f"shell {name}: solid {v0/1000:.0f} cm3 -> shell {v1/1000:.0f} cm3")
    if not (0.01 * v0 < v1 < 0.5 * v0):
        C.FAILED.append((name + "_void", "DIFFERENCE", v0, v1))
    return outer


def two_tone(o, zsplit, lo, hi, pred=None, dark=None):
    bm = bmesh.new(); bm.from_mesh(o.data)
    bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], dist=1e-4, plane_co=(0, 0, zsplit), plane_no=(0, 0, 1))
    bm.to_mesh(o.data); bm.free(); o.data.update()
    o.data.materials.clear(); o.data.materials.append(lo); o.data.materials.append(hi)
    if dark is not None:
        o.data.materials.append(mat("black"))
    for p in o.data.polygons:
        c = p.center
        p.material_index = 1 if (c.z > zsplit and (pred is None or pred(c))) else 0
        if dark is not None and dark(c):
            p.material_index = 2


def slots_x(body, xface, ys, z0, z1, w, name, role, depth=8.0):
    """Vertical slots through a wall facing +-X at x = xface: centres ys, width w, from z0 to z1."""
    for i, y in enumerate(ys):
        C.safe_bool(body, C.box(xface - depth, xface + depth, y - w / 2, y + w / 2, z0, z1, name, COL), "DIFFERENCE", label=name)
    VENTS.append(dict(name=name, role=role, area_cm2=round(len(ys) * w * (z1 - z0) / 100.0, 2)))


def slots_h(body, xface, y_half, zs, h, name, role, depth=8.0):
    """Horizontal slots through a wall facing +-X: |y| <= y_half, centres zs, height h."""
    for z in zs:
        C.safe_bool(body, C.box(xface - depth, xface + depth, -y_half, y_half, z - h / 2, z + h / 2, name, COL), "DIFFERENCE", label=name)
    VENTS.append(dict(name=name, role=role, area_cm2=round(len(zs) * 2 * y_half * h / 100.0, 2)))


def roof_slots(body, xs, y_half, w, ztop, name, role):
    for x in xs:
        C.safe_bool(body, C.box(x - w / 2, x + w / 2, -y_half, y_half, ztop - 8, ztop + 4, name, COL), "DIFFERENCE", label=name)
    VENTS.append(dict(name=name, role=role, area_cm2=round(len(xs) * 2 * y_half * w / 100.0, 2)))


def arches(body, m, W_at, zb, lip_w, lip_out, y_cut_in=56.0):
    """Cut the four wheel arches (strict tyre envelope + 5 mm) and return the arch lips (flares) as separate objects."""
    env = m.tyre_env
    lips = []
    for sel in (env[:, 0] > 0, env[:, 0] < 0):
        poly = G_.arch_polygon(env[sel], P.WHEEL_ARCH_MARGIN)
        xc = float(np.mean([p[0] for p in poly]))
        for s in (1, -1):
            cut = C.prism_xz(poly, min(s * y_cut_in, s * 130.0), max(s * y_cut_in, s * 130.0), "arch", COL); C.recalc_normals(cut)
            C.safe_bool(body, cut, "DIFFERENCE", label="arch")
            lip = G_.arch_lip(poly, lip_w, s * (W_at(xc) - 1.0), s * lip_out, COL)
            C.safe_bool(lip, C.box(-400, 400, -400, 400, -400, zb, "clip", COL), "DIFFERENCE", label="lipclip")
            if lip_w > 3.5 and lip_out - W_at(xc) > 5.0:      # hollow flare: 1.6 mm top/face skin, open underneath and towards the body
                ya, yb = sorted((s * (W_at(xc) + 0.2), s * (lip_out - 1.6)))
                hol = C.prism_xz(C.offset_convex(poly, -(lip_w - 1.6)), ya, yb, "liphol", COL); C.recalc_normals(hol)
                C.safe_bool(lip, hol, "DIFFERENCE", label="liphollow")
            lips.append(lip)
    return lips


def bumper(Wf, xe, sgn, z0, z1, name, wrap=6.0, t=4.5, proud=7.0, gap=0.4):
    """Bar wrapped around a body end (sgn +1 front, -1 rear): inner contour follows the body plan with a small gap."""
    xs = [xe - sgn * d for d in (wrap, wrap * 0.75, wrap * 0.5, wrap * 0.25, 1.0)]
    inner = [(x, Wf(x) + gap) for x in xs] + [(xe + sgn * gap, Wf(xe) + gap)]
    outer = [(x, Wf(x) + gap + t) for x in xs[:3]] + [(xe - sgn * 1.0, Wf(xe) + t), (xe + sgn * proud * 0.6, Wf(xe) + 1.0), (xe + sgn * proud, Wf(xe) - 7.0)]
    left_in = inner; right_in = [(x, -y) for x, y in inner]
    poly = outer + [(x, -y) for x, y in reversed(outer)] + right_in + list(reversed(left_in))
    o = C.prism_xy(poly, z0, z1, name, COL); C.recalc_normals(o)
    return o


def split_x(o, x0, x1, name):
    c = C.copy_obj(o, name)
    if x0 is not None:
        C.plane_split_x(c, x0, "above")
    if x1 is not None:
        C.plane_split_x(c, x1, "below")
    return c


# ----------------------------------------------------------------------------------------------------------------------- concept A
def build_A(m, D):
    gz = D["ground_z_B_at_origin"]
    env0, env1 = D["strict_motion"]["env_bb"]
    lens = np.array(D["lens_apex_B"])
    sx1 = D["stack_x"][1]; stop = D["stack_rigid_top"]
    N = {}
    ZR = max(74.0, D["cable_top_in_cage"] + 3.0 + T_ROOF)             # DERIVED: roof outer over the Pi (cable loops as modelled + 3)
    ZS = D["camera_bb"][1][2] + 11.2                                  # DERIVED: roof light bar top = camera board top + 10 mm roof keep-out + 1 mm deflection + 0.2
    ZN = max(4.0, env1[2] + 7.2)                                      # DERIVED: hood nose edge above the strict tyre envelope (+5 +1.6 +0.6)
    ZC = ZN + 14.0                                                    # RULE: cowl 14 mm above the nose edge (hood slope)
    ZBELT = ZC + 4.0                                                  # RULE
    RAKE = 1.6                                                        # RULE: windshield slope dz/dx (58 deg from horizontal)
    px, pz = sx1 + 7.0, stop + 3.4                                    # DERIVED: outer glass line passes 4 mm (inner) clear of the stack's front top corner
    XH = px - (ZR - pz) / RAKE; XC = px + (pz - ZC) / RAKE
    XT = env0[0] - 13.0                                               # RULE: tail 13 mm behind the rear tyre envelope
    XN = max(env1[0] + 8.0, XC + 48.0); XE = XN + 3.0                 # RULE: hood 48 mm, at least 8 mm ahead of the front tyre envelope
    W0 = 74.0                                                         # RULE: body half width (tyres 65..85.5 sit half under the flares)
    zb = gz + 34.0                                                    # RULE: sill 34 mm above the ground
    TUM = 10.0 / 44.0                                                 # RULE: tumblehome
    N.update(ZR=ZR, ZS=ZS, ZN=ZN, ZC=ZC, ZBELT=ZBELT, XH=XH, XC=XC, XT=XT, XN=XN, XE=XE, W0=W0, zb=zb,
             roof_ground_mm=ZR - gz, scoop_ground_mm=ZS - gz, hood_nose_ground_mm=ZN - gz, cowl_ground_mm=ZC - gz,
             hood_length_mm=XN - XC, length_mm=XE - XT, windshield_rake_deg=math.degrees(math.atan(RAKE)))

    def zroof_f(x):
        if x <= XH:
            return ZR - 5.0 * (1 - G_.end_round(x, XT, 8.0, 0.0, -1))
        if x <= XC:
            return ZR + (ZC - ZR) * (x - XH) / (XC - XH)
        if x <= XN:
            return ZC + (ZN - ZC) * ((x - XC) / (XN - XC)) ** 1.25
        return ZN - 4.0 * (1 - math.sqrt(max(0.0, 1 - ((x - XN) / (XE - XN)) ** 2)))

    def Wf(x):
        return W0 * G_.end_round(x, XT, 10.0, 0.93, -1) * G_.end_round(x, XE, 18.0, 0.86, +1)

    def pf(x):
        x = min(XE, max(XT, x))
        W = Wf(x); zr = zroof_f(x)
        zbelt = min(ZBELT, zr - 4.0); rrz = min(8.0, 0.45 * (zr - zbelt)); zt = zr - rrz
        Wg = W - 4.0; Wgt = Wg - max(0.0, zt - zbelt) * TUM
        rry = 5.0 + 4.0 * max(0.0, min(1.0, (zr - zbelt - 6.0) / 20.0))
        return dict(W=W, zb=zb, rb=4.0, zsh=zbelt - 5.0, Wg=Wg, zbelt=zbelt, Wgt=Wgt, zroof=zr, rry=rry, rrz=rrz)

    body = shell("A_body", pf, XT, XE, 2.4, 2.0)

    # --- roof light bar over the camera board (off-road LED bar; hollow, the camera board's top sits inside it)
    BARF = 9.0                                                        # RULE: the bar overhangs the header by 9 mm (visor: keeps a sphere dropped on the windshield off the aperture)
    sc = C.prism_xz([(XH - 30.0, ZR - 1.0), (XH + BARF, ZR - 1.0), (XH + BARF, ZS - 2.0), (XH + BARF - 2.0, ZS), (XH - 20.0, ZS)], -46.0, 46.0, "lightbar", COL)
    C.recalc_normals(sc)
    C.safe_bool(body, sc, "UNION", label="lightbar")
    cam_bb = D["camera_bb"]
    C.safe_bool(body, C.box(cam_bb[0][0] - 3.0, XH + 1.0, -15.6, 15.6, ZR - 4.0, ZS - T_ROOF, "barvoid", COL), "DIFFERENCE", label="barvoid")
    for s in (1, -1):
        C.safe_bool(body, C.box(XH - 17.0, XH + BARF - 2.0, s * 17.6, s * 44.0, ZR + 0.3, ZS - 2.0, "barvoid2", COL), "DIFFERENCE", label="barvoid2")
        for yc in (7.5, 22.5, 37.5):
            paint_box(XH + BARF, XH + BARF + 0.25, s * yc - 5.5, s * yc + 5.5, ZR + 1.5, ZS - 3.0, "lamp", "bar_lamp")
    paint_box(XH + BARF - 0.05, XH + BARF + 0.1, -45.0, 45.0, ZR + 0.3, ZS - 2.2, "black", "bar_face")

    # --- side glass (recess + paint) on the pillar plane
    def side_pt(s):
        return lambda x, z: (x, s * (W0 - 4.0 - (z - ZBELT) * TUM), z)
    xws = lambda z: XC - (z - ZC) / RAKE
    z0, z1 = ZBELT + 3.0, ZR - 12.0
    front = [(-2.0, z0), (xws(z0) - 11.0, z0), (xws(z1) - 11.0, z1), (-2.0, z1)]
    rear = [(XT + 16.0, z0), (-8.0, z0), (-8.0, z1), (XT + 24.0, z1)]
    for s in (1, -1):
        f = side_pt(s); nrm = (0.0, s * 1.0, TUM)
        for nm, poly in (("door", front), ("quarter", rear)):
            pts = [f(x, z) for x, z in round_poly(poly, 4.0)]
            if s < 0:
                pts = pts[::-1]
            glass_panel(body, pts, nrm, f"A_glass_{nm}_{'L' if s > 0 else 'R'}")

    # --- windshield: recess + matte dark paint, camera aperture cut by the view pyramid (down to the hood sight line)
    ax = np.array(D["camera_axis_B"]); pitch = D["camera_pitch_deg"]
    sight = math.degrees(math.atan2(lens[2] - ZN, XN - lens[0]))                      # deg below horizontal of the hood nose edge
    N["hood_sight_deg_below_horizontal"] = sight
    # aperture = the view pyramid (+5 deg) cut off horizontally where the cut's outer edge is 2 deg below the hood sight line
    xin = lambda z: XC - (z - ZC) / RAKE          # the OUTER edge of the horizontal cut is what the lens sees first
    lo, hi = ZC + 5.0, lens[2]
    for _ in range(40):
        zc_ = 0.5 * (lo + hi)
        ang = math.degrees(math.atan2(lens[2] - zc_, xin(zc_) - lens[0]))
        lo, hi = (zc_, hi) if ang > sight + 2.0 else (lo, zc_)
    z_ap = 0.5 * (lo + hi); N["aperture_bottom_z_B"] = z_ap
    pyr = G_.fov_pyramid_custom(lens, ax, P.FOV_V_DEG / 2 + P.FOV_MARGIN_DEG, P.FOV_V_DEG / 2 + P.FOV_MARGIN_DEG, P.FOV_H_DEG / 2 + P.FOV_MARGIN_DEG)
    C.safe_bool(pyr, C.box(XH - 10.0, XC + 3.0, -200, 200, max(ZC + 5.0, z_ap), 300, "slab", COL), "INTERSECT", label="pyr_slab")
    wn = (RAKE, 0.0, 1.0)
    wz0, wz1 = ZC + 5.0, ZR - 6.0
    wpoly = [(-50.0, wz0), (50.0, wz0), (46.0, wz1), (-46.0, wz1)]
    wpts = [(xws(z), y, z) for y, z in round_poly(wpoly, 5.0)]
    glass_panel(body, wpts, wn, "A_windshield", matname="glass", cut=pyr)
    C.safe_bool(body, pyr, "DIFFERENCE", label="aperture")
    cbb = D["camera_bb"]
    paint_box(cbb[0][0] - 4.6, cbb[0][0] - 4.3, -56.0, 56.0, ZBELT, ZR - T_ROOF - 0.1, "black", "shroud_back")
    paint_box(cbb[0][0] - 3.3, cbb[0][0] - 3.05, -15.4, 15.4, ZR - T_ROOF - 0.1, ZS - T_ROOF - 0.1, "black", "shroud_back_bar")
    paint_box(cbb[0][0] - 4.6, XH + 3.0, -56.0, 56.0, ZR - T_ROOF - 0.35, ZR - T_ROOF - 0.05, "black", "shroud_ceiling")
    paint_box(cbb[0][0] - 4.6, XH + 3.0, -15.5, 15.5, ZS - T_ROOF - 0.35, ZS - T_ROOF - 0.05, "black", "shroud_scoop")

    # --- rear face: window with louvres (exhaust), tail lamps, LED slot, spare wheel
    rz0, rz1 = ZBELT + 9.0, ZR - 11.0
    rpts = [(XT, y, z) for y, z in round_poly([(48.0, rz0), (-48.0, rz0), (-44.0, rz1), (44.0, rz1)], 4.0)]
    glass_panel(body, rpts, (-1.0, 0.0, 0.0), "A_rear_window")
    nsl = max(2, int((rz1 - rz0 - 6.0) // 8.0))
    slots_h(body, XT, 40.0, [rz0 + 6.0 + 8.0 * i for i in range(nsl)], 4.5, "rear window louvres", "exhaust")
    C.safe_bool(body, C.box(XT - 6, XT + 6, -18.0, 18.0, 22.5, 30.5, "led", COL), "DIFFERENCE", label="led")
    VENTS.append(dict(name="tail LED slot", role="exhaust", area_cm2=round(36 * 8 / 100.0, 2)))
    for s in (1, -1):
        C.safe_bool(body, C.box(XT - 1.0, XT + 1.0, s * 52.0, s * 63.0, ZBELT - 16.0, ZBELT + 4.0, "taillamp", COL), "UNION", label="taillamp")
        paint_box(XT - 1.3, XT - 1.0, s * 52.6, s * 62.4, ZBELT - 8.0, ZBELT + 3.4, "red", "tail_red")
        paint_box(XT - 1.3, XT - 1.0, s * 52.6, s * 62.4, ZBELT - 15.4, ZBELT - 9.0, "amber", "tail_amber")
    zsp = min(0.0, 22.5 - 24.0)
    spare = C.cylinder(0.0, zsp, XT - 13.0, XT + 1.0, 44.0, "spare", 48, COL, axis="x")
    C.safe_bool(spare, C.cylinder(0.0, zsp, XT - 11.4, XT + 2.0, 40.8, "spare_in", 48, COL, axis="x"), "DIFFERENCE", label="spare_hollow")
    C.safe_bool(body, spare, "UNION", label="spare")
    paint_disc_x(XT - 13.3, XT - 0.2, 0.0, zsp, 44.6, "black", "spare_tyre")
    paint_disc_x(XT - 13.6, XT - 13.3, 0.0, zsp, 27.0, "white", "spare_cover")

    # --- front face: grille (intake), round lamps, indicators
    fb0, fb1 = zb + 19.0, ZN - 5.0
    zl = (fb0 + fb1) / 2; dl = min(15.0, fb1 - fb0 - 2.0)
    slots_x(body, XE, [-18.0, -9.0, 0.0, 9.0, 18.0], zl - dl / 2 + 0.5, zl + dl / 2 - 0.5, 5.5, "grille slots", "intake")
    paint_box(XE - 3.2, XE - 2.9, -24.0, 24.0, fb0 + 0.5, fb1, "black", "grille_back")
    for s in (1, -1):
        C.safe_bool(body, C.cylinder(s * 43.0, zl, XE - 1.0, XE + 1.2, dl + 3.0, "lampboss", 40, COL, axis="x"), "UNION", label="lampboss")
        paint_disc_x(XE + 1.2, XE + 1.45, s * 43.0, zl, dl + 3.0, "chrome", "lamp_ring")
        paint_disc_x(XE + 1.45, XE + 1.7, s * 43.0, zl, dl, "lamp", "lamp_lens")
        paint_box(XE, XE + 0.3, s * 27.0, s * 33.0, zl - 2.5, zl + 2.5, "amber", "indicator")
    # hood vents (intake over the front shock towers) and bonnet stripes (paint)
    for s in (1, -1):
        hx = XC + 0.45 * (XN - XC)
        C.safe_bool(body, C.box(hx, hx + 4.0, s * 22.0, s * 52.0, zroof_f(hx) - 6.0, zroof_f(hx) + 4.0, "hoodvent", COL), "DIFFERENCE", label="hoodvent")
    VENTS.append(dict(name="hood vents", role="intake", area_cm2=round(2 * 4.0 * 30.0 / 100.0, 2)))
    # roof vent ("sunroof" slots over the Pi cooler)
    roof_slots(body, [-40.0 + 7.0 * i for i in range(8)], 30.0, 4.0, ZR, "roof vent slots", "exhaust")
    # cowl vent at the windshield base (intake straight onto the Pi stack)
    C.safe_bool(body, C.box(XC + 1.5, XC + 5.5, -46.0, 46.0, ZC - 8.0, ZC + 4.0, "cowlvent", COL), "DIFFERENCE", label="cowlvent")
    VENTS.append(dict(name="cowl vent", role="intake", area_cm2=round(4.0 * 92.0 / 100.0, 2)))

    # --- details: door shut lines, handles, mirrors, sill cladding
    for s in (1, -1):
        C.safe_bool(body, C.box(-5.4, -4.6, s * (W0 - 0.6), s * (W0 + 3), zb - 1, ZBELT - 5.0, "doorline", COL), "DIFFERENCE", label="doorline")
        C.safe_bool(body, C.box(2.0, 11.0, s * (W0 - 0.5), s * (W0 + 1.3), ZBELT - 9.5, ZBELT - 7.0, "handle", COL), "UNION", label="handle")
        ymr = W0 - 4.0 - 6.0 * TUM
        mir = C.box(xws(ZBELT + 6.0) - 16.0, xws(ZBELT + 6.0) - 9.0, s * (ymr - 1.0), s * (ymr + 11.0), ZBELT + 2.5, ZBELT + 10.5, "mirror", COL)
        C.safe_bool(body, mir, "UNION", label="mirror")
    # mount rails on the plate edge
    for s in (1, -1):
        C.safe_bool(body, C.box(-36.0, 50.0, s * 50.0, s * (W0 - 0.8), 0.2, 1.8, "rail", COL), "UNION", label="rail")

    lips = arches(body, m, Wf, zb, 6.0, 87.0)
    cl = []
    fr0 = float(m.tyre_env[m.tyre_env[:, 0] > 0][:, 0].min()) - P.WHEEL_ARCH_MARGIN
    rr1 = float(m.tyre_env[m.tyre_env[:, 0] < 0][:, 0].max()) + P.WHEEL_ARCH_MARGIN
    for s in (1, -1):
        cl.append(C.box(rr1 + 1.0, fr0 - 1.0, s * (W0 - 0.5), s * (W0 + 1.6), zb, zb + 13.0, "sill", COL))

    # --- bumpers
    bf = bumper(Wf, XE, +1, zb - 2.0, zb + 18.0, "A_bumper_f")
    br = bumper(Wf, XT, -1, zb - 2.0, zb + 15.0, "A_bumper_r")
    paint_box(XE + 8.0, XE + 8.3, -15.0, 15.0, zb + 3.0, zb + 12.0, "plate", "plate_f")
    for s in (1, -1):
        paint_disc_x(XE + 8.0, XE + 8.3, s * 38.0, zb + 8.0, 7.0, "lamp", "fog")

    # --- camera bracket (concept): side post on the plate's left edge + arm + back plate behind the camera board
    cb = D["camera_bb"]
    post = C.box(24.0, 36.0, 49.6, 53.6, 0.0, cb[1][2] - 6.0, "cam_post", COL)
    arm = C.box(cb[0][0] - 4.0, cb[0][0] - 0.3, -14.0, 53.6, cb[0][2] + 3.0, cb[1][2] - 2.0, "cam_arm", COL)
    gus = C.box(cb[0][0] - 4.0, 36.0, 49.6, 53.6, cb[0][2] + 3.0, cb[1][2] - 6.0, "cam_gus", COL)
    C.safe_bool(post, arm, "UNION", label="cam_arm"); C.safe_bool(post, gus, "UNION", label="cam_gus")
    post.name = "A_cam_bracket"

    keep = {s: C.box(-36.0, 50.0, s * 46.0, s * 62.0, -7.4, -4.3, "keeper", COL) for s in (1, -1)}

    # --- colours (render): body colour below, white roof above the cant rail; black flares / sills / bumpers
    bodyc = K._mat("RC_bodyA", (0.42, 0.012, 0.01), 0.30)
    render_body = body
    printed = C.copy_obj(body, "A_body_print")
    for o in lips + cl:
        C.safe_bool(printed, C.copy_obj(o), "UNION", label="flare")
    two_tone(render_body, ZR - 8.0 - 0.05, bodyc, mat("white"), pred=lambda c: c.x < XH + 6.0,
             dark=lambda c: abs(c.y) < 47.0 and wz0 + 1.0 < c.z < wz1 - 1.0 and -3.6 < c.x - xws(c.z) < 0.4)
    for o in lips + cl:
        PAINT.append((o, "black"))
    # bonnet stripes (paint): two white bands on the hood
    parts = {
        "REAR": split_x(printed, None, -5.0, "A_REAR"), "CABIN": split_x(printed, -5.0, XC, "A_CABIN"), "NOSE": split_x(printed, XC, None, "A_NOSE"),
        "BUMPER_F": bf, "BUMPER_R": br, "KEEPER_L": keep[1], "KEEPER_R": keep[-1], "CAM_BRACKET": post,
    }
    bpy.data.objects.remove(printed, do_unlink=True)
    render = [(render_body, None), (bf, "black"), (br, "black"), (keep[1], "grey"), (keep[-1], "grey"), (post, "black")]
    orient = {"REAR": "roof_down", "CABIN": "roof_down", "NOSE": "front_down", "BUMPER_F": "rear_down", "BUMPER_R": "front_down",
              "KEEPER_L": "flat", "KEEPER_R": "flat", "CAM_BRACKET": "flat"}
    info = dict(id="A", name="Compact two-box (Mini / Panda 4x4 class), camera behind the windshield top", family="H", notes=N,
                explode={"REAR": (-0.07, 0, 0.03), "CABIN": (0, 0, 0.07), "NOSE": (0.07, 0, 0.04), "BUMPER_F": (0.12, 0, 0.0), "BUMPER_R": (-0.12, 0, 0.0),
                         "KEEPER_L": (0, 0.03, -0.03), "KEEPER_R": (0, -0.03, -0.03), "CAM_BRACKET": (0, 0, 0.0)})
    return parts, render, orient, info


# ----------------------------------------------------------------------------------------------------------------------- concept B
def build_B(m, D):
    gz = D["ground_z_B_at_origin"]
    env0, env1 = D["strict_motion"]["env_bb"]
    lens = np.array(D["lens_apex_B"])
    N = {}
    XT = env0[0] - 13.0
    XF = D["lens_front_x"] + P.FRONT_WALL_AHEAD_OF_LENS + 3.5          # DERIVED: face at the belt, 14.5 mm ahead of the lens front
    ZR = max(90.0, D["upright_top"] + 6.0 + T_ROOF)                   # DERIVED: roof over the camera bracket's upright
    ZB = 26.0; ZW0 = ZB + 4.0                                         # RULE: belt; windshield base
    # RULE: windshield leans back up to 12 mm from belt to header; DERIVED limit: its inner face stays 2 mm ahead of the upright's top front edge
    RUN = max(2.0, min(12.0, (XF - D["upright_x"][1] - 2.0 - 3.4) / ((D["upright_top"] - ZW0) / (ZR - ZW0))))
    N["windshield_run_mm"] = RUN
    W0 = 82.0                                                         # RULE: slab sides, tyres 3.5 mm proud
    zb = gz + 42.0
    TUM = 6.0 / 54.0
    N.update(ZR=ZR, XT=XT, XF=XF, ZB=ZB, W0=W0, zb=zb, roof_ground_mm=ZR - gz, length_mm=XF - XT, belt_ground_mm=ZB - gz)

    def zroof_f(x):
        zr = ZR - 6.0 * (1 - G_.end_round(x, XT, 12.0, 0.0, -1))
        if x > XF - RUN:
            zr = min(zr, ZR + (ZW0 - ZR) * (x - (XF - RUN)) / RUN)
        return zr

    def Wf(x):
        return W0 * G_.end_round(x, XT, 14.0, 0.90, -1) * G_.end_round(x, XF, 24.0, 0.86, +1)

    def pf(x):
        x = min(XF, max(XT, x))
        W = Wf(x); zr = zroof_f(x)
        rrz = min(10.0, 0.45 * (zr - ZB)); zt = zr - rrz
        Wg = W - 3.0; Wgt = Wg - max(0.0, zt - ZB) * TUM
        return dict(W=W, zb=zb, rb=6.0, zsh=ZB - 5.0, Wg=Wg, zbelt=ZB, Wgt=Wgt, zroof=zr, rry=8.0, rrz=rrz)

    K._mat("RC_bodyB", (0.03, 0.22, 0.34), 0.30)
    body = shell("B_body", pf, XT, XF, 3.2, 2.0)

    # --- side glass: three windows a side
    def side_pt(s):
        return lambda x, z: (x, s * (W0 - 3.0 - (z - ZB) * TUM), z)
    z0, z1 = ZB + 5.0, ZR - 10.0 - 5.0
    wins = [("rear", [(XT + 15.0, z0), (-44.0, z0), (-44.0, z1), (XT + 19.0, z1)]),
            ("mid", [(-36.0, z0), (30.0, z0), (30.0, z1), (-36.0, z1)]),
            ("door", [(38.0, z0), (XF - 28.0, z0), (XF - 36.0, z1), (38.0, z1)])]
    for s in (1, -1):
        f = side_pt(s); nrm = (0.0, s * 1.0, TUM)
        for nm, poly in wins:
            pts = [f(x, z) for x, z in round_poly(poly, 5.0)]
            if s < 0:
                pts = pts[::-1]
            glass_panel(body, pts, nrm, f"B_glass_{nm}_{'L' if s > 0 else 'R'}")

    # --- windshield (matte dark paint) with the camera aperture = the full view pyramid + margin
    ax = np.array(D["camera_axis_B"])
    xw = lambda z: XF - RUN * (z - ZW0) / (ZR - ZW0)
    wz0, wz1 = ZW0 + 2.0, ZR - 7.0
    wpoly = [(-58.0, wz0), (58.0, wz0), (55.0, wz1), (-55.0, wz1)]
    wpts = [(xw(z), y, z) for y, z in round_poly(wpoly, 7.0)]
    pyr = G_.fov_pyramid_custom(lens, ax, P.FOV_V_DEG / 2 + P.FOV_MARGIN_DEG, P.FOV_V_DEG / 2 + P.FOV_MARGIN_DEG, P.FOV_H_DEG / 2 + P.FOV_MARGIN_DEG)
    C.safe_bool(pyr, C.box(lens[0] - 5.0, XF + 30.0, -300, 300, -300, 300, "slab", COL), "INTERSECT", label="pyr_slab")
    glass_panel(body, wpts, (ZR - ZW0, 0.0, RUN), "B_windshield", matname="glass", cut=pyr)
    # external sun visor over the windshield (a period Kombi accessory): keeps a sphere or a wall edge off the aperture from above
    xvf = lens[0] + 18.0                                               # RULE: visor front edge 18 mm ahead of the lens apex (where a 40 mm sphere wedges in a 90 deg funnel)
    zv = lens[2] + math.tan(math.radians(P.FOV_V_DEG / 2 + P.FOV_MARGIN_DEG - D["camera_pitch_deg"])) * (xvf - lens[0]) + 0.3
    vis = C.prism_xz([(xw(zv) - 2.0, zv), (xvf, zv), (xvf, zv + 2.0), (xw(zv + 7.0) - 2.0, zv + 7.0)], -52.0, 52.0, "visor", COL); C.recalc_normals(vis)
    C.safe_bool(body, vis, "UNION", label="visor")
    C.safe_bool(body, pyr, "DIFFERENCE", label="aperture")
    N["visor_z_B"] = zv

    # --- face: intake grille under the windshield, round lamps, indicators, plain round badge
    slots_h(body, XF, 38.0, [ZB - 4.5, ZB - 9.0, ZB - 13.5], 2.8, "front intake grille", "intake")
    zl = min(zb + 40.0, lens[2] - 1.9 * (XF + 2.0 - lens[0]) - 12.0)   # lamps/badge stay under the lower view edge with margin on every car variant
    for s in (1, -1):
        C.safe_bool(body, C.cylinder(s * 50.0, zl, XF - 1.0, XF + 1.2, 23.0, "lampboss", 40, COL, axis="x"), "UNION", label="lampboss")
        paint_disc_x(XF + 1.2, XF + 1.45, s * 50.0, zl, 23.0, "chrome", "lamp_ring")
        paint_disc_x(XF + 1.45, XF + 1.7, s * 50.0, zl, 19.0, "lamp", "lamp_lens")
        paint_box(XF, XF + 0.3, s * 44.0, s * 56.0, ZB - 9.5, ZB - 5.0, "amber", "indicator")
    C.safe_bool(body, C.cylinder(0.0, zl - 1.0, XF - 1.0, XF + 0.8, 16.0, "badge", 40, COL, axis="x"), "UNION", label="badge")
    paint_disc_x(XF + 0.8, XF + 1.05, 0.0, zl - 1.0, 16.0, "chrome", "badge_ring")
    paint_disc_x(XF + 1.05, XF + 1.3, 0.0, zl - 1.0, 12.0, "bodyB", "badge_face")

    # --- rear: window with louvres, engine-lid louvres (exhaust), tail lamps, LED slot
    rz0, rz1 = ZB + 8.0, ZR - 16.0
    rpts = [(XT, y, z) for y, z in round_poly([(50.0, rz0), (-50.0, rz0), (-46.0, rz1), (46.0, rz1)], 6.0)]
    glass_panel(body, rpts, (-1.0, 0.0, 0.0), "B_rear_window")
    slots_h(body, XT, 42.0, [rz1 - 5.0 - 8.0 * i for i in range(3)], 4.5, "rear window louvres", "exhaust")
    slots_h(body, XT, 36.0, [zb + 24.0 + 6.5 * i for i in range(4)], 3.5, "engine lid louvres", "exhaust")
    C.safe_bool(body, C.box(XT - 6, XT + 6, -18.0, 18.0, 22.5, 30.5, "led", COL), "DIFFERENCE", label="led")
    VENTS.append(dict(name="tail LED slot", role="exhaust", area_cm2=round(36 * 8 / 100.0, 2)))
    for s in (1, -1):
        C.safe_bool(body, C.box(XT - 1.0, XT + 1.0, s * 54.0, s * 64.0, ZB - 22.0, ZB + 0.0, "taillamp", COL), "UNION", label="taillamp")
        paint_box(XT - 1.3, XT - 1.0, s * 54.6, s * 63.4, ZB - 12.0, ZB - 0.6, "red", "tail_red")
        paint_box(XT - 1.3, XT - 1.0, s * 54.6, s * 63.4, ZB - 21.4, ZB - 13.0, "amber", "tail_amber")
    roof_slots(body, [-26.0 + 7.0 * i for i in range(7)], 28.0, 3.5, ZR, "roof vent slots", "exhaust")
    # air scoops high on the rear pillars (T2 engine air intakes): three short gills a side
    for s in (1, -1):
        for i in range(3):
            C.safe_bool(body, C.box(XT + 5.0 + 3.2 * i, XT + 6.6 + 3.2 * i, s * (W0 - 14.0), s * (W0 + 4.0), z1 - 20.0, z1, "gill", COL), "DIFFERENCE", label="gill")
    VENTS.append(dict(name="rear pillar gills", role="exhaust", area_cm2=round(2 * 3 * 1.6 * 20.0 / 100.0, 2)))

    # --- details
    for s in (1, -1):
        for xd in (34.0, XF - 26.0):
            C.safe_bool(body, C.box(xd - 0.4, xd + 0.4, s * (W0 - 0.6), s * (W0 + 3), zb - 1, ZB - 5.0, "doorline", COL), "DIFFERENCE", label="doorline")
        C.safe_bool(body, C.box(40.0, 49.0, s * (W0 - 0.5), s * (W0 + 1.3), ZB - 10.5, ZB - 8.0, "handle", COL), "UNION", label="handle")
        C.safe_bool(body, C.box(-36.0, 50.0, s * 50.0, s * (W0 - 0.8), 0.2, 1.8, "rail", COL), "UNION", label="rail")
    lips = arches(body, m, Wf, zb, 4.0, W0 + 2.5)

    bf = bumper(Wf, XF, +1, zb + 2.0, zb + 16.0, "B_bumper_f", proud=8.0)
    br = bumper(Wf, XT, -1, zb + 2.0, zb + 16.0, "B_bumper_r", proud=6.0)
    paint_box(XF + 8.0, XF + 8.3, -15.0, 15.0, zb + 4.5, zb + 13.5, "plate", "plate_f")
    keep = {s: C.box(-36.0, 50.0, s * 46.0, s * 62.0, -7.4, -4.3, "keeper", COL) for s in (1, -1)}

    bodyc = K._mat("RC_bodyB", (0.03, 0.22, 0.34), 0.30)
    printed = C.copy_obj(body, "B_body_print")
    for o in lips:
        C.safe_bool(printed, C.copy_obj(o), "UNION", label="lip")
        C.safe_bool(body, o, "UNION", label="lip_r")
    two_tone(body, ZB, bodyc, mat("white"), dark=lambda c: abs(c.y) < 52.0 and wz0 + 1.5 < c.z < min(wz1 - 1.5, zv - 0.3) and -4.5 < c.x - xw(c.z) < 0.4)
    XS = 34.0
    parts = {"REAR": split_x(printed, None, XS, "B_REAR"), "FRONT": split_x(printed, XS, None, "B_FRONT"),
             "BUMPER_F": bf, "BUMPER_R": br, "KEEPER_L": keep[1], "KEEPER_R": keep[-1]}
    bpy.data.objects.remove(printed, do_unlink=True)
    render = [(body, None), (bf, "white"), (br, "white"), (keep[1], "grey"), (keep[-1], "grey")]
    orient = {"REAR": "roof_down", "FRONT": "roof_down", "BUMPER_F": "rear_down", "BUMPER_R": "front_down", "KEEPER_L": "flat", "KEEPER_R": "flat"}
    info = dict(id="B", name="Kombi (VW T2 class cab-over), camera where it is", family="C", notes=N,
                explode={"REAR": (-0.07, 0, 0.05), "FRONT": (0.07, 0, 0.05), "BUMPER_F": (0.14, 0, 0.0), "BUMPER_R": (-0.14, 0, 0.0),
                         "KEEPER_L": (0, 0.03, -0.03), "KEEPER_R": (0, -0.03, -0.03)})
    return parts, render, orient, info


# ----------------------------------------------------------------------------------------------------------------------- camera relocation (A)
def relocate_camera(m, D):
    """Concept A hardware change: move the camera (board, lens) back above the front of the Pi stack, +4 mm up; drop the old front
    bracket and the CSI ribbon (it becomes a short ribbon straight down to the Pi's camera port; not modelled)."""
    lens = np.array(D["lens_apex_B"])
    xl = D["stack_x"][1] - 11.75                                     # RULE: lens apex 11.75 mm behind the stack's front edge (astra: X 37.0)
    dB = np.array([xl - lens[0], 0.0, 4.0])                         # RULE: +4 mm so the board clears the stack top by 4 mm
    Rm = m.B2V_np[:3, :3]; dW = Rm @ dB
    moved = []
    for name in list(m.objs):
        d = m.objs[name]
        if name.startswith("Camera_"):
            for k in ("V", "S"):
                d[k] = d[k] + dB
            for k in ("Vw", "Sw"):
                d[k] = d[k] + dW
            d["bb"] = (d["V"].min(0), d["V"].max(0)); moved.append(name)
            o = bpy.data.objects.get(name)
            if o is not None and not (o.parent and o.parent.name.startswith("Camera_")):
                o.matrix_world = Matrix.Translation(Vector(dW * 0.001)) @ o.matrix_world
        elif name.startswith("CSI_") or name == "PiMount_front_exact_STL":
            del m.objs[name]
            o = bpy.data.objects.get(name)
            if o is not None:
                bpy.data.objects.remove(o, do_unlink=True)
    D["lens_apex_B_original"] = D["lens_apex_B"]; D["camera_shift_B"] = dB.round(3).tolist()
    D["lens_apex_B"] = (lens + dB).round(3).tolist(); D["lens_front_x"] = D["lens_front_x"] + dB[0]
    cb = np.array(D["camera_bb"]) + dB; D["camera_bb"] = cb.round(2).tolist()
    D["camera_moved_objects"] = moved
    log("camera relocated by (B mm)", dB.round(2).tolist(), "objects:", moved)


# ----------------------------------------------------------------------------------------------------------------------- checks
def cam_metrics(apex, ax, pts, fh, fv, margin=5.0):
    apex = np.array(apex, float); ax = np.array(ax, float); ax /= np.linalg.norm(ax)
    right = np.cross(ax, [0, 0, 1.0]); right /= np.linalg.norm(right); up = np.cross(right, ax)
    q = pts - apex; al = q @ ax; rr = q @ right; uu = q @ up
    ah = al > 0.5
    h = np.degrees(np.arctan2(rr[ah], al[ah])); v = np.degrees(np.arctan2(uu[ah], al[ah]))
    inside = (np.abs(h) < fh / 2) & (np.abs(v) < fv / 2)
    out = dict(fov=[fh, fv], points_inside_view=int(inside.sum()))
    th = math.tan(math.radians(fv / 2))
    if inside.any():
        vin = v[inside]; hin = h[inside]
        low = vin < 0
        vt = float(vin[low].max()) if low.any() else -fv / 2
        out["bottom_band_deg"] = round(vt + fv / 2, 2)
        out["bottom_band_fraction_of_rows"] = round((th - math.tan(math.radians(-vt))) / (2 * th), 3)
        out["bottom_band_h_range_deg"] = [round(float(hin[low].min()), 1), round(float(hin[low].max()), 1)] if low.any() else None
        out["upper_half_points"] = int((vin >= 0).sum())
        # band at the image centre column (|h| < 5 deg)
        cc = low & (np.abs(hin) < 5.0)
        out["bottom_band_deg_centre"] = round(float(vin[cc].max()) + fv / 2, 2) if cc.any() else 0.0
    else:
        out["bottom_band_deg"] = 0.0; out["bottom_band_fraction_of_rows"] = 0.0; out["upper_half_points"] = 0
    no = ~inside
    if no.any():
        hv = h[no]; vv = v[no]
        top = vv[(vv > 0) & (np.abs(hv) < fh / 2)]; bot = vv[(vv < 0) & (np.abs(hv) < fh / 2)]; sd = np.abs(hv[np.abs(vv) < fv / 2])
        out["top_margin_deg"] = round(float(top.min() - fv / 2), 2) if len(top) else None
        out["bottom_margin_deg"] = round(float((-bot).min() - fv / 2), 2) if len(bot) else None
        out["side_margin_deg"] = round(float(sd.min() - fh / 2), 2) if len(sd) else None
    cand = [out.get(k) for k in ("top_margin_deg", "bottom_margin_deg", "side_margin_deg") if out.get(k) is not None]
    out["clear_with_margin"] = bool(out["points_inside_view"] == 0 and (not cand or min(cand) >= margin))
    return out


def run_checks(m, D, parts, info, orient):
    t0 = time.time(); rng = np.random.default_rng(11); R = {}
    body = {}
    for nm, o in parts.items():
        V, T, Ss = K.part_cloud(o, P.SURFACE_SAMPLE_MM, rng)
        body[nm] = dict(V=V, T=T, S=Ss)
    allV = []; allT = []; off = 0
    for nm, b in body.items():
        allV.append(b["V"]); allT.append(b["T"] + off); off += len(b["V"])
    bvh = K.bvh_from_cloud_tris(np.vstack(allV), np.vstack(allT))
    sV = []; sT = []; off = 0
    for nm, b in body.items():
        if nm != "CAM_BRACKET":
            sV.append(b["V"]); sT.append(b["T"] + off); off += len(b["V"])
    bvh_shell = K.bvh_from_cloud_tris(np.vstack(sV), np.vstack(sT))
    shellS = np.vstack([b["S"] for nm, b in body.items() if nm != "CAM_BRACKET"])
    # 1. static clearances per class (the camera bracket is hardware: its own contact with the camera is by design)
    clr = {}
    for name, d in m.objs.items():
        pts = d["S"]
        dist, p = K.min_dist_points_to_bvh(pts, bvh_shell if name.startswith("Camera_") else bvh, cap=2500, rng=rng)
        clr[name] = dict(cls=d["cls"], min_mm=round(dist, 2), at_B=p)
    R["clearance_by_class"] = {}
    for cls in ("fragile", "cable", "tub", "tyre", "hard"):
        items = sorted(((v["min_mm"], k) for k, v in clr.items() if v["cls"] == cls))
        R["clearance_by_class"][cls] = dict(min_mm=items[0][0] if items else None, closest=[(k, v) for v, k in items[:6]])
    R["interference"] = [(k, v["min_mm"]) for k, v in clr.items() if v["cls"] in ("hard", "tyre", "tub", "fragile") and v["min_mm"] < 0.15]
    R["fragile_rigid_min_mm"] = min([v["min_mm"] for k, v in clr.items() if v["cls"] == "fragile" and not k.startswith("CSI_")] or [None])
    R["ribbon_min_mm"] = min([v["min_mm"] for k, v in clr.items() if k.startswith("CSI_")] or [None]) if any(k.startswith("CSI_") for k in clr) else None
    log("clearance by class:", {k: v["min_mm"] for k, v in R["clearance_by_class"].items()}, "interference:", R["interference"][:8])
    # 2. tyre envelope
    dist, p = K.min_dist_points_to_bvh(m.tyre_env, bvh, cap=25000, rng=rng)
    sh = [v["min_mm"] for k, v in clr.items() if k.startswith(("Shock_", "Tower_"))]
    R["steering_suspension"] = dict(tyre_envelope_min_mm=round(dist, 2), at_B=p, required_mm=5.0, pass_=dist >= 4.95, shocks_towers_min_mm=min(sh) if sh else None,
                                    lock_deg=P.STEERING_LOCK_DEG, bump_mm=P.WHEEL_BUMP, droop_mm=P.WHEEL_DROOP)
    log("steering/suspension:", R["steering_suspension"])
    # 3. camera view
    camS = np.vstack([K.part_cloud(o, 1.2, rng)[2] for nm, o in parts.items()])
    R["camera"] = {"pin120x80": cam_metrics(D["lens_apex_B"], D["camera_axis_B"], camS, 120.0, 80.0),
                   "cm2_62x49": cam_metrics(D["lens_apex_B"], D["camera_axis_B"], camS, 62.2, 48.8),
                   "pitch_deg": D["camera_pitch_deg"], "lens_apex_B": D["lens_apex_B"], "lens_ground_mm": D["lens_apex_B"][2] - D["ground_z_B_at_origin"]}
    # pitch sensitivity (+-5 deg about the lens)
    sens = {}
    axv = np.array(D["camera_axis_B"])
    for dp in (-5.0, 5.0):
        a = math.radians(dp); ca, sa = math.cos(a), math.sin(a)
        ax2 = np.array([axv[0] * ca + axv[2] * sa, 0.0, -axv[0] * sa + axv[2] * ca])     # dp > 0: more nose-down
        mm_ = cam_metrics(D["lens_apex_B"], ax2, camS, 120.0, 80.0)
        sens[f"pitch_{dp:+.0f}"] = dict(axis=ax2.round(4).tolist(), bottom_band_deg=mm_["bottom_band_deg"], rows=mm_["bottom_band_fraction_of_rows"],
                                        points_inside=mm_["points_inside_view"], clear_with_margin=mm_["clear_with_margin"])
    R["camera"]["pitch_sensitivity_120x80"] = sens
    log("camera:", json.dumps(R["camera"]))
    # 4. smoke sweep (round-3 harness: walls yaw 0/30/90 + roof, 40 mm sphere front/left/rear/roof/front-down-20, 15 mm edge x4)
    toV = m.to_V
    car_parts = []; car_lbl = []; lblnames = []
    for name, d in m.objs.items():
        if d["cls"] in ("hard", "tyre", "tub", "fragile"):
            car_parts.append(d["Sw"]); car_lbl.append(np.full(len(d["Sw"]), len(lblnames))); lblnames.append(name)
    for nm, b in body.items():
        Sw = toV(b["S"]); car_parts.append(Sw); car_lbl.append(np.full(len(Sw), len(lblnames))); lblnames.append("BODY:" + nm)
    car = np.vstack(car_parts); car_lbl = np.concatenate(car_lbl)
    frag_names = [n for n, d in m.objs.items() if d["cls"] == "fragile" and not n.startswith("CSI_")]
    fragV = np.vstack([m.objs[n]["Sw"] for n in frag_names])
    frag_lbl = np.concatenate([np.full(len(m.objs[n]["Sw"]), i) for i, n in enumerate(frag_names)])
    cabV = np.vstack([d["Sw"] for n, d in m.objs.items() if d["cls"] == "cable"] + [d["Sw"] for n, d in m.objs.items() if n.startswith("CSI_")])
    K.SMOKE = True
    P.DEFLECTION_BUMPER = P.DEFLECTION_HULL          # these bumpers are plain rigid bars: no crush credit
    sw = K.sweep_set(m, D, None, P, car, car_lbl, fragV, frag_lbl, cabV, lblnames, frag_names, "smoke_rigid_fragile")
    R["impactor_sweeps"] = sw["sweeps"]; R["impactor_summary"] = sw["summary"]
    R["impactor_note"] = ("Fragile set = Pi, HAT, cooler, connectors, camera (rigid parts). The CSI ribbon and the soft leads are reported as "
                          "cable_raw_mm per case, not as pass/fail (round 3 handled them with 'dressed' sets). Bumpers get 1 mm deflection like the hull.")
    # 5. parts, mass
    Rm = {"roof_down": Matrix(((1, 0, 0), (0, -1, 0), (0, 0, -1))), "front_down": Matrix(((0, -1, 0), (0, 0, 1), (-1, 0, 0))),
          "rear_down": Matrix(((0, 1, 0), (0, 0, 1), (1, 0, 0))), "flat": Matrix(((1, 0, 0), (0, 1, 0), (0, 0, 1)))}
    pinfo = {}
    for nm, o in parts.items():
        c = C.copy_obj(o, nm + "_print"); C.transform_mesh(c, Rm[orient[nm]].to_4x4())
        (x0, x1), (y0, y1), (z0, z1) = C.bbox(c)
        C.transform_mesh(c, Matrix.Translation((-(x0 + x1) / 2, -(y0 + y1) / 2, -z0)))
        vol = C.volume_mm3(o); man, bad = C.is_manifold(o)
        size = [round(x1 - x0, 1), round(y1 - y0, 1), round(z1 - z0, 1)]
        pinfo[nm] = dict(size_mm=size, fits_180=all(s <= P.BED for s in size), volume_cm3=round(vol / 1000, 2), mass_g_solid=round(vol / 1000 * 1.27, 1),
                         orientation=orient[nm], manifold=man, nonmanifold_edges=bad)
        os.makedirs(os.path.join(OUT, "stl"), exist_ok=True)
        pinfo[nm]["stl_triangles"] = int(BB.write_stl(os.path.join(OUT, "stl", nm + ".stl"), [c]))
        bpy.data.objects.remove(c, do_unlink=True)
        log(f"part {nm}: {size} mm, {pinfo[nm]['mass_g_solid']} g solid, manifold={man} ({bad}), {pinfo[nm]['stl_triangles']} tris")
    R["parts"] = pinfo
    body_g = sum(v["mass_g_solid"] for k, v in pinfo.items() if k != "CAM_BRACKET")
    R["mass"] = dict(body_solid_g=round(body_g, 1), hardware_g=11.44, body_plus_hardware_solid_g=round(body_g + 11.44, 1),
                     cam_bracket_solid_g=pinfo.get("CAM_BRACKET", {}).get("mass_g_solid"), soft_limit_g=180.0,
                     note="solid PETG 1.27 g/cm3; for walls <= 3.2 mm the common basis (4 perimeters) is solid too; mass_common.py gives the voxel figure")
    # 6. vents
    R["vents"] = dict(items=VENTS, intake_cm2=round(sum(v["area_cm2"] for v in VENTS if v["role"] == "intake"), 1),
                      exhaust_cm2=round(sum(v["area_cm2"] for v in VENTS if v["role"] == "exhaust"), 1),
                      note="cut openings only (nominal slot areas); the camera aperture and the open floor are not counted")
    gmin = min(float(b["V"][:, 2].min()) for nm, b in body.items() if nm != "CAM_BRACKET") - D["ground_z_B_at_origin"]
    R["ground_clearance_body_mm"] = round(gmin, 1)
    R["elapsed_s"] = round(time.time() - t0, 1)
    return R


# ----------------------------------------------------------------------------------------------------------------------- renders
def do_renders(m, D, info, placed, which, quick, tag="fable"):
    rd = os.path.join(OUT, "renders"); os.makedirs(rd, exist_ok=True)
    BC.studio()
    if quick:
        P.RENDER_SAMPLES = 20; P.RENDER_RES = (700, 500)
    cid = info["id"]; centre = Vector((0.105, 0.0, 0.095)); out = {}
    want = lambda k: which == "all" or k in which.split(",")
    nm_ = lambda v: os.path.join(rd, f"{tag}_{cid}_{v}.png")
    if want("front34"):
        K._render(nm_("front34"), K._cam("c_f34", (0.66, 0.50, 0.33), centre, lens=50), P); out["front34"] = nm_("front34")
    if want("side"):
        K._render(nm_("side"), K._cam("c_side", (0.105, 1.3, 0.085), (0.105, 0.0, 0.085), ortho=0.40), P); out["side"] = nm_("side")
    if want("rear34"):
        K._render(nm_("rear34"), K._cam("c_r34", (-0.46, -0.52, 0.33), centre, lens=50), P); out["rear34"] = nm_("rear34")
    if want("front"):
        K._render(nm_("front"), K._cam("c_front", (1.3, 0.0, 0.10), (0.0, 0.0, 0.10), ortho=0.30), P); out["front"] = nm_("front")
    if want("rear"):
        K._render(nm_("rear"), K._cam("c_rear", (-1.3, 0.0, 0.10), (0.0, 0.0, 0.10), ortho=0.30), P); out["rear"] = nm_("rear")
    if want("top"):
        cam = K._cam("c_top", (0.08, 0.0, 1.3), (0.08, 0.0, 0.0), ortho=0.40); cam.rotation_euler = (0, 0, 0)
        K._render(nm_("top"), cam, P); out["top"] = nm_("top")
    if want("pov"):
        apex = Vector(m.to_V(np.array([D["lens_apex_B"]]))[0]) * 0.001
        axv = m.B2V.to_3x3() @ Vector(D["camera_axis_B"])
        for vtag, (fh, fv) in (("pov", (120.0, 80.0)), ("pov_cm2", (62.2, 48.8))):
            cd = bpy.data.cameras.new("c_" + vtag); cam = bpy.data.objects.new("c_" + vtag, cd)
            bpy.context.scene.collection.objects.link(cam)
            fwd = axv.normalized(); rgt = fwd.cross(Vector((0, 0, 1))).normalized(); upv = rgt.cross(fwd).normalized()
            o_ = apex + fwd * 0.0002
            cam.matrix_world = Matrix(((rgt.x, upv.x, -fwd.x, o_.x), (rgt.y, upv.y, -fwd.y, o_.y), (rgt.z, upv.z, -fwd.z, o_.z), (0, 0, 0, 1)))
            cd.sensor_fit = "HORIZONTAL"; cd.angle_x = math.radians(fh); cd.clip_start = 0.001
            aspect = math.tan(math.radians(fh / 2)) / math.tan(math.radians(fv / 2))
            hpx = 1400 if not quick else 700; vpx = int(round(hpx / aspect))
            K._render(nm_(vtag), cam, P, w=hpx, h=vpx, samples=32); out[vtag] = nm_(vtag)
    if want("exploded"):
        saved = {nm: o.matrix_world.copy() for nm, o in placed.items()}
        for nm, o in placed.items():
            if nm in info["explode"]:
                o.matrix_world = Matrix.Translation(Vector(info["explode"][nm])) @ o.matrix_world
        K._render(nm_("exploded"), K._cam("c_expl", (0.66, 0.56, 0.46), (0.11, 0.0, 0.12), lens=42), P); out["exploded"] = nm_("exploded")
        for nm, o in placed.items():
            o.matrix_world = saved[nm]
    return out


def place(o, m, col, name):
    c = C.copy_obj(o, name)
    c.hide_viewport = False; c.hide_render = False
    c.matrix_world = Matrix.Scale(0.001, 4) @ m.B2V.copy()
    for cc in list(c.users_collection):
        cc.objects.unlink(c)
    col.objects.link(c)
    return c


OUT = None


def main():
    global COL, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--concept", default="A", choices=("A", "B"))
    ap.add_argument("--variant", default="astra", choices=list(BB.VARIANT_BLEND))
    ap.add_argument("--checks", default="smoke", choices=("none", "smoke"))
    ap.add_argument("--renders", default="all")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--thin", action="store_true", help="1.2 mm side skin / 1.6 mm roof (below the 1.6 / 2.4 rule): mass study only")
    ap.add_argument("--mono", action="store_true", help="also render front34 as printed in one colour (no paint)")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = ap.parse_args(argv)
    t0 = time.time()
    blend = os.path.join(ROOT, BB.VARIANT_BLEND[a.variant])
    bpy.ops.wm.open_mainfile(filepath=blend)
    base = os.path.join(HERE, a.concept)
    OUT = base if a.variant == "astra" else os.path.join(base, "variant_" + a.variant)
    if a.thin:
        global T_SIDE, T_ROOF
        T_SIDE, T_ROOF = 1.2, 1.6; OUT = os.path.join(base, "thin_skin_study")
    os.makedirs(OUT, exist_ok=True)
    m = BB.Model(P.SURFACE_SAMPLE_MM); BB._MODEL = m
    D = BB.derive_keepouts(m)
    D["strict_motion"] = BC.strict_motion(m, D)
    if a.concept == "A":
        relocate_camera(m, D)
    COL = bpy.data.collections.new("REALCAR_B_mm"); bpy.context.scene.collection.children.link(COL)
    parts, render, orient, info = (build_A if a.concept == "A" else build_B)(m, D)
    log("notes:", json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in info["notes"].items()}))
    result = dict(concept=a.concept, name=info["name"], family=info["family"], variant=a.variant, derived=D, notes=info["notes"], csg_failures=C.FAILED)
    def dump():
        with open(os.path.join(OUT, "checks.json"), "w") as f:
            json.dump(result, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    if a.checks != "none":
        result["checks"] = run_checks(m, D, parts, info, orient)
    dump()
    # place on the car
    colcar = bpy.data.collections.new("REALCAR_on_car"); bpy.context.scene.collection.children.link(colcar)
    placed = {}
    for o, mt in render:
        c = place(o, m, colcar, o.name + "_on_car")
        if mt is not None:
            c.data.materials.clear(); c.data.materials.append(mat(mt))
        placed[o.name] = c
    paint = []
    for i, (o, mt) in enumerate(PAINT):
        c = place(o, m, colcar, f"paint_{i:03d}_{o.name}")
        c.data.materials.clear(); c.data.materials.append(mat(mt)); paint.append(c)
    # explode map: render objects are named after the builder objects, map part names for the exploded view
    for o in list(COL.objects) + list(parts.values()) + [o for o, _ in render] + [o for o, _ in PAINT]:
        o.hide_render = True; o.hide_viewport = True
    allp = dict(placed); allp.update({c.name: c for c in paint})
    if a.variant == "astra" or a.checks != "none":
        BB.export_assembly(allp, OUT)
        # print parts on the car (vehicle frame, mm) as one STL
        tmp = [place(o, m, colcar, "tmp_" + nm) for nm, o in parts.items()]
        Mm = Matrix.Scale(1000.0, 4)
        chunks = []
        for o in tmp:
            o.data.calc_loop_triangles(); M = Mm @ o.matrix_world
            V = np.array([tuple(M @ v.co) for v in o.data.vertices], dtype=np.float32)
            T = np.array([tuple(t.vertices) for t in o.data.loop_triangles], dtype=np.int64)
            chunks.append(V[T])
        import struct
        Pp = np.concatenate(chunks); nrm = np.cross(Pp[:, 1] - Pp[:, 0], Pp[:, 2] - Pp[:, 0]); ln = np.linalg.norm(nrm, axis=1, keepdims=True); ln[ln == 0] = 1
        rec = np.zeros(len(Pp), dtype=np.dtype([("n", np.float32, 3), ("v", np.float32, (3, 3)), ("a", np.uint16)])); rec["n"] = (nrm / ln).astype(np.float32); rec["v"] = Pp
        with open(os.path.join(OUT, "body_parts_on_car_mm.stl"), "wb") as f:
            f.write(b"piracer real_car_v2 body parts, vehicle frame, mm".ljust(80, b" ")); f.write(struct.pack("<I", len(Pp))); f.write(rec.tobytes())
        for o in tmp:
            bpy.data.objects.remove(o, do_unlink=True)
    if a.renders != "none":
        result["renders"] = do_renders(m, D, info, placed, a.renders, a.quick)
        if a.mono:
            grey = K._mat("RC_mono", (0.42, 0.012, 0.01) if a.concept == "A" else (0.03, 0.22, 0.34), 0.4)
            for c in placed.values():
                c.data.materials.clear(); c.data.materials.append(grey)
            for c in paint:
                if "sill" in c.name or "archlip" in c.name:
                    c.data.materials.clear(); c.data.materials.append(grey)
                else:
                    c.hide_render = True
            rd = os.path.join(OUT, "renders")
            K._render(os.path.join(rd, f"fable_{a.concept}_front34_as_printed_one_colour.png"), K._cam("c_f34m", (0.66, 0.50, 0.33), Vector((0.105, 0.0, 0.095)), lens=50), P)
    result["csg_failures"] = C.FAILED
    result["elapsed_s"] = round(time.time() - t0, 1)
    dump()
    if a.variant == "astra" and not a.quick:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "realcar.blend"), copy=True)
    log(f"done in {time.time()-t0:.0f} s -> {OUT}")


if __name__ == "__main__":
    main()
