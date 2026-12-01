"""PiRacer bodywork round 5: a faceted body inspired by a Cybertruck (Fable 5.2, 2026-11-10). Headless Blender, CPU only.
Usage (from the workspace root piracer_bodywork_fable/):
  ./run_blender.sh out_bodywork/cybertruck_v1/build_cyber.py -- [--variant astra|fable|roll4] [--checks none|smoke] [--renders none|all|a,b]
        [--quick] [--bare] [--thin]
Concept D: flat panels only, peaked roofline with the apex over the front of the Pi stack, trapezoid arches, full-width light bars.
HARDWARE CHANGE: the camera moves down and forward into the front light bar (new low bracket); the 120 x 80 view is then clear.
Silhouette and construction language only: no logos, badges or lettering. realcar_lib.py is an unchanged copy of
../real_car_v2/build_realcar.py (checks, render rig, helpers). Nothing here is verified on the real car."""
import sys, os, json, math, argparse, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import realcar_lib as RC
import bpy, bmesh
import numpy as np
from mathutils import Vector, Matrix
P, C, G_, K, BB, BC = RC.P, RC.C, RC.G_, RC.K, RC.BB, RC.BC
log = BB.log
LENS_GROUND = 83.0        # RULE: lens height above the ground in the front light bar (was 135.5 in the model)
TUM = 0.35                # RULE: upper side panels lean in 19 deg
CH = 5.0                  # RULE: sill chamfer


def sec(W, zb, zc, Wt, zr):
    left = [(W - CH, zb), (W, zb + CH), (W, zc), (Wt, zr)]
    return left + [(-y, z) for y, z in reversed(left)]


def loft_sections(name, stations):
    st = []
    for x, loop in stations:
        if not G_.is_ccw(loop):
            loop = list(reversed(loop))
        st.append((x, loop))
    return RC.S.loft(name, st, RC.COL)


def clean(o):
    """Weld, drop degenerate faces, triangulate: STL-ready mesh."""
    bm = bmesh.new(); bm.from_mesh(o.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=2e-4)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=2e-4)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=2e-4)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=2e-4)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bad = sum(1 for e in bm.edges if not e.is_manifold)
    bm.to_mesh(o.data); bm.free(); o.data.update()
    return bad


def relocate_camera(m, D, target_apex_B):
    lens = np.array(D["lens_apex_B"]); dB = np.array(target_apex_B) - lens
    dW = m.B2V_np[:3, :3] @ dB
    for name in list(m.objs):
        d = m.objs[name]
        if name.startswith("Camera_"):
            for k in ("V", "S"):
                d[k] = d[k] + dB
            for k in ("Vw", "Sw"):
                d[k] = d[k] + dW
            d["bb"] = (d["V"].min(0), d["V"].max(0))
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
    D["camera_bb"] = (np.array(D["camera_bb"]) + dB).round(2).tolist()
    log("camera relocated by (B mm)", dB.round(2).tolist())


def roof_requirements(m, W):
    """(x, z_required_outer) points from the car model: rigid fragile +11 (10 mm roof keep-out + 1 mm deflection), cables +3 +skin,
    other hard parts above the plate +2 +skin. Only what the roof has to cover (|y| < W, above the plate)."""
    req = []
    for n, d in m.objs.items():
        if n.startswith(("Camera_", "CSI_")):
            continue
        S_ = d["S"]; S_ = S_[(np.abs(S_[:, 1]) < W) & (S_[:, 2] > 2.0)]
        if not len(S_):
            continue
        add = 11.0 if d["cls"] == "fragile" else (3.0 + 1.2 * RC.T_ROOF if d["cls"] == "cable" else 2.0 + 1.2 * RC.T_ROOF)
        if d["cls"] in ("tyre",):
            continue
        req.append(np.c_[S_[:, 0], S_[:, 2] + add])
    return np.vstack(req)


def build_D(m, D):
    N = {}
    gz = D["ground_z_B_at_origin"]
    env0, env1 = D["strict_motion"]["env_bb"]
    W0 = 74.0
    zb = gz + 34.0
    XT = env0[0] - 43.0                                   # RULE: rear overhang about 70 mm behind the rear axle
    XN = env1[0] + 30.0                                   # RULE: nose 30 mm ahead of the front tyre envelope
    zl = gz + LENS_GROUND                                 # lens height (B)
    ZN = zl + 20.5                                        # nose top edge: the hood must be 11 mm above the camera board (10 mm keep-out + 1)
    ZT = gz + 112.0                                       # RULE: tail top edge
    # camera into the nose: lens front 11 mm behind the face (round-3 optimum), same pitch
    lens_target = [XN - P.FRONT_WALL_AHEAD_OF_LENS - (D["lens_front_x"] - D["lens_apex_B"][0]), 0.0, zl]
    relocate_camera(m, D, lens_target)
    lens = np.array(D["lens_apex_B"])
    # apex from the keep-out clouds: lowest apex such that the two straight roof lines N-A and A-T clear every requirement;
    # the nose edge is then raised until the hood is 12.5 mm above the camera board's rear top corner (10 mm keep-out + skin effects), twice
    req = roof_requirements(m, W0 - 2.0)
    req = req[(req[:, 0] > XT + 3) & (req[:, 0] < XN - 3)]
    cbb = D["camera_bb"]
    for _ in range(4):
        best = None
        for xa in np.arange(D["stack_x"][0] + 10.0, D["stack_x"][1] + 12.0, 1.0):
            f = req[req[:, 0] >= xa]; r = req[req[:, 0] < xa]
            za_f = (ZN + (f[:, 1] - ZN) * (XN - xa) / (XN - f[:, 0])).max() if len(f) else ZN
            za_r = (ZT + (r[:, 1] - ZT) * (xa - XT) / (r[:, 0] - XT)).max() if len(r) else ZT
            za = max(za_f, za_r)
            if best is None or za < best[1]:
                best = (float(xa), float(za))
        tanf = (best[1] + 0.3 - ZN) / (XN - best[0])
        need = cbb[1][2] + 12.5 - tanf * (XN - cbb[0][0])
        if need <= ZN + 0.05:
            break
        ZN = need
    XA, ZA = best[0], best[1] + 0.3
    slope_f = math.degrees(math.atan2(ZA - ZN, XN - XA)); slope_r = math.degrees(math.atan2(ZA - ZT, XA - XT))
    ZCN, ZCT = ZN - 7.0, ZT - 9.0                         # crease (shoulder) line, straight from nose to tail
    zc = lambda x: ZCN + (ZCT - ZCN) * (XN - x) / (XN - XT)
    zr = lambda x: (ZN + (ZA - ZN) * (XN - x) / (XN - XA)) if x >= XA else (ZT + (ZA - ZT) * (x - XT) / (XA - XT))
    PLN, PLT = 16.0, 12.0                                 # plan chamfers at nose and tail
    def Wf(x):
        if x > XN - PLN:
            return W0 - 9.0 * (x - (XN - PLN)) / PLN
        if x < XT + PLT:
            return W0 - 6.0 * ((XT + PLT) - x) / PLT
        return W0
    def outer(x):
        W = Wf(x); return sec(W, zb, zc(x), W - (zr(x) - zc(x)) * TUM, zr(x))
    def inner(x, x0, x1):
        k = RC.T_ROOF
        xs_ = [min(x1, max(x0, x + dx)) for dx in (-k, 0.0, k)]
        W = min(Wf(v) for v in xs_); z_r = min(zr(v) for v in xs_); z_c = min(zc(v) for v in xs_)
        loop = sec(W, zb, z_c, W - (z_r - z_c) * TUM, z_r)
        if not G_.is_ccw(loop):
            loop = list(reversed(loop))
        t = RC.T_SIDE
        return C.offset_convex(loop, [t, t, t, RC.T_ROOF, t, t, t, -6.0])
    knots = [XT, XT + PLT, XA, XN - PLN, XN]
    body = loft_sections("D_body", [(x, outer(x)) for x in knots])
    xi = sorted(set([XT + 2.0, XT + PLT, XA - 2.4, XA, XA + 2.4, XN - PLN, XN - 3.2] + list(np.arange(XT + 4.0, XN - 4.0, 6.0))))
    void = loft_sections("D_void", [(x, inner(x, XT, XN)) for x in xi])
    v0 = C.volume_mm3(body); C.difference(body, void); v1 = C.volume_mm3(body)
    log(f"shell D: solid {v0/1000:.0f} cm3 -> shell {v1/1000:.0f} cm3")
    if not (0.01 * v0 < v1 < 0.5 * v0):
        C.FAILED.append(("D_void", "DIFFERENCE", v0, v1))
    N.update(XT=XT, XN=XN, XA=XA, ZA=ZA, ZN=ZN, ZT=ZT, W0=W0, zb=zb, roof_ground_mm=ZA - gz, length_mm=XN - XT + 6.0, nose_top_ground_mm=ZN - gz, tail_top_ground_mm=ZT - gz,
             front_slope_deg=slope_f, rear_slope_deg=slope_r, apex_from_nose_fraction=(XN - XA) / (XN - XT), lens_ground_mm=zl - gz)

    # --- front: brow (light-bar housing = visor), camera slot = the view pyramid + 5 deg, bumper intake
    ax = np.array(D["camera_axis_B"])
    ttop = math.tan(math.radians(P.FOV_V_DEG / 2 + P.FOV_MARGIN_DEG - D["camera_pitch_deg"]))
    xbf = lens[0] + 18.0                                              # brow front edge 18 mm ahead of the lens apex (as B's visor)
    zbrow = lens[2] + ttop * (xbf - lens[0]) + 0.3
    wn = Wf(XN)
    brow = C.prism_xz([(XN - 4.0, zbrow), (xbf, zbrow), (xbf, zbrow + 3.0), (XN - 4.0, zr(XN - 4.0))], -(wn - 1.0), wn - 1.0, "brow", RC.COL); C.recalc_normals(brow)
    C.safe_bool(body, brow, "UNION", label="brow")
    pyr = G_.fov_pyramid_custom(lens, ax, P.FOV_V_DEG / 2 + P.FOV_MARGIN_DEG, P.FOV_V_DEG / 2 + P.FOV_MARGIN_DEG, P.FOV_H_DEG / 2 + P.FOV_MARGIN_DEG)
    C.safe_bool(pyr, C.box(lens[0] - 4.0, XN + 30.0, -300, 300, -300, 300, "slab", RC.COL), "INTERSECT", label="pyr_slab")
    C.safe_bool(body, pyr, "DIFFERENCE", label="camera_slot")
    for s in (1, -1):                                                 # light strip on the brow face, left and right of the slot region
        RC.paint_box(xbf, xbf + 0.25, s * 3.0, s * (wn - 3.0), zbrow + 0.4, zbrow + 2.6, "lamp", "bar_front")
    RC.slots_h(body, XN, 38.0, [zb + 20.0, zb + 26.0], 3.0, "bumper intake slots", "intake")
    RC.paint_box(XN, XN + 0.25, -(wn - 2.0), wn - 2.0, zb + 12.0, zb + 31.0, "black", "lower_grille")

    # --- rear: red light bar, tailgate gap (exhaust + tail LED window), tonneau slats (exhaust)
    wt = Wf(XT)
    RC.paint_box(XT - 0.25, XT, -(wt - 4.0), wt - 4.0, ZT - 6.0, ZT - 2.5, "red", "bar_rear")
    C.safe_bool(body, C.box(XT - 6, XT + 6, -50.0, 50.0, 22.5, 27.0, "tailgap", RC.COL), "DIFFERENCE", label="tailgap")
    RC.VENTS.append(dict(name="tailgate gap", role="exhaust", area_cm2=round(100 * 4.5 / 100.0, 2)))
    xs_t = [x for x in np.arange(XT + 16.0, XA - 62.0, 8.0)]
    for x in xs_t:
        C.safe_bool(body, C.box(x - 1.25, x + 1.25, -40.0, 40.0, zr(x) - 8.0, zr(x) + 4.0, "slat", RC.COL), "DIFFERENCE", label="slat")
    RC.VENTS.append(dict(name="tonneau slats", role="exhaust", area_cm2=round(len(xs_t) * 2.5 * 80.0 / 100.0, 2)))

    # --- glass: side wedges on the upper panels, windshield + roof glass on the roof planes (recess + dark paint)
    dzc = (ZCT - ZCN) / (XT - XN)                                      # d zc / d x
    Dh = lambda x: zr(x) - zc(x)
    for s in (1, -1):
        f = lambda x, d, s=s: (x, s * (W0 - TUM * d), zc(x) + d)
        n = np.cross([1.0, 0.0, dzc], [0.0, -s * TUM, 1.0])
        if n[1] * s < 0:
            n = -n
        xg0, xg1 = XA + 0.62 * (XN - PLN - XA), XA - 0.42 * (XA - XT)
        polys = [("front", [(xg0, 3.0), (XA + 4.0, 3.0), (XA + 4.0, Dh(XA + 4.0) - 4.5), (xg0, max(3.6, Dh(xg0) - 4.5))]),
                 ("rear", [(XA - 4.0, 3.0), (xg1, 3.0), (xg1, max(3.6, Dh(xg1) - 4.5)), (XA - 4.0, Dh(XA - 4.0) - 4.5)])]
        for nm, poly in polys:
            pts = [f(x, d) for x, d in poly]
            if s < 0:
                pts = pts[::-1]
            RC.glass_panel(body, pts, n, f"D_glass_{nm}_{'L' if s > 0 else 'R'}")
    Wt = lambda x: W0 - Dh(x) * TUM
    xw0, xw1 = XA + 3.0, XA + 0.60 * (XN - PLN - XA)
    wpts = [(xw0, Wt(xw0) - 5.0, zr(xw0)), (xw1, Wt(xw1) - 5.0, zr(xw1)), (xw1, -(Wt(xw1) - 5.0), zr(xw1)), (xw0, -(Wt(xw0) - 5.0), zr(xw0))]
    RC.glass_panel(body, wpts, (ZA - ZN, 0.0, XN - XA), "D_windshield", matname="glassd")
    xr0, xr1 = XA - 3.0, XA - 30.0
    rpts = [(xr0, Wt(xr0) - 5.0, zr(xr0)), (xr0, -(Wt(xr0) - 5.0), zr(xr0)), (xr1, -(Wt(xr1) - 5.0), zr(xr1)), (xr1, Wt(xr1) - 5.0, zr(xr1))]
    RC.glass_panel(body, rpts, (-(ZA - ZT), 0.0, XA - XT), "D_roof_glass", matname="glassd")

    # --- details: door shut lines, cab/bed line, mount rails
    for s in (1, -1):
        for xd in (XA - 30.0, XA + 12.0, XA - 78.0):
            C.safe_bool(body, C.box(xd - 0.4, xd + 0.4, s * (W0 - 0.6), s * (W0 + 3), zb + CH, zc(xd) - 0.5, "doorline", RC.COL), "DIFFERENCE", label="doorline")
        C.safe_bool(body, C.box(-36.0, 50.0, s * 50.0, s * (W0 - 0.8), 0.2, 1.8, "rail", RC.COL), "UNION", label="rail")

    # --- trapezoid arches (contain the strict envelope + 5 mm) and hollow black flares
    env = m.tyre_env; lips = []
    for sel in (env[:, 0] > 0, env[:, 0] < 0):
        hull = G_.arch_polygon(env[sel], P.WHEEL_ARCH_MARGIN)
        hx = np.array(hull)
        x0, x1, zt_ = hx[:, 0].min(), hx[:, 0].max(), hx[:, 1].max()
        m1 = (hx[:, 0] + hx[:, 1]).max(); m2 = (-hx[:, 0] + hx[:, 1]).max()
        poly = [(x0, zb - 60.0), (x1, zb - 60.0), (x1, m1 - x1), (m1 - zt_, zt_), (zt_ - m2, zt_), (x0, m2 + x0)]
        for s in (1, -1):
            cut = C.prism_xz(poly, min(s * 56.0, s * 130.0), max(s * 56.0, s * 130.0), "arch", RC.COL); C.recalc_normals(cut)
            C.safe_bool(body, cut, "DIFFERENCE", label="arch")
            lip = G_.arch_lip(poly, 6.0, s * (W0 - 1.0), s * 87.0, RC.COL)
            C.safe_bool(lip, C.box(-400, 400, -400, 400, -400, zb, "clip", RC.COL), "DIFFERENCE", label="lipclip")
            ya, yb = sorted((s * (W0 + 0.2), s * (87.0 - 1.6)))
            hol = C.prism_xz(C.offset_convex(poly, -(6.0 - 1.6)), ya, yb, "liphol", RC.COL); C.recalc_normals(hol)
            C.safe_bool(lip, hol, "DIFFERENCE", label="liphollow")
            lips.append(lip)
    N["arch_note"] = "trapezoid arches: the 6-sided polygon contains the convex hull of the strict tyre envelope offset by 5 mm"

    bf = RC.bumper(Wf, XN, +1, zb - 2.0, zb + 14.0, "D_bumper_f", wrap=6.0, t=3.5, proud=3.0)
    br = RC.bumper(Wf, XT, -1, zb - 2.0, zb + 14.0, "D_bumper_r", wrap=6.0, t=3.5, proud=5.0)
    keep = {s: C.box(-36.0, 50.0, s * 46.0, s * 62.0, -7.4, -4.3, "keeper", RC.COL) for s in (1, -1)}
    # camera bracket (concept): arm on the plate's front, upright plate behind the camera board
    cb = D["camera_bb"]
    arm = C.box(50.0, cb[0][0] - 0.3, -14.0, 14.0, 3.2, 7.2, "cam_arm", RC.COL)       # drawn 3 mm above the plate: its real interface (the old bracket's holes) is not designed
    up = C.box(cb[0][0] - 3.3, cb[0][0] - 0.3, -14.0, 14.0, min(3.2, cb[0][2] - 1.0), cb[1][2] - 2.0, "cam_up", RC.COL)
    C.safe_bool(arm, up, "UNION", label="cam_up"); arm.name = "D_cam_bracket"

    printed = C.copy_obj(body, "D_body_print")
    for o in lips:
        C.safe_bool(printed, C.copy_obj(o), "UNION", label="flare")
        RC.PAINT.append((o, "black"))
    XS = XA - 0.45 * (XA - XT)
    parts = {"REAR": RC.split_x(printed, None, XS, "D_REAR"), "MID": RC.split_x(printed, XS, XA, "D_MID"), "FRONT": RC.split_x(printed, XA, None, "D_FRONT"),
             "BUMPER_F": bf, "BUMPER_R": br, "KEEPER_L": keep[1], "KEEPER_R": keep[-1], "CAM_BRACKET": arm}
    bpy.data.objects.remove(printed, do_unlink=True)
    N["clean_nonmanifold_edges"] = {nm: clean(o) for nm, o in parts.items()}
    N["split_x"] = [XS, XA]
    render = [(body, "steel"), (bf, "black"), (br, "black"), (keep[1], "grey"), (keep[-1], "grey"), (arm, "black")]
    orient = {"REAR": "rear_down", "MID": "rear_down", "FRONT": "front_down", "BUMPER_F": "rear_down", "BUMPER_R": "front_down",
              "KEEPER_L": "flat", "KEEPER_R": "flat", "CAM_BRACKET": "flat"}
    info = dict(id="D", name="Faceted wedge inspired by a Cybertruck, camera in the front light bar", family="C", notes=N, explode={})
    return parts, render, orient, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="astra", choices=list(BB.VARIANT_BLEND))
    ap.add_argument("--checks", default="smoke", choices=("none", "smoke"))
    ap.add_argument("--renders", default="all")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--bare", action="store_true", help="also render front34, side, rear34 as a bare one-colour grey print")
    ap.add_argument("--thin", action="store_true", help="1.6 mm everywhere (roof too): the wall rule's minimum; mass study")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = ap.parse_args(argv)
    t0 = time.time()
    bpy.ops.wm.open_mainfile(filepath=os.path.join(RC.ROOT, BB.VARIANT_BLEND[a.variant]))
    base = os.path.join(HERE, "D")
    OUT = base if a.variant == "astra" else os.path.join(base, "variant_" + a.variant)
    if a.thin:
        RC.T_ROOF = 1.6; OUT = os.path.join(base, "all_1p6_study")
    os.makedirs(OUT, exist_ok=True); RC.OUT = OUT
    m = BB.Model(P.SURFACE_SAMPLE_MM); BB._MODEL = m
    D = BB.derive_keepouts(m)
    D["strict_motion"] = BC.strict_motion(m, D)
    RC.COL = bpy.data.collections.new("CYBER_B_mm"); bpy.context.scene.collection.children.link(RC.COL)
    RC.MATS["steel"] = ((0.30, 0.31, 0.33), 0.42); RC.MATS["glassd"] = ((0.012, 0.013, 0.016), 0.75)
    parts, render, orient, info = build_D(m, D)
    log("notes:", json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in info["notes"].items()}))
    result = dict(concept="D", name=info["name"], family=info["family"], variant=a.variant, derived=D, notes=info["notes"], csg_failures=C.FAILED)
    def dump():
        with open(os.path.join(OUT, "checks.json"), "w") as f:
            json.dump(result, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    if a.checks != "none":
        result["checks"] = RC.run_checks(m, D, parts, info, orient)
        # the camera is low at the nose now: also test the car's own parts (chassis, bumper, tyres at rest) against the view
        carS = np.vstack([d["S"] for n, d in m.objs.items() if d["cls"] in ("hard", "tyre", "tub") ])
        cm = RC.cam_metrics(D["lens_apex_B"], D["camera_axis_B"], carS, 120.0, 80.0)
        result["checks"]["camera"]["car_own_parts_120x80"] = cm
        log("camera vs the car's own parts:", json.dumps(cm))
    dump()
    colcar = bpy.data.collections.new("CYBER_on_car"); bpy.context.scene.collection.children.link(colcar)
    placed = {}
    for o, mt in render:
        c = RC.place(o, m, colcar, o.name + "_on_car")
        c.data.materials.clear(); c.data.materials.append(RC.mat(mt)); placed[o.name] = c
    st = bpy.data.materials["RC_steel"].node_tree.nodes.get("Principled BSDF")
    if st:
        st.inputs["Metallic"].default_value = 0.65
    paint = []
    for i, (o, mt) in enumerate(RC.PAINT):
        c = RC.place(o, m, colcar, f"paint_{i:03d}_{o.name}")
        c.data.materials.clear(); c.data.materials.append(RC.mat(mt)); paint.append(c)
    for o in list(RC.COL.objects) + list(parts.values()) + [o for o, _ in render] + [o for o, _ in RC.PAINT]:
        o.hide_render = True; o.hide_viewport = True
    allp = dict(placed); allp.update({c.name: c for c in paint})
    BB.export_assembly(allp, OUT)
    if a.renders != "none":
        result["renders"] = RC.do_renders(m, D, info, placed, a.renders, a.quick)
        if a.bare:
            RC.BC.studio = lambda: None
            bare = K._mat("RC_bare", (0.36, 0.37, 0.39), 0.5)
            for c in list(placed.values()) + paint:
                if any(k in c.name for k in ("glass", "bar_", "lower_grille")) and c in paint:
                    c.hide_render = True
                else:
                    c.data.materials.clear(); c.data.materials.append(bare)
            result["renders_bare"] = RC.do_renders(m, D, info, placed, "front34,side,rear34", a.quick, tag="fable_bare")
    result["csg_failures"] = C.FAILED; result["elapsed_s"] = round(time.time() - t0, 1)
    dump()
    if a.variant == "astra" and not a.quick and not a.thin:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "cyber.blend"), copy=True)
    log(f"done in {time.time()-t0:.0f} s -> {OUT}")


if __name__ == "__main__":
    main()
