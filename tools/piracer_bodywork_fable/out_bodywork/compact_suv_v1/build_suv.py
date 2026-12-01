"""PiRacer bodywork round 6: a compact SUV / crossover body (Fable 5.2, 2026-11-10). Headless Blender, CPU only.
Usage (from the workspace root piracer_bodywork_fable/):
  ./run_blender.sh out_bodywork/compact_suv_v1/build_suv.py -- --concept E|F|chassis [--variant astra|fable|roll4] [--checks none|smoke]
        [--renders none|all|a,b] [--quick] [--bare] [--thin]
Concepts (one parametric builder, two camera layouts):
  E  rounded-square crossover, short falling hood, tapered side glass, full-width tail light bar, roof rails and a low roof box.
     HARDWARE CHANGE: the camera moves straight back (no height change) to just ahead of the Pi stack, behind the windscreen header,
     like a dash camera; the roof box houses the top of the camera board; the hood shows as a band at the bottom of a 120 x 80 view.
  F  upright boxy small SUV, tall flat hood, near-vertical windscreen and tailgate, round lamps, trapezoid arches, roof rails.
     HARDWARE CHANGE: the camera moves down into the upper grille (lens 83 mm above the ground, as round 5's D); the view is clear.
  chassis  no body: renders of the bare car model (reference view).
Cues and proportions only: no logos, badges, lettering, no brand grille. realcar_lib.py is an unchanged copy of
../real_car_v2/build_realcar.py (checks, render rig, helpers). Tags: RULE = styling/packaging choice, DERIVED = from the car model.
Nothing here is verified on the real car."""
import sys, os, json, math, argparse, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import realcar_lib as RC
import bpy, bmesh
import numpy as np
from mathutils import Vector, Matrix
P, C, G_, K, BB, BC = RC.P, RC.C, RC.G_, RC.K, RC.BB, RC.BC
log = BB.log
LENS_GROUND_F = 83.0      # RULE (F): lens height above the ground in the upper grille (same as round 5's D; 135.5 in the model)

STYLE = {
    "E": dict(colour=(0.0, 0.10, 0.13), tum=0.20, rry=9.0, rrz=8.0, rake_w=3.0, rake_r=2.2, tail=(12.0, 0.92), nose=(20.0, 0.84), nose_drop=4.0, tail_over=16.0, nose_over=20.0),
    "F": dict(colour=(0.50, 0.17, 0.0), tum=0.12, rry=6.0, rrz=5.0, rake_w=2.4, rake_r=4.0, tail=(8.0, 0.95), nose=(10.0, 0.93), nose_drop=2.0, tail_over=16.0, nose_over=8.0),
}


def clean(o):
    """Weld, drop degenerate faces, triangulate: STL-ready mesh. Returns the number of non-manifold edges left."""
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
    """Move the camera objects so that the lens apex sits at target_apex_B; drop the old front bracket and the CSI ribbon."""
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


def trapezoid_arches(body, m, W0, zb, lip_w, lip_out):
    """6-sided arches that contain the strict tyre envelope + margin (as round 5), hollow flares."""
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
            lip = G_.arch_lip(poly, lip_w, s * (W0 - 1.0), s * lip_out, RC.COL)
            C.safe_bool(lip, C.box(-400, 400, -400, 400, -400, zb, "clip", RC.COL), "DIFFERENCE", label="lipclip")
            ya, yb = sorted((s * (W0 + 0.2), s * (lip_out - 1.6)))
            hol = C.prism_xz(C.offset_convex(poly, -(lip_w - 1.6)), ya, yb, "liphol", RC.COL); C.recalc_normals(hol)
            C.safe_bool(lip, hol, "DIFFERENCE", label="liphollow")
            lips.append(lip)
    return lips


def build_suv(m, D, mode):
    st = STYLE[mode]; N = {}
    gz = D["ground_z_B_at_origin"]
    env0, env1 = D["strict_motion"]["env_bb"]
    sx1 = D["stack_x"][1]; stop = D["stack_rigid_top"]
    W0 = 80.0                                                         # RULE: body half width (tyres reach 85.5; the arch trims cover them)
    zb = gz + 34.0                                                    # RULE: sill 34 mm above the ground
    TUM = st["tum"]
    ZR = max(74.0, D["cable_top_in_cage"] + 3.0 + RC.T_ROOF)          # DERIVED: roof outer over the Pi (cable loops as modelled + 3)
    XT = env0[0] - st["tail_over"]                                    # RULE: tail 16 mm behind the rear tyre envelope (short overhang)
    XN = env1[0] + st["nose_over"]; XE = XN + 3.0                     # RULE: nose edge ahead of the front tyre envelope (E 20 mm: buys hood length; F 8 mm)
    RAKE = st["rake_w"]; RR = st["rake_r"]
    lens0 = np.array(D["lens_apex_B"]); cb0 = np.array(D["camera_bb"])
    if mode == "E":
        # camera straight back, same height: the board's back face 6.6 mm ahead of the Pi stack's front (3 mm gap + 3.3 mm bracket + 0.3)
        xl = sx1 + 6.6 + (lens0[0] - cb0[0][0])
        relocate_camera(m, D, [xl, 0.0, lens0[2]])
        lens = np.array(D["lens_apex_B"])
        ZN = max(4.0, env1[2] + 7.2)                                  # DERIVED: hood nose edge above the strict tyre envelope
        ZBELT = max(ZN + 18.0, min(ZN + 30.0, ZR - 40.0))             # RULE: high belt line
        ZC = min(ZN + 20.0, ZBELT - 4.0)                              # RULE: cowl
        xg = D["lens_front_x"] + 9.0                                  # RULE: outer glass 9 mm ahead of the lens front (5 mm impact keep-out behind a pressed-in sphere)
        XH = xg - (ZR - lens[2]) / RAKE; XC = xg + (lens[2] - ZC) / RAKE
        HOODP = 2.2                                                   # RULE: hood stays high, then rolls down to the nose edge
    else:
        zl = gz + LENS_GROUND_F
        relocate_camera(m, D, [XE - P.FRONT_WALL_AHEAD_OF_LENS - (D["lens_front_x"] - lens0[0]), 0.0, zl])
        lens = np.array(D["lens_apex_B"])
        ZH = D["camera_bb"][1][2] + 12.0                              # DERIVED: hood outer 12 mm above the camera board (10 mm keep-out + 1 mm deflection + 1)
        ZN = ZH; ZC = ZH + 1.5                                        # RULE: flat hood, 1.5 mm fall to the nose
        ZBELT = min(ZC + 3.0, ZR - 12.0)
        px, pz = sx1 + 7.0, stop + 3.4                                # DERIVED: glass line 4 mm (inner) clear of the stack's front top corner
        XC = px + max(0.0, pz - ZC) / RAKE; XH = XC - (ZR - ZC) / RAKE
        HOODP = 1.0
    ZD = ZBELT + 2.0; XD = XT + 1.5; XRR = XD + (ZR - ZD) / RR        # tailgate: lower panel to ZD, rear screen up to the roof edge at XRR
    cam_bb = D["camera_bb"]
    N.update(mode=mode, ZR=ZR, ZN=ZN, ZC=ZC, ZBELT=ZBELT, XH=XH, XC=XC, XT=XT, XN=XN, XE=XE, XRR=XRR, W0=W0, zb=zb, roof_ground_mm=ZR - gz,
             hood_nose_ground_mm=ZN - gz, cowl_ground_mm=ZC - gz, belt_ground_mm=ZBELT - gz, hood_length_mm=XN - XC, length_mm=XE - XT,
             windshield_deg=math.degrees(math.atan(RAKE)), tailgate_glass_deg=math.degrees(math.atan(RR)), lens_ground_mm=lens[2] - gz,
             front_overhang_from_env_mm=XE - env1[0], rear_overhang_from_env_mm=env0[0] - XT)

    def zroof_f(x):
        if x <= XD:
            return ZD
        if x <= XRR:
            return ZD + (x - XD) * RR
        if x <= XH:
            return ZR
        if x <= XC:
            return ZR + (ZC - ZR) * (x - XH) / (XC - XH)
        if x <= XN:
            return ZC + (ZN - ZC) * ((x - XC) / (XN - XC)) ** HOODP
        return ZN - st["nose_drop"] * (1 - math.sqrt(max(0.0, 1 - ((x - XN) / (XE - XN)) ** 2)))

    def Wf(x):
        return W0 * G_.end_round(x, XT, st["tail"][0], st["tail"][1], -1) * G_.end_round(x, XE, st["nose"][0], st["nose"][1], +1)

    def pf(x):
        x = min(XE, max(XT, x))
        W = Wf(x); zr = zroof_f(x)
        zbelt = min(ZBELT, zr - 4.0); rrz = min(st["rrz"], 0.45 * (zr - zbelt)); zt = zr - rrz
        Wg = W - 4.0; Wgt = Wg - max(0.0, zt - zbelt) * TUM
        rry = 4.0 + (st["rry"] - 4.0) * max(0.0, min(1.0, (zr - zbelt - 6.0) / 20.0))
        return dict(W=W, zb=zb, rb=4.0, zsh=zbelt - 5.0, Wg=Wg, zbelt=zbelt, Wgt=Wgt, zroof=zr, rry=rry, rrz=rrz)

    body = RC.shell(mode + "_body", pf, XT, XE, 2.4, 2.0)
    pm = pf(0.5 * (XRR + XH)); YFLAT = pm["Wgt"] - pm["rry"]           # half width of the flat part of the roof
    xws = lambda z: XC - (z - ZC) / RAKE                               # windscreen outer line
    xrs = lambda z: XD + (z - ZD) / RR                                 # rear screen outer line
    ax = np.array(D["camera_axis_B"])
    extra = {}                                                        # separate printed parts (rails, roof box)

    # ---------------------------------------------------------------------------------------------- windscreen and the camera
    wz0, wz1 = ZC + 4.0, ZR - 5.0
    wyb, wyt = W0 - 4.0 - 14.0, YFLAT - 6.0
    wpts = [(xws(z), y, z) for y, z in RC.round_poly([(-wyb, wz0), (wyb, wz0), (wyt, wz1), (-wyt, wz1)], 5.0)]
    dark = None
    if mode == "E":
        sight = math.degrees(math.atan2(lens[2] - ZN, XN - lens[0])); N["hood_sight_deg_below_horizontal"] = sight
        lo, hi = ZC + 4.0, lens[2]
        for _ in range(40):                                           # aperture bottom: the cut's outer edge 2 deg below the hood sight line
            zc_ = 0.5 * (lo + hi)
            ang = math.degrees(math.atan2(lens[2] - zc_, xws(zc_) - lens[0]))
            lo, hi = (zc_, hi) if ang > sight + 2.0 else (lo, zc_)
        z_ap = 0.5 * (lo + hi); N["aperture_bottom_z_B"] = z_ap
        pyr = G_.fov_pyramid_custom(lens, ax, P.FOV_V_DEG / 2 + P.FOV_MARGIN_DEG, P.FOV_V_DEG / 2 + P.FOV_MARGIN_DEG, P.FOV_H_DEG / 2 + P.FOV_MARGIN_DEG)
        C.safe_bool(pyr, C.box(XH - 10.0, XC + 3.0, -200, 200, max(ZC + 4.0, z_ap), 300, "slab", RC.COL), "INTERSECT", label="pyr_slab")
        RC.glass_panel(body, wpts, (RAKE, 0.0, 1.0), "E_windshield", matname="glass", cut=pyr)
        C.safe_bool(body, pyr, "DIFFERENCE", label="aperture")
        # low roof box (a crossover's cargo box): hollow over the camera board's top, overhangs the header as a visor
        ZS = cam_bb[1][2] + 11.2                                      # DERIVED: box top = camera board top + 10 mm roof keep-out + 1 mm + 0.2
        BX0, BX1 = XH - 58.0, XH + 9.0                                # RULE: 67 mm long, 9 mm visor
        box = C.prism_xz([(BX0, ZR - 0.6), (BX1, ZR - 0.6), (BX1, ZS - 3.0), (BX1 - 5.0, ZS), (BX0 + 12.0, ZS), (BX0, ZS - 5.0)], -31.0, 31.0, "E_roofbox", RC.COL)
        C.recalc_normals(box)
        vx0, vx1 = cam_bb[0][0] - 3.0, XH + 1.0
        C.safe_bool(box, C.box(BX0 + 12.0, BX1 - 4.0, -29.4, 29.4, ZR - 4.0, ZS - RC.T_ROOF, "boxvoid", RC.COL), "DIFFERENCE", label="boxvoid")   # hollow, open underneath
        C.safe_bool(body, C.box(vx0, vx1, -15.6, 15.6, ZR - 4.0, ZR + 4.0, "roofhole", RC.COL), "DIFFERENCE", label="roofhole")
        extra["ROOF_BOX"] = box
        N.update(roofbox_top_ground_mm=ZS - gz, roofbox_x=[BX0, BX1])
        cbx = cam_bb[0][0]
        RC.paint_box(cbx - 3.9, cbx - 3.6, -(W0 - 26.0), W0 - 26.0, ZBELT + 6.0, ZR - RC.T_ROOF - 0.1, "black", "shroud_back")
        dark = lambda c: abs(c.y) < wyb - 1.0 and wz0 + 1.0 < c.z < wz1 - 1.0 and -3.6 < c.x - xws(c.z) < 0.4
    else:
        RC.glass_panel(body, wpts, (RAKE, 0.0, 1.0), "F_windshield", matname="glass")
        # camera in the upper grille: brow (the hood's leading lip) + opening = view pyramid + 5 deg
        ttop = math.tan(math.radians(P.FOV_V_DEG / 2 + P.FOV_MARGIN_DEG - D["camera_pitch_deg"]))
        xbf = lens[0] + 18.0                                          # RULE: brow front edge 18 mm ahead of the lens apex (as B's visor and D's brow)
        zbrow = lens[2] + ttop * (xbf - lens[0]) + 0.3
        wn = Wf(XE)
        brow = C.prism_xz([(XE - 4.0, zbrow), (xbf, zbrow), (xbf, zbrow + 3.0), (XE - 4.0, zbrow + 8.0)], -(wn - 10.0), wn - 10.0, "brow", RC.COL); C.recalc_normals(brow)
        C.safe_bool(body, brow, "UNION", label="brow")
        pyr = G_.fov_pyramid_custom(lens, ax, P.FOV_V_DEG / 2 + P.FOV_MARGIN_DEG, P.FOV_V_DEG / 2 + P.FOV_MARGIN_DEG, P.FOV_H_DEG / 2 + P.FOV_MARGIN_DEG)
        C.safe_bool(pyr, C.box(lens[0] - 4.0, XE + 30.0, -300, 300, -300, 300, "slab", RC.COL), "INTERSECT", label="pyr_slab")
        C.safe_bool(body, pyr, "DIFFERENCE", keep_tool=True, label="camera_opening")
        pyr_keep = pyr
        N.update(brow_z_B=zbrow, brow_overhang_mm=xbf - XE)

    # ---------------------------------------------------------------------------------------------- side glass: three windows a side
    def side_pt(s):
        return lambda x, z: (x, s * (W0 - 4.0 - (z - ZBELT) * TUM), z)
    z0, z1 = ZBELT + 3.0, ZR - st["rrz"] - 3.0
    xB = 0.5 * (XH + XRR) + 8.0; xCp = XRR + 0.36 * (XH - XRR)        # RULE: B and C pillars
    r1, r2 = (2.5, 8.0) if mode == "E" else (0.0, 0.0)                # RULE (E): the glass line rises to the rear (tapered side glass)
    r1 = min(r1, 0.2 * (z1 - z0)); r2 = min(r2, 0.45 * (z1 - z0))
    wins = [("front", [(xB + 3.0, z0), (xws(z0) - 10.0, z0), (xws(z1) - 10.0, z1), (xB + 3.0, z1)]),
            ("rear", [(xCp + 3.0, z0 + r1), (xB - 3.0, z0), (xB - 3.0, z1), (xCp + 3.0, z1)]),
            ("quarter", [(xrs(z0 + r2) + 9.0, z0 + r2), (xCp - 3.0, z0 + r1), (xCp - 3.0, z1), (xrs(z1) + 9.0, z1)])]
    for s in (1, -1):
        f = side_pt(s); nrm = (0.0, s * 1.0, TUM)
        for nm, poly in wins:
            pts = [f(x, z) for x, z in RC.round_poly(poly, 3.0)]
            if s < 0:
                pts = pts[::-1]
            RC.glass_panel(body, pts, nrm, f"{mode}_glass_{nm}_{'L' if s > 0 else 'R'}")

    # ---------------------------------------------------------------------------------------------- tailgate
    rz0, rz1 = ZD + 4.0, ZR - 7.0
    ryb, ryt = W0 - 4.0 - 16.0, YFLAT - 7.0
    rpts = [(xrs(z), y, z) for y, z in RC.round_poly([(ryb, rz0), (-ryb, rz0), (-ryt, rz1), (ryt, rz1)], 4.0)]
    RC.glass_panel(body, rpts, (-RR, 0.0, 1.0), f"{mode}_rear_window")
    nsl = max(2, int((rz1 - rz0 - 5.0) // 7.0))
    for i in range(nsl):                                              # louvre slots through the rear screen (exhaust)
        z = rz0 + 5.5 + 7.0 * i
        C.safe_bool(body, C.box(xrs(z) - 8.0, xrs(z) + 8.0, -(ryt - 6.0), ryt - 6.0, z - 2.0, z + 2.0, "rearslot", RC.COL), "DIFFERENCE", label="rearslot")
    RC.VENTS.append(dict(name="rear screen slots", role="exhaust", area_cm2=round(nsl * 2 * (ryt - 6.0) * 4.0 / 100.0, 2)))
    sp = C.prism_xz([(XRR - 9.0, ZR - 3.0), (XRR + 2.0, ZR - 0.8), (XRR + 2.0, ZR)], -(YFLAT - 2.0), YFLAT - 2.0, "spoiler", RC.COL); C.recalc_normals(sp)
    C.safe_bool(body, sp, "UNION", label="spoiler")
    wt = Wf(XT)
    C.safe_bool(body, C.box(XT - 6, XT + 6, -18.0, 18.0, 22.5, 27.5, "led", RC.COL), "DIFFERENCE", label="led")
    RC.VENTS.append(dict(name="tail LED slot", role="exhaust", area_cm2=round(36 * 5 / 100.0, 2)))
    if mode == "E":                                                   # full-width light bar (the tail LED shines through its centre)
        C.safe_bool(body, C.box(XT - 1.0, XT + 1.0, -(wt - 6.0), wt - 6.0, 21.0, 31.5, "lightbar", RC.COL), "UNION", label="lightbar")
        C.safe_bool(body, C.box(XT - 6, XT + 6, -18.0, 18.0, 22.5, 27.5, "led2", RC.COL), "DIFFERENCE", label="led2")
        for s in (1, -1):
            RC.paint_box(XT - 1.3, XT - 1.0, s * 19.0, s * (wt - 6.6), 21.6, 28.4, "red", "tail_bar")
            RC.paint_box(XT - 1.3, XT - 1.0, s * 0.0, s * (wt - 6.6), 28.3, 30.9, "red", "tail_bar_top")
            RC.paint_box(XT - 1.35, XT - 1.3, s * (wt - 22.0), s * (wt - 8.0), 23.0, 27.0, "lamp", "tail_bar_inner")
    else:                                                             # two square lamps
        for s in (1, -1):
            C.safe_bool(body, C.box(XT - 1.2, XT + 1.0, s * (wt - 20.0), s * (wt - 5.0), ZBELT - 19.0, ZBELT - 3.0, "taillamp", RC.COL), "UNION", label="taillamp")
            RC.paint_box(XT - 1.5, XT - 1.2, s * (wt - 19.4), s * (wt - 5.6), ZBELT - 18.4, ZBELT - 3.6, "red", "tail_red")
            RC.paint_box(XT - 1.6, XT - 1.5, s * (wt - 15.5), s * (wt - 9.5), ZBELT - 14.0, ZBELT - 8.0, "lamp", "tail_inner")
    RC.paint_box(XT - 0.3, XT, -14.0, 14.0, ZBELT - 24.0, ZBELT - 15.0, "plate", "plate_r")
    zs_r = [zb + 22.0 + 6.0 * i for i in range(3)]
    RC.slots_h(body, XT, 34.0, zs_r, 3.5, "rear apron slots", "exhaust")

    # ---------------------------------------------------------------------------------------------- roof: sunroof panel with slots, rails
    sx0 = XRR + 12.0
    sx1_ = (XH - 58.0 - 6.0) if mode == "E" else (XH - 10.0)
    nrs = max(2, int((sx1_ - sx0 - 4.0) // 7.0) + 1)
    xs_r = [sx0 + 4.0 + 7.0 * i for i in range(nrs)]
    sy = min(32.0, YFLAT - 12.0)
    RC.glass_panel(body, [(sx0, sy + 3.0, ZR), (sx0, -sy - 3.0, ZR), (xs_r[-1] + 4.0, -sy - 3.0, ZR), (xs_r[-1] + 4.0, sy + 3.0, ZR)], (0.0, 0.0, 1.0), f"{mode}_sunroof", matname="glassd")
    RC.roof_slots(body, xs_r, sy, 4.0, ZR, "sunroof slots", "exhaust")
    yr = YFLAT - 4.0
    rx0, rx1 = XRR + 6.0, XH - 6.0
    for s in (1, -1):
        y0_, y1_ = sorted((s * (yr - 2.0), s * (yr + 2.0)))
        bar = C.prism_xz([(rx0, ZR + 3.0), (rx1, ZR + 3.0), (rx1 - 5.0, ZR + 6.5), (rx0 + 5.0, ZR + 6.5)], y0_, y1_, "rail_bar", RC.COL); C.recalc_normals(bar)
        for xf in (rx0 + 3.0, 0.5 * (rx0 + rx1) - 4.0, rx1 - 11.0):
            C.safe_bool(bar, C.box(xf, xf + 8.0, y0_, y1_, ZR - 0.4, ZR + 3.4, "rail_foot", RC.COL), "UNION", label="rail_foot")
        extra["RAIL_L" if s > 0 else "RAIL_R"] = bar

    # ---------------------------------------------------------------------------------------------- front face
    we = Wf(XE)
    if mode == "E":
        # slim lamp + grille band under the hood edge, lower intake above the bumper
        zl0, zl1 = ZN - 18.0, ZN - 7.0
        for s in (1, -1):
            C.safe_bool(body, C.box(XE - 1.0, XE + 1.0, s * 30.0, s * (we - 5.0), zl0, zl1, "lampboss", RC.COL), "UNION", label="lampboss")
            RC.paint_box(XE + 1.0, XE + 1.3, s * 30.6, s * (we - 5.6), zl0 + 0.6, zl1 - 0.6, "lamp", "head_lamp")
            RC.paint_box(XE + 1.3, XE + 1.4, s * (we - 19.0), s * (we - 7.0), zl0 + 1.8, zl1 - 1.8, "chrome", "head_lamp_inner")
        RC.paint_box(XE, XE + 0.3, -29.0, 29.0, zl0 + 0.6, zl1 - 0.6, "black", "grille_band")
        RC.slots_h(body, XE, 26.0, [zl0 + 2.6, zl1 - 2.6], 2.2, "upper grille slots", "intake")
        zi = [zb + 23.0 + 5.5 * i for i in range(max(1, int((zl0 - 3.0 - (zb + 21.0)) // 5.5)))]
        RC.slots_h(body, XE, 38.0, zi, 3.2, "lower intake slots", "intake")
        RC.paint_box(XE, XE + 0.25, -41.0, 41.0, zb + 19.5, zi[-1] + 3.0, "black", "lower_grille")
        C.safe_bool(body, C.box(XC + 1.5, XC + 5.5, -(wyb - 4.0), wyb - 4.0, ZC - 8.0, ZC + 4.0, "cowlvent", RC.COL), "DIFFERENCE", label="cowlvent")
        RC.VENTS.append(dict(name="cowl vent", role="intake", area_cm2=round(4.0 * 2 * (wyb - 4.0) / 100.0, 2)))
    else:
        zc_l = lens[2] - 3.0; dl = 19.0
        for s in (1, -1):
            yl = we - 18.0
            C.safe_bool(body, C.cylinder(s * yl, zc_l, XE - 1.0, XE + 1.2, dl + 3.0, "lampboss", 40, RC.COL, axis="x"), "UNION", label="lampboss")
            RC.paint_disc_x(XE + 1.2, XE + 1.45, s * yl, zc_l, dl + 3.0, "black", "lamp_ring")
            RC.paint_disc_x(XE + 1.45, XE + 1.7, s * yl, zc_l, dl, "lamp", "lamp_lens")
            RC.paint_disc_x(XE + 1.7, XE + 1.8, s * yl, zc_l, 8.0, "chrome", "lamp_core")
            RC.paint_box(XE, XE + 0.3, s * (yl - 14.0), s * (yl - 20.0), zc_l - 8.0, zc_l + 6.0, "black", "grille_side")   # dark panel beside the camera opening
            RC.paint_box(XE, XE + 0.3, s * (yl - 5.0), s * (yl + 5.0), zc_l - 19.0, zc_l - 15.5, "amber", "indicator")
        zi = [zb + 20.0 + 5.5 * i for i in range(2)]
        RC.slots_h(body, XE, 36.0, zi, 3.2, "lower intake slots", "intake")
        RC.paint_box(XE, XE + 0.25, -39.0, 39.0, zb + 17.0, zi[-1] + 3.0, "black", "lower_grille")
        for o_, _m in RC.PAINT:                                       # paint never enters the view pyramid
            if o_.name.startswith("lower_grille"):
                C.safe_bool(o_, pyr_keep, "DIFFERENCE", keep_tool=True, label="paint_clip")
        bpy.data.objects.remove(pyr_keep, do_unlink=True)
        for s in (1, -1):                                             # hood vents over the front shock towers (intake)
            hx = XC + 0.40 * (XN - XC)
            C.safe_bool(body, C.box(hx, hx + 4.0, s * 22.0, s * 54.0, zroof_f(hx) - 6.0, zroof_f(hx) + 4.0, "hoodvent", RC.COL), "DIFFERENCE", label="hoodvent")
        RC.VENTS.append(dict(name="hood vents", role="intake", area_cm2=round(2 * 4.0 * 32.0 / 100.0, 2)))
        C.safe_bool(body, C.box(XC + 1.5, XC + 5.5, -(wyb - 4.0), wyb - 4.0, ZC - 8.0, ZC + 4.0, "cowlvent", RC.COL), "DIFFERENCE", label="cowlvent")
        RC.VENTS.append(dict(name="cowl vent", role="intake", area_cm2=round(4.0 * 2 * (wyb - 4.0) / 100.0, 2)))

    # ---------------------------------------------------------------------------------------------- details: doors, handles, mirrors, mount rails
    xdf = xws(ZBELT) - 4.0
    for s in (1, -1):
        for xd in (xB, xdf):
            C.safe_bool(body, C.box(xd - 0.4, xd + 0.4, s * (W0 - 0.6), s * (W0 + 3), zb + 14.0, ZBELT - 5.0, "doorline", RC.COL), "DIFFERENCE", label="doorline")
        for xh_ in (xB + 5.0, xCp + 6.0):
            C.safe_bool(body, C.box(xh_, xh_ + 9.0, s * (W0 - 0.5), s * (W0 + 1.3), ZBELT - 10.5, ZBELT - 8.0, "handle", RC.COL), "UNION", label="handle")
        ymr = W0 - 4.0 - 5.0 * TUM
        xm = xws(z0 + 4.0) - 9.0
        mir = C.box(xm - 8.0, xm, s * (ymr - 1.0), s * (ymr + 10.0), z0 + 0.5, z0 + 8.5, "mirror", RC.COL)
        RC.PAINT.append((C.box(xm - 8.2, xm + 0.2, s * (ymr + 3.0), s * (ymr + 10.2), z0 + 0.3, z0 + 8.7, "mirror_cap", RC.COL), "black"))
        C.safe_bool(body, mir, "UNION", label="mirror")
        C.safe_bool(body, C.box(-36.0, 50.0, s * 50.0, s * (W0 - 0.8), 0.2, 1.8, "rail", RC.COL), "UNION", label="rail")

    # ---------------------------------------------------------------------------------------------- arches, cladding, bumpers
    if mode == "E":
        lips = RC.arches(body, m, Wf, zb, 5.0, 87.5)
    else:
        lips = trapezoid_arches(body, m, W0, zb, 6.0, 87.5)
    cl = []
    fr0 = float(m.tyre_env[m.tyre_env[:, 0] > 0][:, 0].min()) - P.WHEEL_ARCH_MARGIN
    rr1 = float(m.tyre_env[m.tyre_env[:, 0] < 0][:, 0].max()) + P.WHEEL_ARCH_MARGIN
    for s in (1, -1):
        y0_, y1_ = sorted((s * (W0 - 0.5), s * (W0 + 1.8)))
        cl.append(C.box(rr1 + 1.0, fr0 - 1.0, y0_, y1_, zb, zb + 12.0, "sill", RC.COL))
    if mode == "E":
        bf = RC.bumper(Wf, XE, +1, zb - 2.0, zb + 17.0, "E_bumper_f", proud=6.0)
        br = RC.bumper(Wf, XT, -1, zb - 2.0, zb + 16.0, "E_bumper_r", proud=5.0)
        pf_, pr_ = 6.0, 5.0
    else:
        bf = RC.bumper(Wf, XE, +1, zb - 2.0, zb + 14.0, "F_bumper_f", wrap=6.0, t=3.5, proud=3.0)   # low and flush: stays under the camera's lower view edge
        br = RC.bumper(Wf, XT, -1, zb - 2.0, zb + 16.0, "F_bumper_r", proud=5.0)
        pf_, pr_ = 3.0, 5.0
    RC.paint_box(XE + pf_, XE + pf_ + 0.3, -20.0, 20.0, zb - 1.0, zb + 6.0, "chrome", "skid_f")
    RC.paint_box(XT - pr_ - 0.3, XT - pr_, -20.0, 20.0, zb - 1.0, zb + 6.0, "chrome", "skid_r")
    keep = {s: C.box(-36.0, 50.0, s * 46.0, s * 62.0, -7.4, -4.3, "keeper", RC.COL) for s in (1, -1)}

    # ---------------------------------------------------------------------------------------------- camera bracket (concept only)
    cb = D["camera_bb"]
    if mode == "E":   # upright behind the board, standing on the plate's front edge, with a foot running forward (interface not designed)
        up = C.box(cb[0][0] - 3.3, cb[0][0] - 0.3, -14.0, 14.0, 0.2, cb[1][2] - 2.0, "cam_up", RC.COL)
        foot = C.box(cb[0][0] - 3.3, cb[0][0] + 20.0, -14.0, 14.0, 0.2, 3.2, "cam_foot", RC.COL)
        C.safe_bool(up, foot, "UNION", label="cam_foot"); brk = up
    else:             # arm from the plate's front to an upright behind the board (as round 5)
        brk = C.box(50.0, cb[0][0] - 0.3, -14.0, 14.0, 3.2, 7.2, "cam_arm", RC.COL)
        up = C.box(cb[0][0] - 3.3, cb[0][0] - 0.3, -14.0, 14.0, max(-3.5, min(3.2, cb[0][2] - 1.0)), cb[1][2] - 2.0, "cam_up", RC.COL)
        C.safe_bool(brk, up, "UNION", label="cam_up")
    brk.name = mode + "_cam_bracket"

    # ---------------------------------------------------------------------------------------------- colours and print parts
    bodyc = K._mat("RC_body" + mode, st["colour"], 0.30)
    roofk = K._mat("RC_roofk", (0.012, 0.012, 0.014), 0.62)
    printed = C.copy_obj(body, mode + "_body_print")
    for o in lips + cl:
        C.safe_bool(printed, C.copy_obj(o), "UNION", label="cladding")
        RC.PAINT.append((o, "black"))
    RC.two_tone(body, ZR - st["rrz"] - 0.05, bodyc, roofk, pred=lambda c: XRR - 10.0 < c.x < XH + 1.5, dark=dark)
    XS1 = -20.0
    parts = {"REAR": RC.split_x(printed, None, XS1, mode + "_REAR"), "CABIN": RC.split_x(printed, XS1, XC, mode + "_CABIN"), "NOSE": RC.split_x(printed, XC, None, mode + "_NOSE"),
             "BUMPER_F": bf, "BUMPER_R": br, "KEEPER_L": keep[1], "KEEPER_R": keep[-1]}
    parts.update(extra); parts["CAM_BRACKET"] = brk
    bpy.data.objects.remove(printed, do_unlink=True)
    N["clean_nonmanifold_edges"] = {nm: clean(o) for nm, o in parts.items()}
    N["split_x"] = [XS1, XC]
    render = [(body, None), (bf, "black"), (br, "black"), (keep[1], "grey"), (keep[-1], "grey"), (brk, "black")] + [(o, "black") for o in extra.values()]
    orient = {"REAR": "roof_down", "CABIN": "roof_down", "NOSE": "front_down", "BUMPER_F": "rear_down", "BUMPER_R": "front_down",
              "KEEPER_L": "flat", "KEEPER_R": "flat", "CAM_BRACKET": "flat", "ROOF_BOX": "roof_down", "RAIL_L": "roof_down", "RAIL_R": "roof_down"}
    name = {"E": "Compact crossover, camera behind the windscreen header (dash-camera position)", "F": "Upright small SUV, camera in the upper grille"}[mode]
    info = dict(id=mode, name=name, family="H" if mode == "E" else "C", notes=N, explode={})
    return parts, render, orient, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concept", default="E", choices=("E", "F", "chassis"))
    ap.add_argument("--variant", default="astra", choices=list(BB.VARIANT_BLEND))
    ap.add_argument("--checks", default="smoke", choices=("none", "smoke"))
    ap.add_argument("--renders", default="all")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--bare", action="store_true", help="also render front34, side, rear34 as a bare one-colour print")
    ap.add_argument("--thin", action="store_true", help="1.6 mm everywhere (roof too): the wall rule's minimum; mass study")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = ap.parse_args(argv)
    t0 = time.time()
    bpy.ops.wm.open_mainfile(filepath=os.path.join(RC.ROOT, BB.VARIANT_BLEND[a.variant]))
    base = os.path.join(HERE, a.concept)
    OUT = base if a.variant == "astra" else os.path.join(base, "variant_" + a.variant)
    if a.thin:
        RC.T_ROOF = 1.6; OUT = os.path.join(base, "all_1p6_study")
    os.makedirs(OUT, exist_ok=True); RC.OUT = OUT
    m = BB.Model(P.SURFACE_SAMPLE_MM); BB._MODEL = m
    D = BB.derive_keepouts(m)
    D["strict_motion"] = BC.strict_motion(m, D)
    if a.concept == "chassis":
        info = dict(id="chassis", explode={})
        r = RC.do_renders(m, D, info, {}, a.renders if a.renders != "all" else "front34,side,rear34", a.quick, tag="bare")
        log("chassis renders:", r); return
    RC.MATS["glassd"] = ((0.012, 0.013, 0.016), 0.6)
    RC.COL = bpy.data.collections.new("SUV_B_mm"); bpy.context.scene.collection.children.link(RC.COL)
    parts, render, orient, info = build_suv(m, D, a.concept)
    log("notes:", json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in info["notes"].items()}))
    result = dict(concept=a.concept, name=info["name"], family=info["family"], variant=a.variant, derived=D, notes=info["notes"], csg_failures=C.FAILED)
    def dump():
        with open(os.path.join(OUT, "checks.json"), "w") as f:
            json.dump(result, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    if a.checks != "none":
        result["checks"] = RC.run_checks(m, D, parts, info, orient)
        carS = np.vstack([d["S"] for n, d in m.objs.items() if d["cls"] in ("hard", "tyre", "tub")])
        cm = RC.cam_metrics(D["lens_apex_B"], D["camera_axis_B"], carS, 120.0, 80.0)
        result["checks"]["camera"]["car_own_parts_120x80"] = cm
        log("camera vs the car's own parts:", json.dumps(cm))
    dump()
    colcar = bpy.data.collections.new("SUV_on_car"); bpy.context.scene.collection.children.link(colcar)
    placed = {}
    for o, mt in render:
        c = RC.place(o, m, colcar, o.name + "_on_car")
        if mt is not None:
            c.data.materials.clear(); c.data.materials.append(RC.mat(mt))
        placed[o.name] = c
    paint = []
    for i, (o, mt) in enumerate(RC.PAINT):
        c = RC.place(o, m, colcar, f"paint_{i:03d}_{o.name}")
        c.data.materials.clear(); c.data.materials.append(RC.mat(mt)); paint.append(c)
    for o in list(RC.COL.objects) + list(parts.values()) + [o for o, _ in render] + [o for o, _ in RC.PAINT]:
        o.hide_render = True; o.hide_viewport = True
    allp = dict(placed); allp.update({c.name: c for c in paint})
    if a.checks != "none":
        BB.export_assembly(allp, OUT)
    if a.renders != "none":
        result["renders"] = RC.do_renders(m, D, info, placed, a.renders, a.quick)
        if a.bare:
            RC.BC.studio = lambda: None
            bare = K._mat("RC_bare", STYLE[a.concept]["colour"], 0.45)
            for c in list(placed.values()) + paint:
                if c in paint and not any(k in c.name for k in ("sill", "archlip", "mirror_cap")):
                    c.hide_render = True
                else:
                    c.data.materials.clear(); c.data.materials.append(bare)
            result["renders_bare"] = RC.do_renders(m, D, info, placed, "front34,side,rear34", a.quick, tag="fable_bare")
    result["csg_failures"] = C.FAILED; result["elapsed_s"] = round(time.time() - t0, 1)
    dump()
    if a.variant == "astra" and not a.quick and not a.thin:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "suv.blend"), copy=True)
    log(f"done in {time.time()-t0:.0f} s -> {OUT}")


if __name__ == "__main__":
    main()
