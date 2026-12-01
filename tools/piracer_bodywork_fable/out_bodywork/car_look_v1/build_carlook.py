"""PiRacer bodywork that looks like a car: concept builder (Fable, round 3, 2026-11-04). Headless Blender 5.2, CPU.
Usage (from the workspace root):
  ./run_blender.sh out_bodywork/car_look_v1/build_carlook.py -- --concept C1|C2|H1|H2 --variant astra|fable|roll4
        [--checks none|smoke|full] [--renders none|all|a,b,c] [--redressed]
Outputs: out_bodywork/car_look_v1/<concept>/ (astra) or <concept>/variant_<v>/: stl/ (print orientation), bodywork_on_car_mm.stl,
bodywork_only.glb, bodywork_assembly.glb, bodywork.blend, checks.json, renders/fable_<concept>_{front34,side,rear34,front,pov}.png.
Protection logic, keep-outs, harness and export helpers are the styled_v1 ones (copied into this folder); the body itself is
carlook_geom.py + carlook_concepts.py. Every constant is tagged in carlook_concepts.py / bodywork_params.py."""
import sys, os, json, math, argparse, time
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import bpy
import numpy as np
from mathutils import Vector, Matrix
import bodywork_params as P
import bodywork_csg as C
import styled_geom as S
import build_bodywork as BB
import carlook_geom as G_
import carlook_concepts as CC

ROOT = os.path.dirname(os.path.dirname(HERE))
log = BB.log


def union_each(target, tools, label=""):
    """Guarded union, one tool at a time: a union must not shrink the target (a self-intersecting or degenerate tool makes the EXACT
    solver drop most of the mesh); on a shrink the target is restored and the failure recorded in C.FAILED."""
    for t in tools:
        before = target.data.copy(); v0 = C.volume_mm3(target)
        C._bool(target, t, "UNION", keep_tool=True)
        v1 = C.volume_mm3(target)
        if len(target.data.vertices) == 0 or v1 < 0.995 * v0:
            old = target.data; target.data = before; bpy.data.meshes.remove(old)
            C.FAILED.append((t.name, "UNION", v0, v1)); log(f"[csg] union {t.name} ({label}) FAILED (vol {v0:.0f} -> {v1:.0f}); restored")
        else:
            bpy.data.meshes.remove(before)
        bpy.data.objects.remove(t, do_unlink=True)
    return target


def chk(step, o):
    import bmesh
    (x0, x1), (y0, y1), (z0, z1) = C.bbox(o)
    bm = bmesh.new(); bm.from_mesh(o.data)
    bad = [e for e in bm.edges if not e.is_manifold]
    where = [tuple(round(v, 1) for v in ((e.verts[0].co + e.verts[1].co) / 2)) for e in bad[:4]]
    bm.free()
    log(f"  step {step}: vol {C.volume_mm3(o)/1000:.2f} cm3 bbox x[{x0:.1f},{x1:.1f}] y[{y0:.1f},{y1:.1f}] z[{z0:.1f},{z1:.1f}] verts {len(o.data.vertices)} nonmanifold_edges {len(bad)} {where}")

# ---------------- profile overrides (styled_v1 numbers; tags as in bodywork_params.py) ---------------------------------------------
P.PROFILE = "carlook"
P.WALL = 1.6; P.WALL_NOSE = 2.4; P.FACE_WALL = 2.4; P.WALL_ROOF = 2.4; P.WALL_LOADED = 2.4   # FACE_WALL 2.4: the 6 mm proud frame is the mouth lip now
P.NOSE_WALL_GAP = 3.8; P.NOSE_ROOF_CLEAR = 6.8
P.FACE_SPLIT_BACK = 10.0; P.FACE_SLEEVE_L = 10.0; P.SLEEVE_T = 2.0; P.TONGUE_T = 1.6; P.FACE_SCREW_Z = 19.0
P.LOUVRE_H = 8.0; P.LOUVRE_PITCH = 10.5; P.LOUVRE_RAKE = 1.0; P.LOUVRE_PROUD = 2.0; P.LOUVRE_LIP_T = 2.0
P.STEERING_LOCK_DEG = 35.0; P.WHEEL_BUMP = 15.0; P.WHEEL_DROOP = 10.0; P.TYRE_WIDEN = 3.2; P.WHEEL_ARCH_MARGIN = 5.0
P.SHOCK_CLEAR = 16.0; P.PUPIL_BACK = 0.5; P.BUMPER_PROUD = 15.0; P.BUMPER_CHAMFER = 2.0; P.BUMPER_END_CHAMFER = 4.0
P.KEEPER_SCREW = "M3 x 14 nylon thumb screw (tool-free); M3 x 10 nylon thumb screw for the face; steel M3 x 8 for the bars and the tongues"
P.RENDER_SAMPLES = 64; P.RENDER_RES = (1400, 1000)
P.MASS_TARGET_G = 180.0          # RULE (brief round 3): soft limit for a car body
SLOT_BAR = 2.5                   # RULE: bar between slots (>= 1.2 min feature)
WEB_Z = (30.0, 32.4)             # RULE (B): inner-wall-to-skin web (above the USB port window, below the HAT top 48.6 at |y| > 56)
INNER_X = (-36.0, 50.0)          # RULE (B): inner wall / keeper span (styled KEEPER_EXTEND L)
TONGUE_L = 10.0                  # RULE
LED_SLOT = (18.0, 22.5, 30.5)    # RULE (B): centre tail-light slot: |y| <=, z0, z1 (the tail LED tip is at (-84, 0, 26.5))
FRAME_PROUD = 8.0                # RULE: windshield frame proud of the face (6 left the roof-pitch30-nose sphere at 9.6 < 10 mm on H2; 8 adds ~1.7 mm along that ray)


# ----------------------------------------------------------------------------------------------------------------------- strict motion (styled)
def strict_motion(m, D):
    env = []
    for side in ("FL", "FR"):
        T0 = m.objs[f"Tyre_{side}_rubber"]["V"]; yc = T0[:, 1].mean()
        T = np.vstack([T0, T0 + np.array([0, P.TYRE_WIDEN * np.sign(yc), 0]), T0 - np.array([0, P.TYRE_WIDEN * np.sign(yc), 0])])
        hub = m.objs["Hub_carrier_front_L" if side == "FL" else "Hub_carrier_front_R"]["V"].mean(0)
        for a in np.linspace(-P.STEERING_LOCK_DEG, P.STEERING_LOCK_DEG, 15):
            ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
            R = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
            Tr = (T - hub) @ R.T + hub
            for dz in (-P.WHEEL_DROOP, 0.0, P.WHEEL_BUMP):
                env.append(Tr + np.array([0, 0, dz]))
    for side in ("RL", "RR"):
        T0 = m.objs[f"Tyre_{side}_rubber"]["V"]; yc = T0[:, 1].mean()
        T = np.vstack([T0, T0 + np.array([0, P.TYRE_WIDEN * np.sign(yc), 0]), T0 - np.array([0, P.TYRE_WIDEN * np.sign(yc), 0])])
        for dz in (-P.WHEEL_DROOP, 0.0, P.WHEEL_BUMP):
            env.append(T + np.array([0, 0, dz]))
    env = np.vstack(env)
    m.tyre_env = env
    sh = m.cloud(names=("Shock_", "Tower_"))
    sh_mid = sh[(sh[:, 0] > P.TAPER_START_X - 15) & (sh[:, 0] < P.TAPER_END_X + 5)]
    top = float(sh_mid[:, 2].max()) if len(sh_mid) else float(sh[:, 2].max())
    P.MID_BOTTOM_Z = max(-2.7, top + P.SHOCK_CLEAR); P.NOSE_BOTTOM_Z = max(4.0, P.MID_BOTTOM_Z)
    out = dict(strict_lock_deg=P.STEERING_LOCK_DEG, strict_bump=P.WHEEL_BUMP, strict_droop=P.WHEEL_DROOP, tyre_widen_mm=P.TYRE_WIDEN,
               shock_tower_top_mid=top, MID_BOTTOM_Z=P.MID_BOTTOM_Z, env_bb=[env.min(0).round(2).tolist(), env.max(0).round(2).tolist()])
    D["front_tyre_envelope_bb"] = out["env_bb"]
    log("strict motion:", out)
    return out


# ----------------------------------------------------------------------------------------------------------------------- helpers
def y_at(pf, x, z):
    """Outer surface half width at (x, z) from the profile parameters (rocker/side/shoulder/pillar; roof corner approximated)."""
    p = pf(x)
    if z <= p["zsh"]:
        return p["W"]
    if z <= p["zbelt"]:
        return G_.lerp(p["W"], p["Wg"], (z - p["zsh"]) / max(1e-6, p["zbelt"] - p["zsh"]))
    zt = p["zroof"] - p["rrz"]
    if z <= zt:
        return G_.lerp(p["Wg"], p["Wgt"], (z - p["zbelt"]) / max(1e-6, zt - p["zbelt"]))
    return p["Wgt"] - p["rry"] * (1 - math.sqrt(max(0.0, 1 - ((z - zt) / max(1e-6, p["rrz"])) ** 2)))


def hood_profile(K_):
    pf = K_["profile"]; hood = K_["hood"]
    def hp(x):
        p = pf(min(x, CC.X_FACE))
        zr = hood(x)
        W = p["W"]
        zbelt = zr - 12.0
        return dict(W=W, zb=p["zb"], rb=p["rb"], zsh=zbelt - 4.0, Wg=W - 4.0, zbelt=zbelt, Wgt=W - 7.0, zroof=zr, rry=7.0, rrz=7.0)
    return hp


# ----------------------------------------------------------------------------------------------------------------------- body
def build_parts(K_, D, G, col, m):
    notes = {}; vent = {}; vent_kind = {}
    pf = K_["profile"]; fam = K_["family"]
    XT, XTS, XCS, XF = CC.X_TAIL, CC.X_TAIL_SPLIT, CC.X_CABIN_SPLIT, CC.X_FACE
    FACE_SPLIT = XF - P.FACE_WALL - P.FACE_SPLIT_BACK          # 153.2
    XSL = FACE_SPLIT - P.FACE_SLEEVE_L                          # 143.2
    extra = [v + d for v in (XTS, XCS, FACE_SPLIT, XSL) for d in (-0.6, 0.6)]      # stations beside, never on, the split planes
    # --- hull
    outer = G_.body_loft("outer", XT, XF, pf, col, extra_x=extra)
    void = G_.body_loft("void", XT + CC.T_TAIL, XF - P.FACE_WALL, pf, col, inner=(CC.T_SIDE, CC.T_ROOF), extra_x=extra)
    chk("outer", outer); chk("void", void)
    shell = C.difference(outer, void); shell.name = "hull"
    x_front_most = XF
    if fam == "H":
        hp = hood_profile(K_)
        xhe = K_["x_hood_end"]; x_front_most = xhe
        ho = G_.body_loft("hood_o", XF - P.FACE_WALL - 0.4, xhe, hp, col, step=2.0)          # a beak on the face wall: no internal shelf in the nose
        hv = G_.body_loft("hood_v", XF - P.FACE_WALL - 1.7, xhe - P.FACE_WALL, hp, col, step=2.0, inner=(CC.T_SIDE, CC.T_ROOF))
        C.union(shell, ho); C.difference(shell, hv)
        chk("after hood", shell)
    # --- wheel arches (strict envelope hull + margin), lips
    env = m.tyre_env
    A = K_["arch"]
    arch_polys = {}
    for tag, sel in (("front", env[:, 0] > 0), ("rear", env[:, 0] < 0)):
        poly = G_.arch_polygon(env[sel], A["margin"], square=A["square"])
        arch_polys[tag] = poly
        for s in (1, -1):
            C.difference(shell, G_.arch_cutter(poly, s * 40.0, s * 140.0, col, "arch_" + tag))
    notes["arch_polys_XZ"] = {k: [[round(a, 1), round(b, 1)] for a, b in v] for k, v in arch_polys.items()}
    chk("after arches", shell)
    # skin band for the lips: between the outer surface + lip_proud and the inner surface - 0.2
    band_o = G_.body_loft("band_o", XT - 1, XF + 1, pf, col, step=4.0, inner=(-A["lip_proud"], -A["lip_proud"]))
    band_i = G_.body_loft("band_i", XT - 2, XF + 2, pf, col, step=4.0, inner=(CC.T_SIDE - 0.3, CC.T_ROOF - 0.3))
    C.difference(band_o, band_i)
    lips = []
    for tag, poly in arch_polys.items():
        xs = [p[0] for p in poly]
        Wmin = min(pf(x)["W"] for x in np.linspace(min(xs), max(xs), 9)); Wmax = max(pf(x)["W"] for x in np.linspace(min(xs), max(xs), 9))
        zb_arch = min(pf(x)["zb"] for x in np.linspace(min(xs), max(xs), 9))
        for s in (1, -1):
            lip = G_.arch_lip(poly, A["lip_w"], s * (Wmin - 2.0), s * (Wmax + A["lip_proud"] + 0.5), col, "lip_" + tag)
            C.intersect(lip, C.copy_obj(band_o, "band_c"))
            C.intersect(lip, C.box(min(xs) - 20, max(xs) + 20, -200, 200, zb_arch + 0.5, 200, "lipclip", col))   # never below the rocker edge
            lips.append(lip)
    bpy.data.objects.remove(band_o, do_unlink=True)
    C.union(shell, C.concat(lips, "lips"))
    chk("after lips", shell)
    # --- louvred side windows and fender gills (both flanks)
    k = P.LOUVRE_RAKE; h = P.LOUVRE_H
    win_cut = []; win_lip = []
    def louvres(name, x0, x1, z0, rows, key):
        """All rows of one opening share one reference y (the wall at the opening's mid height): on a sloped pillar the rows then
        keep their 10.5 mm pitch and the lips stay clear of the slot above (per-row references made the lips poke into the next slot).
        The lip roots reach 5 mm in so they are anchored even where the wall is 3.5 mm inboard of the reference."""
        nonlocal win_cut, win_lip
        zmid = z0 + (rows * P.LOUVRE_PITCH - (P.LOUVRE_PITCH - h)) / 2
        xm = (x0 + x1) / 2
        root = 3.0 + max(0.0, y_at(pf, xm, zmid) - y_at(pf, xm, z0 + rows * P.LOUVRE_PITCH + 2.0)) + 2.0   # anchored where the pillar leans in
        for s in (1, -1):
            yf = (lambda x: y_at(pf, x, zmid))
            tf = (lambda x: 2.2)
            cu, li, area = G_.louvre_window(f"{name}_{'L' if s > 0 else 'R'}", x0, x1, s, yf, tf, z0, rows, h, P.LOUVRE_PITCH, k, P.LOUVRE_PROUD, P.LOUVRE_LIP_T, col, root=root, lip_dz=0.15, lip_dx=0.6)
            win_cut += cu; win_lip += li
            vent[key] = vent.get(key, 0) + area
    for (x0, x1, z0, rows, tag) in K_["windows"]:
        louvres("win_" + tag, x0, x1, z0, rows, "window_" + tag + ("_intake" if z0 + h <= 30 else "_exhaust"))
    gx0, gx1, gz0, grows = K_["gills"]
    louvres("gill", gx0, gx1, gz0, grows, "fender_gills_intake")
    SKIP = os.environ.get("CARLOOK_SKIP", "").split(",")
    if "wincut" not in SKIP:
        C.difference_each(shell, win_cut, "window louvres")
        chk("after window cutters", shell)
    if "winlip" not in SKIP:
        union_each(shell, win_lip, "window lips")
    chk("after windows", shell)
    # --- rear window, tail lights, centre LED slot (tail face)
    yh, z0, z1 = K_["rear_window"][:3]
    depth = K_["rear_window"][3] if len(K_["rear_window"]) > 3 else 6.0
    cuts, area = G_.slot_grid_y(XT - 2, XT + depth, -yh, yh, z0, z1, h, SLOT_BAR, col, "rearwin")
    vent["rear_window_exhaust"] = area
    ty0, ty1, tz0, tz1 = K_["lights"]["tail"]
    for s in (1, -1):
        cu, a2 = G_.slot_grid_y(XT - 2, XT + CC.T_TAIL + 2, min(s * ty0, s * ty1), max(s * ty0, s * ty1), tz0, tz1, h, SLOT_BAR, col, "taillamp")
        cuts += cu; vent["tail_lamp_slots_exhaust"] = vent.get("tail_lamp_slots_exhaust", 0) + a2
    ly, lz0, lz1 = LED_SLOT
    cuts.append(C.box(XT - 2, XT + CC.T_TAIL + 2, -ly, ly, lz0, lz1, "ledslot", col)); vent["centre_led_slot"] = 2 * ly * (lz1 - lz0)
    C.difference_each(shell, cuts, "tail openings")
    # --- roof vent
    if K_.get("roof_vent"):
        rx0, rx1, ryh = K_["roof_vent"]
        zr = pf((rx0 + rx1) / 2)["zroof"]
        cu, a3 = G_.roof_slots(rx0, rx1, -ryh, ryh, zr - 6, zr + 4, h, SLOT_BAR, col, along="y")
        C.difference_each(shell, cu, "roof vent"); vent["roof_slots_exhaust"] = a3
    # --- grille (C: lower face; H: hood front face) and headlights
    gyh, gz0, gz1, gkind = K_["grille"]
    xg = XF if fam == "C" else K_["x_hood_end"]
    if gkind == "horizontal":
        cu, a4 = G_.slot_grid_y(xg - P.FACE_WALL - 2, xg + 2, -gyh, gyh, gz0, gz1, h, SLOT_BAR, col, "grille")
    else:
        cu = []; a4 = 0.0; y = -gyh
        while y + h <= gyh + 1e-6:
            cu.append(C.box(xg - P.FACE_WALL - 2, xg + 2, y, y + h, gz0, gz1, "grillev", col)); a4 += h * (gz1 - gz0); y += h + 4.0
    C.difference_each(shell, cu, "grille"); vent["grille_intake"] = a4
    if K_.get("hood_vents"):
        hx0, hx1, hyh = K_["hood_vents"]; hood = K_["hood"]; cu = []; a5 = 0.0
        x = hx0
        while x + 5.7 <= hx1 + 1e-6:
            cu.append(C.box(x, x + 5.7, -hyh, hyh, hood(x + 5.7) - 12.0, hood(x) + 3.0, "hoodvent", col)); a5 += 2 * hyh * 8.0; x += 5.7 + 3.0
        C.difference_each(shell, cu, "hood vents"); vent["hood_louvres_intake"] = a5
    hy, hz, hd, hkind = K_["lights"]["head"]
    xl = XF if fam == "C" else K_["x_hood_end"]
    for s in (1, -1):
        if hkind.startswith("round"):
            C.difference(shell, G_.round_recess(xl - 1.5, xl + 3, s * hy, hz, hd, col))
            if hkind == "round_bezel":
                C.union(shell, G_.ring_boss(xl - 0.3, xl + 2.0, s * hy, hz, hd + 6.0, hd, col))
        else:
            C.difference(shell, C.box(xl - 1.5, xl + 3, s * (hy - 9), s * (hy + 9), hz - hd / 2, hz + hd / 2, "rectlamp", col))
    # --- extras
    if "spoiler" in K_["extras"]:
        pt = pf(XT + 1.0); zr = pt["zroof"]
        sp = C.box(XT - 12.0, XT + 3.0, -(pt["Wgt"] - 2.0), pt["Wgt"] - 2.0, zr - 2.4, zr, "spoiler", col)
        C.union(sp, C.box(XT - 12.0, XT - 9.6, -(pt["Wgt"] - 2.0), pt["Wgt"] - 2.0, zr - 2.4, zr + 4.0, "spoilerlip", col))
        C.union(shell, sp); notes["spoiler"] = "2.4 mm plate 12 mm behind the tail at the roof, with a 4 mm lip"
    if "roof_rails" in K_["extras"]:
        zr = pf(0.0)["zroof"]
        # two rails + three cross bars (the bars stop 0.01 mm short of the rails: no coplanar faces), unioned one at a time
        xa, xb_, ya, yb_, t_ = -100.0, 140.0, 52.0, 56.0, 4.0
        bars_x = [(-90.0, -86.0), (20.0, 24.0), (130.0, 134.0)]
        rails = [C.box(xa, xb_, s * ya, s * yb_, zr - 0.5, zr + 3.0, "rail", col) for s in (1, -1)]
        rails += [C.box(bx0, bx1, -ya + 0.01, ya - 0.01, zr - 0.5, zr + 3.0, "crossbar", col) for bx0, bx1 in bars_x]
        for r_ in rails:
            C.union(shell, r_)
        notes["roof_rails"] = "two 4 x 3 mm rails at |y| 52..56, X -100..140, three cross bars: the skid rails in a rollover and the bed contact when printed roof-down"
    if "spare_wheel" in K_["extras"]:
        ring = C.cylinder(0.0, 28.0, XT - 6.0, XT + 1.0, 56.0, "spare", n=48, collection=col, axis="x")
        C.difference(ring, C.cylinder(0.0, 28.0, XT - 8.0, XT + 2.0, 38.0, "sparehole", n=48, collection=col, axis="x"))
        C.union(shell, ring); notes["spare_wheel"] = "56/38 mm ring 6 mm proud on the tailgate; the centre LED slot sits inside it"
    chk("after features", shell)
    # --- door shut lines (engraved, sides only)
    for xd in K_["doors"]:
        pz = pf(xd)
        C.difference(shell, G_.groove_ring("door", xd, pf, col, width=1.0, depth=0.4, zmax=pz["zroof"] - pz["rrz"] - 3.0))
    # --- mouth: Family C = FOV + 5 deg all round; Family H = bottom ray 31 deg below the axis (hood band ~9 deg of the 80)
    apex = np.array(D["lens_apex_B"]) - P.PUPIL_BACK * np.array(D["camera_axis_B"]); ax = np.array(D["camera_axis_B"])
    D["mouth_origin_B"] = apex.round(3).tolist()
    top, bot, side = (45.0, 45.0, 65.0) if fam == "C" else (45.0, 31.0, 65.0)
    notes["mouth_cone_deg"] = dict(top_above_axis=top, bottom_below_axis=bot, side=side)
    mouth = G_.mouth_polygon(apex, ax, XF, top, bot, side)
    notes["mouth_outer_face_YZ"] = [[round(a, 1), round(b, 1)] for a, b in mouth]
    notes["mouth_height_mm"] = round(max(b for a, b in mouth) - min(b for a, b in mouth), 1)
    notes["mouth_width_mm"] = round(max(a for a, b in mouth) - min(a for a, b in mouth), 1)
    # windshield frame = the mouth's crush rim: 5 mm wide rails, FRAME_PROUD ahead of the face, from the cowl to the header; the FOV
    # pyramid (cut next) slopes its inner edges to the cone, so it also does what styled_v1's chin wedge and brow did (REVIEW s.4)
    ys = [a for a, b in mouth]; zs = [b for a, b in mouth]
    pzf = pf(XF - 1.0)
    z_head = pzf["zroof"] - pzf["rrz"] - 2.0
    wy = min(max(ys) + 14.0, pzf["Wg"] - 6.0)
    # the top rail is a visor band from 2 mm above the mouth to the header (the roof-pitch30-nose sphere reached the lens over a
    # thin top rail at the header: 9.6 < 10 mm); the pyramid cut slopes its underside to the cone's top ray
    fr = C.box(XF - 0.8, XF + FRAME_PROUD, -wy, wy, min(zs) - 4.0, z_head, "wsframe", col)
    C.difference(fr, C.box(XF - 1.3, XF + FRAME_PROUD + 1, -wy + 5.0, wy - 5.0, min(zs) + 1.0, max(zs) + 2.0, "wsframei", col))
    C.union(shell, fr)
    notes["windshield_frame_YZ"] = dict(y=round(wy, 1), z=[round(min(zs) - 4.0, 1), round(z_head, 1)], proud=FRAME_PROUD, rail_w=5.0, visor_band_z=[round(max(zs) + 2.0, 1), round(z_head, 1)])
    C.difference(shell, C.prism_yz(mouth, XF - P.FACE_WALL - 1.5, XF + FRAME_PROUD + 1.5, "mouth", col))
    pyr = G_.fov_pyramid_custom(apex, ax, top, bot, side)
    C.difference(shell, pyr, keep_tool=True)
    chk("after mouth", shell)
    # --- split: TAIL | CABIN | NOSE | FACE
    tail = C.copy_obj(shell, "TAIL"); C.plane_split_x(tail, XTS, "below")
    cabin = C.copy_obj(shell, "CABIN"); C.plane_split_x(cabin, XTS, "above"); C.plane_split_x(cabin, XCS, "below")
    nose = shell; nose.name = "NOSE"; C.plane_split_x(nose, XCS, "above")
    face = C.copy_obj(nose, "FACE"); C.plane_split_x(face, FACE_SPLIT, "above")
    C.plane_split_x(nose, XSL, "below")
    zmin_t = pf(XTS)["zb"] + CC.T_SIDE + 1.0
    # tongues into the cabin (tail: X -40.2..-30; nose: X 90..100.2), with roof wedge bosses + inserts; cabin roof: clearance + counterbore
    def tongue_with_bosses(name, x0, x1, xs_, pf_):
        t = G_.tongue_ring(name, x0, x1, pf_, col, (CC.T_SIDE + P.SLIP, CC.T_ROOF + P.SLIP), (CC.T_SIDE + P.SLIP + P.TONGUE_T, CC.T_ROOF + P.SLIP + P.TONGUE_T), zmin_t)
        zt = pf_(xs_)["zroof"] - CC.T_ROOF - P.SLIP
        jb = []; jh = []
        for s in (1, -1):
            yj = s * 26.0
            wedge = [(x0 + 1.0, zt - P.TONGUE_T + 0.5), (x1 - 1.0, zt - P.TONGUE_T + 0.5), ((x0 + x1) / 2, zt - P.TONGUE_T - 6.5)]
            jb.append(C.prism_xz(wedge, yj - 4.5, yj + 4.5, "jboss", col))
            jh.append(C.cylinder(xs_, yj, zt - P.TONGUE_T - 7.5, zt + 1, P.M3_INSERT_HOLE + P.PRINT_HOLE_COMP, "jins", collection=col))
        C.union(t, C.concat(jb, "jbosses")); C.difference_each(t, jh, "joint inserts")
        for s in (1, -1):
            zr = pf_(xs_)["zroof"]
            C.difference(cabin, C.cylinder(xs_, s * 26.0, zr - CC.T_ROOF - 1, zr + 2, P.M3_CLEAR + P.PRINT_HOLE_COMP, "jclear", collection=col))
            C.difference(cabin, C.cylinder(xs_, s * 26.0, zr - 2.0, zr + 2, P.M3_HEAD_D + P.PRINT_HOLE_COMP, "jcb", collection=col))
        return t
    C.union(tail, tongue_with_bosses("ttongue", XTS - 0.2, XTS + TONGUE_L, XTS + 5.0, pf))
    C.union(nose, tongue_with_bosses("ntongue", XCS - TONGUE_L, XCS + 0.2, XCS - 5.0, pf))
    for part_ in (tail, nose):                                   # the tongues must not bridge the wheel arches (nose tongue X 90..100 is in the front arch)
        for tag, poly in arch_polys.items():
            for s in (1, -1):
                C.difference(part_, G_.arch_cutter(poly, s * 40.0, s * 140.0, col, "arch_t_" + tag))
    notes["joint_screws_B"] = [[XTS + 5.0, 26.0], [XTS + 5.0, -26.0], [XCS - 5.0, 26.0], [XCS - 5.0, -26.0]]
    # face sleeve / nose tongue2 (styled logic)
    zmin_f = pf(XSL)["zb"] + 0.3
    sleeve = G_.tongue_ring("sleeve", XSL, FACE_SPLIT + 0.3, pf, col, (0.02, 0.02), (P.SLEEVE_T, P.SLEEVE_T), zmin_f)
    C.union(face, sleeve)
    t2 = G_.tongue_ring("tongue2", XSL - 0.2, FACE_SPLIT, pf, col, (P.SLEEVE_T + P.SLIP, P.SLEEVE_T + P.SLIP), (P.SLEEVE_T + P.SLIP + P.TONGUE_T, P.SLEEVE_T + P.SLIP + P.TONGUE_T), zmin_f)
    jz = P.FACE_SCREW_Z; xf_ = FACE_SPLIT - 5.0
    jb2 = []; jh2 = []; fh = []
    for s_ in (1, -1):
        yo_t = y_at(pf, xf_, jz) - (P.SLEEVE_T + P.SLIP); yin_t = yo_t - P.TONGUE_T
        jb2.append(C.box(XSL + 0.5, FACE_SPLIT - 0.5, min(s_ * (yin_t - 7.0), s_ * (yin_t + 0.5)), max(s_ * (yin_t - 7.0), s_ * (yin_t + 0.5)), jz - 4.5, jz + 4.5, "fboss", col))
        jh2.append(C.cylinder(xf_, jz, s_ * (yo_t + 1.0), s_ * (yo_t - P.M3_INSERT_DEPTH), P.M3_INSERT_HOLE + P.PRINT_HOLE_COMP, "fins", axis="y", collection=col))
        fh.append(C.cylinder(xf_, jz, s_ * (y_at(pf, xf_, jz) + 3.0), s_ * (yo_t - 0.5), P.M3_CLEAR + P.PRINT_HOLE_COMP, "fclr", axis="y", collection=col))
    C.union(t2, C.concat(jb2, "fbosses")); C.difference_each(t2, jh2, "face inserts"); C.union(nose, t2); C.difference_each(face, fh, "face clearance")
    notes["face_split_x"] = round(FACE_SPLIT, 2); notes["face_sleeve_from_x"] = round(XSL, 2); notes["face_screws_B"] = [[round(xf_, 1), round(y_at(pf, xf_, jz), 1), jz]]
    # --- cabin inner structure: inner walls on the plate edge, web to the skin, flanges, keeper bosses, port window, SD notch
    W, Wo = G["W"], G["W_out"]; tL = P.WALL_LOADED
    x0i, x1i = INNER_X
    inner = []
    for s in (1, -1):
        inner.append(C.box(x0i, x1i, s * W, s * Wo, G["Z_foot"], WEB_Z[1], "innerwall", col))
        web = C.box(x0i + 0.5, x1i - 0.5, s * (W + 0.3), s * (max(pf(x)["W"] for x in (x0i, 0.0, x1i)) + 1.0), WEB_Z[0] + 0.3, WEB_Z[1] - 0.3, "web", col)   # staggered: no coplanar end faces
        C.intersect(web, G_.body_loft("webclip", x0i - 2, x1i + 2, pf, col, step=6.0, inner=(0.6, 0.6)))
        inner.append(web)
        poly = [(s * (W - P.FLANGE_IN), G["Z_foot"]), (s * (W + 0.6), G["Z_foot"]), (s * (W + 0.6), G["Z_foot"] + tL + P.FLANGE_IN), (s * (W - P.FLANGE_IN), G["Z_foot"] + tL)]
        if s < 0:
            poly = list(reversed(poly))
        inner.append(C.prism_yz(poly, x0i - 0.5, x1i + 0.5, "flange", col))
    bosses = []; inserts = []
    for side, (kx0, kx1) in P.KEEPER_X.items():
        s = 1 if side == "L" else -1
        xc = (kx0 + kx1) / 2
        for xs in (xc - P.KEEPER_SCREW_PITCH / 2, xc + P.KEEPER_SCREW_PITCH / 2):
            poly = [(s * (Wo - 0.6), -P.PLATE_T + 0.2), (s * (Wo + P.BOSS_OUT), -P.PLATE_T + 0.2), (s * (Wo + P.BOSS_OUT), P.BOSS_H - P.BOSS_OUT - 0.6), (s * (Wo - 0.6), P.BOSS_H)]
            if s < 0:
                poly = list(reversed(poly))
            b = C.prism_yz(poly, xs - P.BOSS_W / 2 - 4, xs + P.BOSS_W / 2 + 4, "boss", col)
            trap = [(xs - P.BOSS_W / 2 - 4, s * (Wo - 1)), (xs + P.BOSS_W / 2 + 4, s * (Wo - 1)), (xs + P.BOSS_W / 2, s * (Wo + P.BOSS_OUT + 1)), (xs - P.BOSS_W / 2, s * (Wo + P.BOSS_OUT + 1))]
            if s < 0:
                trap = list(reversed(trap))
            C.intersect(b, C.prism_xy(trap, -50, 50, "bosstrap", col))
            bosses.append(b)
            ys = s * (Wo + P.BOSS_OUT / 2 + 0.3)
            inserts.append(C.cylinder(xs, ys, -P.PLATE_T - 1, -P.PLATE_T + 0.2 + P.M3_INSERT_DEPTH, P.M3_INSERT_HOLE + P.PRINT_HOLE_COMP, "ins", collection=col))
            notes.setdefault("keeper_screws_B", []).append([round(xs, 2), round(ys, 2)])
    for grp in (inner[0::3], inner[1::3], inner[2::3], bosses):       # walls, webs, flanges, bosses: each group is disjoint
        C.union(cabin, C.concat(list(grp), "innerstruct"))
    C.difference_each(cabin, inserts, "inserts")
    op = []
    sp = D["side_ports_bb"]; mg = P.PORT_WINDOW_MARGIN
    rj = m.objs["Pi_Ethernet_RJ45"]["bb"]; u3 = m.objs["Pi_USB3_stack"]["bb"]
    xbar = (u3[1][0] + rj[0][0]) / 2
    op.append(C.box(sp[0][0] - mg, xbar - 1.5, -Wo - 4, -W + 1, sp[0][2] - mg, sp[1][2] + mg, "win_usb", col))
    op.append(C.box(xbar + 1.5, sp[1][0] + mg, -Wo - 4, -W + 1, sp[0][2] - mg, sp[1][2] + mg, "win_rj45", col))
    notes["port_window_right_inner_wall"] = dict(x=[round(sp[0][0] - mg, 1), round(sp[1][0] + mg, 1)], z=[round(sp[0][2] - mg, 1), round(sp[1][2] + mg, 1)])
    sx0, sx1, shh = P.SD_WINDOW
    op.append(C.box(sx0, sx1, W - P.FLANGE_IN - 1, Wo + 4, -10, G["Z_foot"] + shh, "win_sd", col))
    C.difference_each(cabin, op, "inner wall openings")
    chk("cabin", cabin); chk("tail", tail); chk("nose", nose); chk("face", face)
    # --- bumper bar: one crush bar at the foot of the face (C) or of the grille (H); screwed from behind the wall (styled logic)
    xb0 = XF if fam == "C" else K_["x_hood_end"]
    byh, bz0, bz1, bproud = K_["bumper"]["lower"]
    xb1 = xb0 + bproud
    lower = C.box(xb0 - 0.5, xb1, -byh, byh, bz0, bz1, "BUMPER_LOWER", col); lower.name = "BUMPER_LOWER"
    notes["bumper_lower_z"] = [round(bz0, 1), round(bz1, 1)]
    bars = {}
    cb = P.BUMPER_CHAMFER; ce = P.BUMPER_END_CHAMFER
    for bar, (xa, xb_, wb) in ((lower, (xb0, xb1, byh)),):
        (_, _), (_, _), (bz0_, bz1_) = C.bbox(bar)
        C.intersect(bar, C.prism_xz([(xa - 1, bz0_), (xb_ - cb, bz0_), (xb_, bz0_ + cb), (xb_, bz1_ - cb), (xb_ - cb, bz1_), (xa - 1, bz1_)], -wb - 1, wb + 1, "bchz", col))
        C.intersect(bar, C.prism_xy([(xa - 1, -wb), (xb_ - ce, -wb), (xb_, -wb + ce), (xb_, wb - ce), (xb_ - ce, wb), (xa - 1, wb)], bz0_ - 1, bz1_ + 1, "bchy", col))
        zc = (bz0_ + bz1_) / 2
        if bz1_ - bz0_ >= 9.0:
            cs = [C.box(xa + 2.5, xa + 5.0, -wb - 1, wb + 1, zc - 3.6, zc - 1.6, "crush", col), C.box(xa + 6.5, xa + 9.0, -wb - 1, wb + 1, zc + 1.6, zc + 3.6, "crush", col)]
            C.difference_each(bar, cs, "crush slots")
        for ys in (-P.BUMPER_SCREW_Y, P.BUMPER_SCREW_Y):
            C.difference(bar, C.cylinder(ys, zc, xa - 2, xa + P.M3_INSERT_DEPTH, P.M3_INSERT_HOLE + P.PRINT_HOLE_COMP, "bins", axis="x", collection=col))
            C.difference(face, C.cylinder(ys, zc, xa - P.FACE_WALL - 2, xa + 2, P.M3_CLEAR + P.PRINT_HOLE_COMP, "bclr", axis="x", collection=col))
            notes.setdefault("bumper_screws_B", []).append([round(xa, 1), round(ys, 1), round(zc, 1)])
        bars[bar.name] = bar
    for bar in bars.values():
        C.difference(bar, pyr, keep_tool=True)
    bpy.data.objects.remove(pyr, do_unlink=True)
    # --- keepers (styled)
    keepers = {}
    for side, (kx0, kx1) in P.KEEPER_X.items():
        s = 1 if side == "L" else -1
        y_in = D["plate_half_w"] - P.FLANGE_IN
        ex0, ex1 = P.KEEPER_EXTEND.get(side, (kx0, kx1))
        kp = C.box(ex0, ex1, s * y_in, s * (y_in + P.KEEPER_W), -P.PLATE_T - P.SLIP - P.KEEPER_T, -P.PLATE_T - P.SLIP, "KEEPER_" + side, col)
        if side in P.KEEPER_LIP_SIDES:
            lip = C.box(ex0, ex1, s * (y_in + P.KEEPER_W - 3.0), s * (y_in + P.KEEPER_W), -P.PLATE_T - P.SLIP - P.KEEPER_T - P.KEEPER_LIP, -P.PLATE_T - P.SLIP - P.KEEPER_T + 0.5, "klip", col)
            C.union(kp, lip)
        for xs, ys in notes["keeper_screws_B"]:
            if kx0 - 1 <= xs <= kx1 + 1 and (ys > 0) == (s > 0):
                C.difference(kp, C.cylinder(xs, ys, -P.PLATE_T - P.SLIP - P.KEEPER_T - P.KEEPER_LIP - 1, -P.PLATE_T + 1, P.M3_CLEAR + P.PRINT_HOLE_COMP, "kh", collection=col))
        kp.name = "KEEPER_" + side
        keepers[kp.name] = kp
    parts = {"TAIL": tail, "CABIN": cabin, "NOSE": nose, "FACE": face, **bars, **keepers}
    for nm, o in parts.items():
        o.name = nm
        C.cleanup(o)
        man, bad = C.is_manifold(o)
        log(f"part {nm}: manifold={man} bad_edges={bad} vol={C.volume_mm3(o)/1000:.2f} cm3")
    # --- vent accounting
    for kk, v in list(vent.items()):
        vent_kind[kk] = "intake" if ("intake" in kk or kk in ("grille_intake",)) else "exhaust"
    vent_throat = {kk: v * (math.cos(math.atan(k)) if ("window" in kk or "gill" in kk or "hood_louvre" in kk) else 1.0) for kk, v in vent.items()}
    notes["vent_area_mm2"] = {kk: round(v) for kk, v in vent.items()}
    notes["vent_kind"] = vent_kind
    notes["vent_area_total_cm2"] = round(sum(vent.values()) / 100, 1)
    notes["vent_throat_total_cm2"] = round(sum(vent_throat.values()) / 100, 1)
    notes["vent_intake_cm2"] = round(sum(v for kk, v in vent.items() if vent_kind[kk] == "intake") / 100, 1)
    notes["vent_exhaust_cm2"] = round(sum(v for kk, v in vent.items() if vent_kind[kk] == "exhaust") / 100, 1)
    notes["vent_intake_throat_cm2"] = round(sum(v for kk, v in vent_throat.items() if vent_kind[kk] == "intake") / 100, 1)
    notes["vent_exhaust_throat_cm2"] = round(sum(v for kk, v in vent_throat.items() if vent_kind[kk] == "exhaust") / 100, 1)
    notes["body_extents_B"] = dict(x=[XT, x_front_most + bproud], roof_max=max(pf(x)["zroof"] for x in np.linspace(XT, XF, 60)),
                                   W_max=max(pf(x)["W"] for x in np.linspace(XT, XF, 60)) + A["lip_proud"], zb_min=min(pf(x)["zb"] for x in np.linspace(XT, XF, 60)))
    return parts, notes


# ----------------------------------------------------------------------------------------------------------------------- print orientation
PRINT_ORIENT = {
    "TAIL": (Matrix(((0, 1, 0), (0, 0, 1), (1, 0, 0))), "PETG", "tail face down (tail-light slots on the bed; roof slope and spoiler print as walls)"),
    "CABIN": (Matrix(((1, 0, 0), (0, -1, 0), (0, 0, -1))), "PETG", "roof down (flat roof or rails on the bed; pillars lean <= 15 deg; louvre lips 45 deg; web bridges 24 mm)"),
    "NOSE": (Matrix(((0, -1, 0), (0, 0, 1), (-1, 0, 0))), "PETG", "front (tongue end) down"),
    "FACE": (Matrix(((0, 1, 0), (0, 0, 1), (1, 0, 0))), "PETG", "standing on the sleeve end (X 143.2 plane; brim): the proud windshield frame and lamp bezels print as walls, the H hood at 45 deg"),
    "BUMPER_LOWER": (Matrix(((0, 1, 0), (0, 0, 1), (1, 0, 0))), "PETG accent (crush slots) or TPU 95A", "mounting face (rear, -X) down"),
    "BUMPER_UPPER": (Matrix(((0, 1, 0), (0, 0, 1), (1, 0, 0))), "PETG accent (crush slots) or TPU 95A", "mounting face (rear, -X) down"),
    "KEEPER_L": (Matrix(((1, 0, 0), (0, -1, 0), (0, 0, -1))), "PETG", "web on the bed, lip up"),
    "KEEPER_R": (Matrix(((1, 0, 0), (0, 1, 0), (0, 0, 1))), "PETG", "flat"),
}
STANDING_CABIN = ("C2", "H1", "H2")   # RULE: roof curved along X (C2, H1) or roof rails (H2) -> the cabin prints standing on its tail-split face (brim)
STANDING_TAIL = ("H2",)               # RULE: spare wheel proud of the tail -> the tail prints standing on its split face
BB.PRINT_ORIENT = PRINT_ORIENT


def set_print_orient(cid):
    if cid in STANDING_TAIL:
        PRINT_ORIENT["TAIL"] = (Matrix(((0, -1, 0), (0, 0, 1), (-1, 0, 0))), "PETG", "standing on the tail-split face (X -40 plane; brim): the spare wheel prints as a wall")
    else:
        PRINT_ORIENT["TAIL"] = (Matrix(((0, 1, 0), (0, 0, 1), (1, 0, 0))), "PETG", "tail face down (tail-light slots on the bed; roof slope and spoiler print as walls)")
    if cid in STANDING_CABIN:
        PRINT_ORIENT["CABIN"] = (Matrix(((0, 1, 0), (0, 0, 1), (1, 0, 0))), "PETG", "standing on the tail-split face (X -40 plane; 8 mm brim): roof curved along X; louvres become vertical slots")
    else:
        PRINT_ORIENT["CABIN"] = (Matrix(((1, 0, 0), (0, -1, 0), (0, 0, -1))), "PETG", "roof down (flat roof or rails on the bed; pillars lean <= 15 deg; louvre lips 45 deg; web bridges 24 mm)")


def export_geometry_json(parts, m, outdir):
    g = {}
    for nm, o in parts.items():
        o.data.calc_loop_triangles()
        V = np.array([tuple(v.co) for v in o.data.vertices], float)
        T = np.array([tuple(t.vertices) for t in o.data.loop_triangles], int)
        g[nm] = dict(vertices=m.to_V(V).round(4).tolist(), triangles=T.tolist(), kind="mount" if "KEEPER" in nm else "shell")
    with open(os.path.join(outdir, "geometry_vehicle_mm.json"), "w") as f:
        json.dump(g, f)


# ----------------------------------------------------------------------------------------------------------------------- camera-view metrics
def camera_view_metrics(m, D, parts, fam):
    """Angular position of every body sample in the camera frame (120 x 80 view): hood-band intrusion at the bottom edge (deg of the 80),
    margins to the top and side edges, points inside the view."""
    import bodywork_checks as K
    rng = np.random.default_rng(3)
    S_all = []
    for nm, o in parts.items():
        V, T, Ss = K.part_cloud(o, 1.5, rng); S_all.append(Ss)
    S_all = np.vstack(S_all)
    apex = np.array(D["lens_apex_B"]); ax = np.array(D["camera_axis_B"])
    up0 = np.array([0, 0, 1.0]); right = np.cross(ax, up0); right /= np.linalg.norm(right); up = np.cross(right, ax)
    q = S_all - apex; al = q @ ax; rr = q @ right; uu = q @ up
    ah = al > 0.5
    hdeg = np.degrees(np.arctan2(rr[ah], al[ah])); vdeg = np.degrees(np.arctan2(uu[ah], al[ah]))
    inside = (np.abs(hdeg) < 60.0) & (np.abs(vdeg) < 40.0)
    out = dict(points_ahead=int(ah.sum()), points_inside_view=int(inside.sum()))
    if inside.any():
        vin = vdeg[inside]; hin = hdeg[inside]
        band = vin + 40.0
        out["hood_band_deg_of_80"] = round(float(band.max()), 2)
        out["hood_band_h_range_deg"] = [round(float(hin.min()), 1), round(float(hin.max()), 1)]
        out["hood_band_fraction_of_image_height"] = round(float(band.max()) / 80.0, 3)
        top_in = vin > 0
        out["top_half_intrusions"] = int(top_in.sum())
    else:
        out["hood_band_deg_of_80"] = 0.0
    # margins outside the view (deg): top edge, side edges, bottom edge (C only meaningful)
    notin = ~inside
    if notin.any():
        hv = hdeg[notin]; vv = vdeg[notin]
        top = vv[vv > 0]; out["top_edge_margin_deg"] = round(float((top - 40.0).min()), 2) if len(top) else None
        sides = np.abs(hv[(np.abs(vv) < 40.0)]); out["side_edge_margin_deg"] = round(float((sides - 60.0).min()), 2) if len(sides) else None
        bot = vv[(vv < 0) & (np.abs(hv) < 60.0)]; out["bottom_edge_margin_deg"] = round(float((-bot - 40.0).min()), 2) if len(bot) else None
    out["note"] = ("Family H: the hood band is by design; the brief allows ~10 deg of the 80. Family C: every margin should be >= 5 deg. "
                   "Angles from the barrel-front apex along the modelled axis (pitch %.1f deg)." % D["camera_pitch_deg"])
    log("camera view:", out)
    return out


# ----------------------------------------------------------------------------------------------------------------------- renders
def studio():
    sc = bpy.context.scene
    if "Studio_table" in bpy.data.objects:
        bpy.data.objects["Studio_table"].hide_render = True
    bpy.ops.mesh.primitive_plane_add(size=40.0, location=(0.1, 0, -0.0005))
    fl = bpy.context.active_object; fl.name = "BW_floor"
    mt = bpy.data.materials.new("BW_floor"); mt.use_nodes = True
    b = mt.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (0.62, 0.63, 0.66, 1); b.inputs["Roughness"].default_value = 0.35
    fl.data.materials.append(mt)
    w = sc.world or bpy.data.worlds.new("W"); sc.world = w; w.use_nodes = True
    nt = w.node_tree
    for n in list(nt.nodes):
        if n.type not in ("OUTPUT_WORLD",):
            nt.nodes.remove(n)
    out = [n for n in nt.nodes if n.type == "OUTPUT_WORLD"][0]
    bg = nt.nodes.new("ShaderNodeBackground"); bg.inputs[0].default_value = (0.86, 0.88, 0.92, 1); bg.inputs[1].default_value = 0.45
    nt.links.new(bg.outputs[0], out.inputs[0])
    for nm, pw in (("Key_softbox", 30.0), ("Fill_softbox", 12.0), ("Rim_strip", 15.0)):
        if nm in bpy.data.objects:
            bpy.data.objects[nm].data.energy = pw
    sc.view_settings.view_transform = "Filmic" if "Filmic" in [i.identifier for i in sc.view_settings.bl_rna.properties["view_transform"].enum_items] else sc.view_settings.view_transform
    sc.view_settings.exposure = -1.0
    return fl


def renders(m, D, K_, parts, placed, outdir, which="all", tag="fable"):
    import bodywork_checks as K
    rd = os.path.join(outdir, "renders"); os.makedirs(rd, exist_ok=True)
    body = K._mat("BW_body", K_["colour"], 0.38)
    accent = K._mat("BW_accent", K_["accent"], 0.72)
    keep = K._mat("BW_keeper", (0.5, 0.5, 0.52), 0.5)
    for nm, o in placed.items():
        o.data.materials.clear()
        o.data.materials.append(accent if (nm.startswith("BUMPER") or nm.startswith("KEEPER")) else body)
        o.hide_render = False
    studio()
    S_ = 0.001
    cid = K_["id"]
    centre = Vector((0.105, 0.0, 0.095))
    out = {}
    def want(k):
        return which == "all" or k in which.split(",")
    def nm_(view):
        return os.path.join(rd, f"{tag}_{cid}_{view}.png")
    if want("front34"):
        cam = K._cam("BW_cam_f34", (0.66, 0.50, 0.33), centre, lens=50)
        K._render(nm_("front34"), cam, P); out["front34"] = f"renders/{tag}_{cid}_front34.png"
    if want("side"):
        cam = K._cam("BW_cam_side", (0.105, 1.3, 0.085), (0.105, 0.0, 0.085), ortho=0.40)
        K._render(nm_("side"), cam, P); out["side"] = f"renders/{tag}_{cid}_side.png"
    if want("rear34"):
        cam = K._cam("BW_cam_r34", (-0.46, -0.52, 0.33), centre, lens=50)
        K._render(nm_("rear34"), cam, P); out["rear34"] = f"renders/{tag}_{cid}_rear34.png"
    if want("front"):
        cam = K._cam("BW_cam_front", (1.3, 0.0, 0.10), (0.0, 0.0, 0.10), ortho=0.30)
        K._render(nm_("front"), cam, P); out["front"] = f"renders/{tag}_{cid}_front.png"
    if want("rear"):
        cam = K._cam("BW_cam_rear", (-1.3, 0.0, 0.10), (0.0, 0.0, 0.10), ortho=0.30)
        K._render(nm_("rear"), cam, P); out["rear"] = f"renders/{tag}_{cid}_rear.png"
    if want("pov"):
        apex = Vector(m.to_V(np.array([D["lens_apex_B"]]))[0]) * S_
        axv = m.B2V.to_3x3() @ Vector(D["camera_axis_B"])
        for vtag, (fh, fv) in (("pov", (P.FOV_H_DEG, P.FOV_V_DEG)), ("pov_margin", (P.FOV_H_DEG + 2 * P.FOV_MARGIN_DEG, P.FOV_V_DEG + 2 * P.FOV_MARGIN_DEG))):
            cd = bpy.data.cameras.new("BW_" + vtag); cam = bpy.data.objects.new("BW_" + vtag, cd)
            bpy.context.scene.collection.objects.link(cam)
            fwd = axv.normalized(); rgt = fwd.cross(Vector((0, 0, 1))).normalized(); upv = rgt.cross(fwd).normalized()
            o_ = apex + fwd * 0.0002
            cam.matrix_world = Matrix(((rgt.x, upv.x, -fwd.x, o_.x), (rgt.y, upv.y, -fwd.y, o_.y), (rgt.z, upv.z, -fwd.z, o_.z), (0, 0, 0, 1)))
            cd.sensor_fit = "HORIZONTAL"; cd.angle_x = math.radians(fh); cd.clip_start = 0.001
            aspect = math.tan(math.radians(fh / 2)) / math.tan(math.radians(fv / 2))
            hpx = 1400; vpx = int(round(hpx / aspect))
            K._render(nm_(vtag), cam, P, w=hpx, h=vpx, samples=32); out[vtag] = f"renders/{tag}_{cid}_{vtag}.png"
    if want("exploded"):
        offs = {"TAIL": (-0.06, 0, 0.06), "CABIN": (0, 0, 0.08), "NOSE": (0.05, 0, 0.08), "FACE": (0.10, 0, 0.08), "BUMPER_LOWER": (0.14, 0, 0.08), "BUMPER_UPPER": (0.14, 0, 0.08), "KEEPER_L": (0, 0, -0.035), "KEEPER_R": (0, 0, -0.035)}
        saved = {nm: o.matrix_world.copy() for nm, o in placed.items()}
        for nm, o in placed.items():
            o.matrix_world = Matrix.Translation(Vector(offs[nm])) @ o.matrix_world
        cam = K._cam("BW_cam_expl", (0.66, 0.56, 0.46), (0.11, 0.0, 0.13), lens=42)
        K._render(nm_("exploded"), cam, P); out["exploded"] = f"renders/{tag}_{cid}_exploded.png"
        for nm, o in placed.items():
            o.matrix_world = saved[nm]
    if want("section"):
        cam2 = K._cam("BW_cam_secy", (0.105, -0.6, 0.09), (0.105, 0.0, 0.09), ortho=0.38)
        cam2.data.clip_start = 0.6 - 0.0005
        K._render(nm_("section_y0"), cam2, P); out["section_y0"] = f"renders/{tag}_{cid}_section_y0.png"
    return out


# ----------------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concept", default="C1", choices=list(CC.CONCEPTS))
    ap.add_argument("--variant", default="astra", choices=list(BB.VARIANT_BLEND))
    ap.add_argument("--checks", default="smoke", choices=("none", "smoke", "full"))
    ap.add_argument("--renders", default="all")
    ap.add_argument("--redressed", action="store_true")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = ap.parse_args(argv)
    t0 = time.time()
    K_ = CC.CONCEPTS[a.concept]
    set_print_orient(a.concept)
    blend = os.path.join(ROOT, BB.VARIANT_BLEND[a.variant])
    if os.path.abspath(bpy.data.filepath) != os.path.abspath(blend):
        bpy.ops.wm.open_mainfile(filepath=blend)
    base = os.path.join(HERE, a.concept)
    outdir = base if a.variant == "astra" else os.path.join(base, "variant_" + a.variant)
    os.makedirs(outdir, exist_ok=True)
    log(f"car_look_v1 {a.concept} variant {a.variant}: loaded {blend}")
    m = BB.Model(P.SURFACE_SAMPLE_MM)
    BB._MODEL = m
    D = BB.derive_keepouts(m)
    D["strict_motion"] = strict_motion(m, D)
    G = BB.design(D)
    CC.X_FACE = round(D["lens_front_x"] + P.FRONT_WALL_AHEAD_OF_LENS, 1)      # DERIVED: the face follows the modelled lens (astra 166.4; fable 162.6)
    log("X_FACE derived:", CC.X_FACE)
    log("design (styled inner numbers):", json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in G.items()}))
    col = bpy.data.collections.new("BODYWORK_B_mm")
    bpy.context.scene.collection.children.link(col)
    parts, notes = build_parts(K_, D, G, col, m)
    for o in parts.values():
        o.hide_render = True; o.hide_viewport = True
    stl_info = BB.export_stls(parts, outdir, m)
    colcar = bpy.data.collections.new("BODYWORK_on_car")
    bpy.context.scene.collection.children.link(colcar)
    placed = BB.place_on_car(parts, m, colcar)
    BB.export_assembly(placed, outdir)
    export_geometry_json(parts, m, outdir)
    result = dict(concept=a.concept, family=K_["family"], concept_name=K_["name"], variant=a.variant, profile="carlook", blend=BB.VARIANT_BLEND[a.variant], derived=D,
                  design={k: (round(v, 3) if isinstance(v, float) else v) for k, v in G.items()}, notes=notes, parts=stl_info,
                  params={k: getattr(P, k) for k in dir(P) if k.isupper()})
    result["camera_view"] = camera_view_metrics(m, D, parts, K_["family"])
    with open(os.path.join(outdir, "checks.json"), "w") as f:
        json.dump(result, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(outdir, "bodywork.blend"), copy=True)
    if a.checks != "none":
        import bodywork_checks as K
        K.SMOKE = (a.checks == "smoke")
        result["checks"] = K.run_all(m, D, G, parts, placed, outdir, P)
        result["checks"]["mode"] = a.checks
        if a.redressed:
            import build_styled_extras as X
            body = {}
            rng = np.random.default_rng(11)
            for nm, o in parts.items():
                V, T, S_ = K.part_cloud(o, P.SURFACE_SAMPLE_MM, rng)
                body[nm] = dict(V=V, T=T, S=S_, bvh=K.bvh_of(o))
            routes = X.redressed_routes(m, D, G)
            result["checks"]["impactor_sets"]["redressed_routes_bumpers_crushed"] = X.redressed_sweep(m, D, G, P, parts, body, routes)
        with open(os.path.join(outdir, "checks.json"), "w") as f:
            json.dump(result, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    if a.renders != "none":
        result["renders"] = renders(m, D, K_, parts, placed, outdir, which=a.renders)
    result["build_log"] = BB.LOG
    result["csg_failures"] = C.FAILED
    result["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(outdir, "checks.json"), "w") as f:
        json.dump(result, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(outdir, "bodywork.blend"), copy=True)
    log(f"done in {time.time()-t0:.0f} s -> {outdir}")


if __name__ == "__main__":
    main()
