"""PiRacer protective bodywork, STYLED pass (Fable, 2026-11-04). Headless Blender 5.2, CPU.
Usage (from the workspace root):
  ./run_blender.sh out_bodywork/styled_v1/build_styled.py -- --variant astra|fable|roll4 [--no-render] [--no-checks] [--renders a,b] [--concepts]
Same protection logic and harness as ../build_bodywork.py (merged profile); the hull is a lofted shell (styled_geom.py): 45-deg chamfer
rails, smooth hood ramp, louvred flanks with lips, honeycomb roof, flush face sleeve, hidden bar screws. Every constant below is tagged.
Outputs go to out_bodywork/styled_v1/ (astra) or styled_v1/variant_<v>/.
"""
import sys, os, json, math, argparse, time
HERE = os.path.dirname(os.path.abspath(__file__))
UP = os.path.dirname(HERE)
for p in (HERE, UP):
    if p not in sys.path:
        sys.path.insert(0, p)
import bpy
import numpy as np
from mathutils import Vector, Matrix
import bodywork_params as P
import bodywork_csg as C
import styled_geom as S
import build_bodywork as BB

ROOT = os.path.dirname(UP)
log = BB.log

# ---------------- styled profile: overrides on bodywork_params (tags as in bodywork_params.py) ---------------------------------------
P.PROFILE = "styled"
P.WALL = 1.6                 # RULE: cage flank panels (non-load-bearing, stiffened by the louvre lips every 11 mm)
P.WALL_NOSE = 2.4            # RULE (Astra MERGE_SPEC): nose side rails are loaded -> 2.4 continuous
P.FACE_WALL = 3.2            # RULE (REVIEW s.4): front wall / mouth lips
P.WALL_ROOF = 2.4            # RULE: roof (rollover) incl. hood
P.WALL_LOADED = 2.4          # RULE: rear wall, flange, bosses
P.CHAMFER_T = 2.4            # RULE: the 45-deg roof-edge chamfer band is a 2.4 mm rail (loaded in a rollover on an edge)
P.CHAMFER = 5.0              # RULE: width of the 45-deg chamfers (roof edges, rear end, front end): printable roof-down / face-down
P.NOSE_WALL_GAP = 3.8        # RULE: 2.0 (merged) + sleeve 2.0 + slip 0.2 - 0.4: the tongue under the flush face sleeve keeps 2.0 to the upright
P.NOSE_ROOF_CLEAR = 6.8      # RULE: same logic on the roof (tongue roof inner stays >= 5 above the upright top)
P.FACE_SPLIT_BACK = 10.0     # RULE (REVIEW s.4)
P.FACE_SLEEVE_L = 10.0       # RULE
P.SLEEVE_T = 2.0             # RULE: face sleeve thickness (flush with the nose skin)
P.TONGUE_T = 1.6             # RULE: tongue wall under the sleeve / inside the cage
P.FACE_SCREW_Z = 19.0        # RULE: face thumb screws through the sleeve sides, below the upright's bottom (30.5)
P.LOUVRE_H = 8.0             # RULE: face opening of a louvre (<= 9: a 40 mm sphere intrudes 0.4 mm, a 15 mm edge cannot enter)
P.LOUVRE_PITCH = 10.5        # RULE: row pitch (2.5 mm slat between openings, each with a 1.4 mm lip = a stringer)
P.LOUVRE_RAKE = 1.0          # RULE: slot floor/ceiling drop per mm outward (45 deg): rain/grit shed, 2.5 mm of horizontal line of sight left
P.LOUVRE_PROUD = 2.0         # RULE: lip stands this far proud of the skin
P.LOUVRE_LIP_T = 2.0         # RULE: lip thickness measured vertically (1.4 perpendicular to the 45-deg lip: >= 1.2 min feature)
P.LOUVRE_Z0 = 11.0           # RULE (B): first row floor at the outer face; raised per variant to MID_BOTTOM_Z + 3 (see strict_motion)
P.LOUVRE_ROWS = 5            # RULE: rows 11..19, 21.5..29.5, 32..40, 42.5..50.5, 53..61 (ceiling at the inner face 62.6 < chamfer start 65)
P.HEX_A = 9.0                # RULE: honeycomb cell across flats (<= 9 rule; sphere intrudes 0.7 mm)
P.HEX_WEB = 2.2              # RULE: web between cells (loaded roof; 2.4 thick x 2.2 wide, a 2-D truss)
P.ROOF_VENT_HALF_W = 47.5    # RULE: honeycomb half width (flat roof inner is +-50.75 - inner chamfer)
P.STEERING_LOCK_DEG = 35.0   # RULE (strict screen, Astra PROTOCOL): was 25 GUESS
P.WHEEL_BUMP = 15.0          # GUESS: union of mine (+15) and Astra's (+12)
P.WHEEL_DROOP = 10.0         # GUESS: union of -10 and -8
P.TYRE_WIDEN = 3.2           # RULE (strict screen): model tyres 20.6 wide, Astra screens 27: +3.2 per side
P.WHEEL_ARCH_MARGIN = 5.0    # RULE: >= 5 mm to the swept tyre (was 3)
P.SHOCK_CLEAR = 16.0         # RULE: wall lower edge above the static shock/tower top: Astra's screen inflates the shock AABB by the full bump
                             #       (+12) and 3 mm laterally and needs gap > 0: 15 (my bump) + 1
P.PUPIL_BACK = 0.5           # RULE: the mouth cone starts 0.5 mm behind the barrel-front apex: half way to Astra's nominal origin (1 mm back).
                             #       1.0 made the mouth 30 mm tall and the front-down-20 sphere 4.6 < 5; every 1 mm back costs ~1.3 mm of sphere margin
P.BUMPER_PROUD = 15.0        # RULE: bars 15 ahead of the face (merged 12): the crushed bar (10 proud) keeps the oblique spheres off the lips
P.BUMPER_CHAMFER = 2.0       # RULE: bar edge chamfers
P.BUMPER_END_CHAMFER = 4.0   # RULE: bar end chamfers (plan)
P.TIE_SLOT = (3.2, 1.6)      # RULE: cable-tie anchor slots (width x height) through the wall foot
P.KEEPER_SCREW = "M3 x 14 nylon thumb screw (tool-free); M3 x 10 nylon thumb screw for the face; steel M3 x 8 for the bars and the tongue"
P.RENDER_SAMPLES = 64
P.RENDER_RES = (1400, 1000)


# ----------------------------------------------------------------------------------------------------------------------- strict motion
def strict_motion(m, D):
    """Widen the tyres by TYRE_WIDEN per side (both ways) and recompute the swept envelope (35 deg lock, +15/-10) in B; raise the wall
    lower edges above the shock/tower AABB top + SHOCK_CLEAR. Returns a dict of DERIVED values and sets P.MID_BOTTOM_Z / NOSE_BOTTOM_Z."""
    env = []
    for side in ("FL", "FR"):
        T0 = m.objs[f"Tyre_{side}_rubber"]["V"]
        yc = T0[:, 1].mean()
        T = np.vstack([T0, T0 + np.array([0, P.TYRE_WIDEN * np.sign(yc), 0]), T0 - np.array([0, P.TYRE_WIDEN * np.sign(yc), 0])])
        hub = m.objs["Hub_carrier_front_L" if side == "FL" else "Hub_carrier_front_R"]["V"].mean(0)
        for a in np.linspace(-P.STEERING_LOCK_DEG, P.STEERING_LOCK_DEG, 15):
            ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
            R = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
            Tr = (T - hub) @ R.T + hub
            for dz in (-P.WHEEL_DROOP, 0.0, P.WHEEL_BUMP):
                env.append(Tr + np.array([0, 0, dz]))
    for side in ("RL", "RR"):
        T0 = m.objs[f"Tyre_{side}_rubber"]["V"]
        yc = T0[:, 1].mean()
        T = np.vstack([T0, T0 + np.array([0, P.TYRE_WIDEN * np.sign(yc), 0]), T0 - np.array([0, P.TYRE_WIDEN * np.sign(yc), 0])])
        for dz in (-P.WHEEL_DROOP, 0.0, P.WHEEL_BUMP):
            env.append(T + np.array([0, 0, dz]))
    env = np.vstack(env)
    m.tyre_env = env                      # the checks use this envelope (strict; front steered + rear bump/droop)
    zone = env[np.abs(env[:, 1]) < D["plate_half_w"] + 12]
    out = dict(strict_lock_deg=P.STEERING_LOCK_DEG, strict_bump=P.WHEEL_BUMP, strict_droop=P.WHEEL_DROOP, tyre_widen_mm=P.TYRE_WIDEN,
               strict_tyre_top_inboard=float(zone[:, 2].max()) if len(zone) else None,
               strict_tyre_x_inboard=[float(zone[:, 0].min()), float(zone[:, 0].max())] if len(zone) else None)
    D["tyre_envelope_top_inboard_of_|y|<66"] = out["strict_tyre_top_inboard"]
    D["tyre_envelope_x_inboard"] = out["strict_tyre_x_inboard"]
    D["front_tyre_envelope_bb"] = [env.min(0).round(2).tolist(), env.max(0).round(2).tolist()]
    sh = m.cloud(names=("Shock_", "Tower_"))
    sh_mid = sh[(sh[:, 0] > P.TAPER_START_X - 15) & (sh[:, 0] < P.TAPER_END_X + 5)]
    top = float(sh_mid[:, 2].max()) if len(sh_mid) else float(sh[:, 2].max())
    out["shock_tower_top_mid"] = top
    P.MID_BOTTOM_Z = max(-2.7, top + P.SHOCK_CLEAR)       # RULE (B): mid-section wall lower edge
    P.LOUVRE_Z0 = max(11.0, P.MID_BOTTOM_Z + 3.0)         # RULE (B): >= 3 mm of skirt under the first louvre row (raised again above the arch in main)
    P.NOSE_BOTTOM_Z = max(4.0, P.MID_BOTTOM_Z)            # RULE (B): nose zone lower edge
    out["MID_BOTTOM_Z"] = P.MID_BOTTOM_Z; out["NOSE_BOTTOM_Z"] = P.NOSE_BOTTOM_Z
    log("strict motion:", out)
    return out


# ----------------------------------------------------------------------------------------------------------------------- shape functions
def shape_funcs(G):
    """Outer half width, outer roof z and side-wall thickness as functions of X (smooth: smoothstep over the taper and the hood ramp)."""
    W, Wn, Zc, Zn = G["W_out"], G["Wn_out"], G["Z_roof_out"], G["Z_nose_out"]
    x0, x1 = P.TAPER_START_X, P.TAPER_END_X
    r0, r1 = G["X_ramp0"], G["X_ramp1"]
    tw, tn = P.WALL, P.WALL_NOSE
    def w_out(x):
        return W + (Wn - W) * S.smoothstep((x - x0) / (x1 - x0))
    def z_out(x):
        return Zc + (Zn - Zc) * S.smoothstep((x - r0) / (r1 - r0))
    def t_side(x):
        return tw + (tn - tw) * S.smoothstep((x - x0) / (x1 - x0))
    def w_in(x):
        return w_out(x) - t_side(x)
    return w_out, z_out, t_side, w_in


def hull_solids(G, col):
    """outer shell solid and its void (lofts)."""
    w_out, z_out, t_side, w_in = shape_funcs(G)
    ch = P.CHAMFER
    outer = S.loft("outer", S.shell_stations(G["X_rear_out"], G["X_front_out"], ch, ch, w_out, z_out, lambda x: ch, -60.0), col)
    c_in = ch - 1.0
    void = S.loft("void", S.shell_stations(G["X_rear_in"], G["X_front_in"], c_in - 0.2, c_in - 0.2, w_in, lambda x: z_out(x) - P.WALL_ROOF,
                                           lambda x: c_in, -80.0), col)
    return outer, void


# ----------------------------------------------------------------------------------------------------------------------- parts
def build_parts(D, G, col, m):
    notes = {}; vent = {}; vent_throat = {}
    w_out, z_out, t_side, w_in = shape_funcs(G)
    tW, tL, tR = P.WALL, P.WALL_LOADED, P.WALL_ROOF
    outer, void = hull_solids(G, col)
    BB.dbg("outer", outer); BB.dbg("void", void)
    shell = C.difference(outer, void); shell.name = "hull"
    BB.dbg("shell", shell)
    # --- lower edges + wheel arches (strict envelope)
    W2 = G["W_out"] + 20
    cuts = [C.box(G["X_rear_out"] - 10, P.TAPER_START_X, -W2, W2, -100, G["Z_foot"], "cut_cage", col),
            C.box(P.TAPER_START_X, P.TAPER_END_X, -W2, W2, -100, P.MID_BOTTOM_Z, "cut_mid", col),
            C.box(P.TAPER_END_X, G["X_front_out"] + 30, -W2, W2, -100, P.NOSE_BOTTOM_Z, "cut_nose", col)]
    if G["need_arch"]:
        ax0, ax1 = G["arch_x"]
        for s in (1, -1):
            cuts.append(C.box(ax0 - 3, ax1 + 3, s * 44, s * W2, -100, G["arch_z"], "cut_arch", col))
        notes["wheel_arch"] = f"walls raised to Z {G['arch_z']:.1f} over X {ax0-3:.0f}..{ax1+3:.0f}, |Y|>44 (strict tyre envelope)"
    for cu in cuts:
        C.difference(shell, cu)
    BB.dbg("after bottom cuts", shell)
    # --- foot flanges (45-deg gussets onto the plate) along the cage zone
    yin = G["W"]; fl = []
    for s in (1, -1):
        poly = [(s * (yin - P.FLANGE_IN), G["Z_foot"]), (s * (yin + 0.6), G["Z_foot"]), (s * (yin + 0.6), G["Z_foot"] + tL + P.FLANGE_IN), (s * (yin - P.FLANGE_IN), G["Z_foot"] + tL)]
        if s < 0:
            poly = list(reversed(poly))
        fl.append(C.prism_yz(poly, G["X_rear_in"] - 0.5, D["plate_x"][1], "flange", col))
    C.union(shell, C.concat(fl, "flanges"))
    # --- keeper-screw bosses: outboard pads with 45-deg top and 45-deg fore/aft ends (read as cast-in pads)
    bosses = []; inserts = []
    for side, (x0, x1) in P.KEEPER_X.items():
        s = 1 if side == "L" else -1
        xc = (x0 + x1) / 2
        for xs in (xc - P.KEEPER_SCREW_PITCH / 2, xc + P.KEEPER_SCREW_PITCH / 2):
            yo = G["W_out"]
            poly = [(s * (yo - 0.6), -P.PLATE_T + 0.2), (s * (yo + P.BOSS_OUT), -P.PLATE_T + 0.2), (s * (yo + P.BOSS_OUT), P.BOSS_H - P.BOSS_OUT - 0.6), (s * (yo - 0.6), P.BOSS_H)]
            if s < 0:
                poly = list(reversed(poly))
            b = C.prism_yz(poly, xs - P.BOSS_W / 2 - 4, xs + P.BOSS_W / 2 + 4, "boss", col)
            # fore/aft 45-deg ends: keep the full width only within +-BOSS_W/2 at the outer face
            trap = [(xs - P.BOSS_W / 2 - 4, s * (yo - 1)), (xs + P.BOSS_W / 2 + 4, s * (yo - 1)), (xs + P.BOSS_W / 2, s * (yo + P.BOSS_OUT + 1)), (xs - P.BOSS_W / 2, s * (yo + P.BOSS_OUT + 1))]
            if s < 0:
                trap = list(reversed(trap))
            C.intersect(b, C.prism_xy(trap, -50, 50, "bosstrap", col))
            bosses.append(b)
            ys = s * (yo + P.BOSS_OUT / 2 + 0.3)
            inserts.append(C.cylinder(xs, ys, -P.PLATE_T - 1, -P.PLATE_T + 0.2 + P.M3_INSERT_DEPTH, P.M3_INSERT_HOLE + P.PRINT_HOLE_COMP, "ins", collection=col))
            notes.setdefault("keeper_screws_B", []).append([round(xs, 2), round(ys, 2)])
    C.union(shell, C.concat(bosses, "bosses"))
    C.difference_each(shell, inserts, "inserts")
    BB.dbg("after flanges/bosses", shell)
    # --- functional openings (as merged): right port window, rear port slots, rear foot arches, jumper slot, SD notch
    op = []
    sp = D["side_ports_bb"]; mg = P.PORT_WINDOW_MARGIN
    rj = m.objs["Pi_Ethernet_RJ45"]["bb"]; u3 = m.objs["Pi_USB3_stack"]["bb"]
    xbar = (u3[1][0] + rj[0][0]) / 2
    yw0, yw1 = -G["W_out"] - 4, -G["W"] + 1
    op.append(C.box(sp[0][0] - mg, xbar - 1.5, yw0, yw1, sp[0][2] - mg, sp[1][2] + mg, "win_usb", col))
    op.append(C.box(xbar + 1.5, sp[1][0] + mg, yw0, yw1, sp[0][2] - mg, sp[1][2] + mg, "win_rj45", col))
    notes["port_window_right"] = dict(x=[round(sp[0][0] - mg, 1), round(sp[1][0] + mg, 1)], z=[round(sp[0][2] - mg, 1), round(sp[1][2] + mg, 1)], bar_x=round(xbar, 1))
    rp = D["rear_ports_bb"]; z0 = rp[0][2] - mg; z1 = z0 + P.USB_C_SLOT_H
    xw0, xw1 = G["X_rear_out"] - 6, G["X_rear_in"] + 1
    for (ya, yb), nm in (((D["usb_c_y"][0] - mg, D["usb_c_y"][1] + mg), "usbc"), ((D["hdmi_y"][0] - mg, D["hdmi_y"][1] + mg), "hdmi"), ((D["audio_y"][0] - mg, D["audio_y"][1] + mg), "audio")):
        op.append(C.box(xw0, xw1, ya, yb, z0, z1, "slot_" + nm, col))
    notes["rear_slots"] = dict(z=[round(z0, 1), round(z1, 1)], usbc_y=[round(D["usb_c_y"][0] - mg, 1), round(D["usb_c_y"][1] + mg, 1)])
    for s_ in (1, -1):
        op.append(C.box(xw0, xw1, s_ * 28.0, s_ * 44.0, -5.0, G["Z_foot"] + 12.0, "arch_rear", col))
    vent["rear_cable_arches"] = 2 * 16.0 * 12.0
    jy0, jy1, jz0, jz1 = P.JUMPER_SLOT
    jz1 = min(jz1, G["Z_roof_in"] - P.CHAMFER - 2)
    op.append(C.box(xw0, xw1, jy0, jy1, jz0, jz1, "slot_jumpers", col))
    sx0, sx1, sh = P.SD_WINDOW
    op.append(C.box(sx0, sx1, G["W"] - P.FLANGE_IN - 1, G["W_out"] + 4, -10, G["Z_foot"] + sh, "win_sd", col))
    # cable-tie anchor slots (retention): pairs of vertical slots through the wall just above the flange, left strip x 3, right rear x 2, nose x 1 per side
    tw_, th_ = P.TIE_SLOT
    ties = [(1, -20.0), (1, 2.0), (1, 50.0), (-1, -20.0), (-1, -12.0)]
    for s_, xt in ties:
        for dx in (-4.0, 4.0):
            y0_, y1_ = (G["W"] - 2, G["W_out"] + 4) if s_ > 0 else (-G["W_out"] - 4, -G["W"] + 2)
            op.append(C.box(xt + dx - tw_ / 2, xt + dx + tw_ / 2, y0_, y1_, G["Z_foot"] + 3.0, G["Z_foot"] + 3.0 + th_ + 1.6, "tie", col))
    notes["cable_tie_slots"] = "5 pairs at the cage foot (B X -20, 2, 50 left; -20, -12 right), Z 3.3..6.5 through the wall and the flange gusset: 3.2 x 3.2 mm, 8 mm apart"
    C.difference_each(shell, op, "openings")
    BB.dbg("after functional openings", shell)
    # --- LOUVRES: rows on every flank, same Z everywhere; raked 45 deg; lips proud. Segments: cage (-22..94), nose (104..139)
    k = P.LOUVRE_RAKE; h = P.LOUVRE_H
    rows = [P.LOUVRE_Z0 + i * P.LOUVRE_PITCH for i in range(P.LOUVRE_ROWS)]
    segs = []   # (side, x0, x1, row indices)
    xcg0, xcg1 = G["X_rear_out"] + P.CHAMFER + 2.3, P.SPLIT_X - 6.0    # 2.3: the 4 mm lip stations never coincide with the 2.5 mm hull stations
    segs.append((1, xcg0, xcg1, list(range(P.LOUVRE_ROWS))))
    win_x0, win_x1 = sp[0][0] - mg - 4.0, sp[1][0] + mg + 4.0
    if win_x0 - xcg0 >= 10.0:
        segs.append((-1, xcg0, win_x0, [0, 1]))
    segs.append((-1, win_x1, xcg1, [0, 1]))
    segs.append((-1, xcg0, xcg1, list(range(2, P.LOUVRE_ROWS))))
    xn0, xn1 = P.SPLIT_X + 4.0, G["FACE_SPLIT"] - P.FACE_SLEEVE_L - 6.3
    for s_ in (1, -1):
        segs.append((s_, xn0, xn1, list(range(P.LOUVRE_ROWS))))
    cutters = []; lips = []
    for s_, x0_, x1_, ridx in segs:
        for i in ridx:
            z0_ = rows[i]
            # skip a row whose inner ceiling would cut the roof chamfer band anywhere on the segment
            zc_in = max(z_out(x) - P.WALL_ROOF - (P.CHAMFER - 1.0) for x in (x0_, x1_))
            if z0_ + h + t_side(x1_) * k > zc_in - 1.0:
                continue
            cutters.append(S.wall_loft(f"louvre_{'L' if s_>0 else 'R'}_{i}", x0_, x1_, s_, w_out, lambda yo, x=x0_: S.louvre_cutter(yo, t_side(x) + 0.0, z0_, h, k), col))
            lips.append(S.wall_loft(f"lip_{'L' if s_>0 else 'R'}_{i}", x0_, x1_, s_, w_out, lambda yo: S.louvre_awning(yo, z0_, h, k, P.LOUVRE_PROUD, P.LOUVRE_LIP_T, root=1.2), col))
            key = "louvre_cage" if x1_ <= P.SPLIT_X else "louvre_nose"
            key += "_intake" if z0_ + h <= 30.0 else "_exhaust"
            vent[key] = vent.get(key, 0) + (x1_ - x0_) * h
    C.difference_each(shell, cutters, "louvres")
    C.union(shell, C.concat(lips, "lips"))
    BB.dbg("after louvres", shell)
    # --- rear wall louvres (raked down-and-back): one full-width row between the port slots and the jumper slot, two rows beside it
    rl = []
    def rear_louvre(ya, yb, zz):
        # parallelogram in XZ: outer face at X_rear_out, drops backward
        xo = G["X_rear_out"]; xi = G["X_rear_in"]
        poly = [(xi - 3, zz + k * 3 + tL * k), (xo + 4, zz - 4 * k), (xo + 4, zz - 4 * k + h), (xi - 3, zz + k * 3 + tL * k + h)]
        return C.prism_xz(poly, ya, yb, "rlouvre", col)
    ylim = G["W"] - 6.0
    zr1 = z1 + 3.5
    if jz0 - zr1 >= h + 2:
        rl.append(rear_louvre(-ylim, ylim, zr1)); vent["rear_louvres_exhaust"] = vent.get("rear_louvres_exhaust", 0) + 2 * ylim * h
    for zz in (jz0 + 2.0, jz0 + 2.0 + P.LOUVRE_PITCH):
        if zz + h + tL * k < G["Z_roof_in"] - P.CHAMFER:
            rl.append(rear_louvre(-ylim, jy0 - 3.0, zz)); vent["rear_louvres_exhaust"] = vent.get("rear_louvres_exhaust", 0) + (jy0 - 3.0 + ylim) * h
            if ylim - (jy1 + 3.0) >= 10:
                rl.append(rear_louvre(jy1 + 3.0, ylim, zz)); vent["rear_louvres_exhaust"] = vent.get("rear_louvres_exhaust", 0) + (ylim - jy1 - 3.0) * h
    C.difference_each(shell, rl, "rear louvres")
    # --- roof honeycomb (exhaust): cage roof between the rear chamfer and the tongue-screw strip
    hx0, hx1 = G["X_rear_in"] + 5.0, P.SPLIT_X - 17.0
    cells, hex_area, ncell = S.honeycomb(hx0, hx1, -P.ROOF_VENT_HALF_W, P.ROOF_VENT_HALF_W, P.HEX_A, P.HEX_WEB, G["Z_roof_in"] - 2, G["Z_roof_out"] + 2, col)
    vent["roof_honeycomb_exhaust"] = hex_area; notes["honeycomb_cells"] = ncell
    C.difference(shell, C.concat(cells, "hexcells"))
    BB.dbg("after honeycomb", shell)
    # --- vent accounting: face area; throat = perpendicular opening of the raked louvres (x cos 45)
    vent["port_window_right"] = (sp[1][0] - sp[0][0] + 2 * mg - 3) * (sp[1][2] - sp[0][2] + 2 * mg)
    vent["rear_port_slots"] = (z1 - z0) * sum(b - a + 2 * mg for a, b in (D["usb_c_y"], D["hdmi_y"], D["audio_y"]))
    vent["jumper_slot"] = (jy1 - jy0) * (jz1 - jz0)
    vent["sd_window_left"] = (sx1 - sx0) * sh
    for kk, v in vent.items():
        vent_throat[kk] = v * (math.cos(math.atan(k)) if "louvre" in kk else 1.0)
    intake_keys = [kk for kk in vent if "intake" in kk or kk in ("port_window_right", "sd_window_left", "rear_cable_arches")]
    exhaust_keys = [kk for kk in vent if kk not in intake_keys]
    notes["vent_area_mm2"] = {kk: round(v) for kk, v in vent.items()}
    notes["vent_area_total_cm2"] = round(sum(vent.values()) / 100, 1)
    notes["vent_throat_total_cm2"] = round(sum(vent_throat.values()) / 100, 1)
    notes["vent_intake_cm2"] = round(sum(vent[kk] for kk in intake_keys) / 100, 1)
    notes["vent_exhaust_cm2"] = round(sum(vent[kk] for kk in exhaust_keys) / 100, 1)
    notes["vent_intake_throat_cm2"] = round(sum(vent_throat[kk] for kk in intake_keys) / 100, 1)
    notes["vent_exhaust_throat_cm2"] = round(sum(vent_throat[kk] for kk in exhaust_keys) / 100, 1)
    notes["louvre_rows_B_Z"] = [[z, z + h] for z in rows]
    # --- mouth: FOV + margin pyramid section at the outer face, from an origin PUPIL_BACK behind the barrel front; straight through the wall
    apex_ = np.array(D["lens_apex_B"]); ax_ = np.array(D["camera_axis_B"])
    apex_ = apex_ - P.PUPIL_BACK * ax_
    D["mouth_origin_B"] = apex_.round(3).tolist()
    up0_ = np.array([0, 0, 1.0]); right_ = np.cross(ax_, up0_); right_ /= np.linalg.norm(right_); up_ = np.cross(right_, ax_)
    th_ = math.tan(math.radians(P.FOV_H_DEG / 2 + P.FOV_MARGIN_DEG)); tv_ = math.tan(math.radians(P.FOV_V_DEG / 2 + P.FOV_MARGIN_DEG))
    mouth = []
    for sy_, sz_ in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        d_ = ax_ + sy_ * th_ * right_ + sz_ * tv_ * up_
        t_ = (G["X_front_out"] - apex_[0]) / d_[0]
        p_ = apex_ + t_ * d_
        mouth.append((float(p_[1]), float(p_[2])))
    notes["mouth_outer_face_YZ"] = [[round(a, 1), round(b, 1)] for a, b in mouth]
    notes["mouth_height_mm"] = round(max(b for a, b in mouth) - min(b for a, b in mouth), 1)
    notes["mouth_width_mm"] = round(max(a for a, b in mouth) - min(a for a, b in mouth), 1)
    C.difference(shell, C.prism_yz(mouth, G["X_front_in"] - 1.5, G["X_front_out"] + 1.5, "mouth", col))
    Dp = dict(D); Dp["lens_apex_B"] = apex_.tolist()
    pyr = BB.fov_pyramid(Dp)
    C.difference(shell, pyr, keep_tool=True)
    BB.dbg("after mouth/FOV", shell)
    # --- split cage / nose (bisect, capped) and the nose tongue into the cage
    cage = C.copy_obj(shell, "CAGE"); C.plane_split_x(cage, P.SPLIT_X, "below")
    nose = shell; nose.name = "NOSE"; C.plane_split_x(nose, P.SPLIT_X, "above")
    # the tongue ring: outer = hull inner face - SLIP, inner = that - TONGUE_T
    tongue = tongue_ring(G, col, "tongue", P.SPLIT_X - P.TONGUE_L, P.SPLIT_X + 0.2, P.MID_BOTTOM_Z + tW, tW + P.SLIP, tW + P.SLIP + P.TONGUE_T)
    jb = []; jh = []
    zt = G["Z_roof_in"] - P.SLIP     # tongue roof top
    for s in (1, -1):
        yj = s * 26.0
        wedge = [(P.SPLIT_X - 14, zt - P.TONGUE_T + 0.5), (P.SPLIT_X, zt - P.TONGUE_T + 0.5), (P.SPLIT_X - 14, zt - P.TONGUE_T - 6.0)]
        jb.append(C.prism_xz(wedge, yj - 4.5, yj + 4.5, "jboss", col))
        jh.append(C.cylinder(P.SPLIT_X - 10, yj, zt - P.TONGUE_T - 7, zt + 1, P.M3_INSERT_HOLE + P.PRINT_HOLE_COMP, "jins", collection=col))
        notes.setdefault("joint_screws_B", []).append([P.SPLIT_X - 10, yj])
    C.union(tongue, C.concat(jb, "jbosses"))
    C.difference_each(tongue, jh, "joint inserts")
    C.union(nose, tongue)
    for s in (1, -1):
        C.difference(cage, C.cylinder(P.SPLIT_X - 10, s * 26.0, G["Z_roof_in"] - 1, G["Z_roof_out"] + 2, P.M3_CLEAR + P.PRINT_HOLE_COMP, "jclear", collection=col))
        C.difference(cage, C.cylinder(P.SPLIT_X - 10, s * 26.0, G["Z_roof_out"] - 2.0, G["Z_roof_out"] + 2, P.M3_HEAD_D + P.PRINT_HOLE_COMP, "jcb", collection=col))
    BB.dbg("cage", cage); BB.dbg("nose (pre face)", nose)
    # --- FACE: front wall + 10 mm skin + flush sleeve over the nose's stepped-in tongue
    xs_ = G["FACE_SPLIT"]; xsl = xs_ - P.FACE_SLEEVE_L
    face = C.copy_obj(nose, "FACE"); C.plane_split_x(face, xs_, "above")
    C.plane_split_x(nose, xsl, "below")
    sleeve = tongue_ring(G, col, "sleeve", xsl, xs_ + 0.3, P.NOSE_BOTTOM_Z + 0.3, 0.02, P.SLEEVE_T)   # 0.02 inside the skin, 0.3 above the bottom edge: no coplanar seam faces
    C.union(face, sleeve)
    t2 = tongue_ring(G, col, "tongue2", xsl - 0.2, xs_, P.NOSE_BOTTOM_Z + 0.3, P.SLEEVE_T + P.SLIP, P.SLEEVE_T + P.SLIP + P.TONGUE_T)
    # face screw bosses on the tongue's inner side (below the upright's bottom), insert from the outside through the tongue wall
    jz = P.FACE_SCREW_Z; xf = xs_ - 5.0
    jb2 = []; jh2 = []; fh = []
    for s_ in (1, -1):
        yin_t = w_out(xf) - (P.SLEEVE_T + P.SLIP + P.TONGUE_T)       # tongue inner face
        yb0, yb1 = s_ * (yin_t - 7.0), s_ * (yin_t + 0.5)
        jb2.append(C.box(xsl + 0.5, xs_ - 0.5, min(yb0, yb1), max(yb0, yb1), jz - 4.5, jz + 4.5, "fboss", col))
        yo_t = w_out(xf) - (P.SLEEVE_T + P.SLIP)                     # tongue outer face
        jh2.append(C.cylinder(xf, jz, s_ * (yo_t + 1.0), s_ * (yo_t - P.M3_INSERT_DEPTH), P.M3_INSERT_HOLE + P.PRINT_HOLE_COMP, "fins", axis="y", collection=col))
        fh.append(C.cylinder(xf, jz, s_ * (w_out(xf) + 3.0), s_ * (yo_t - 0.5), P.M3_CLEAR + P.PRINT_HOLE_COMP, "fclr", axis="y", collection=col))
        notes.setdefault("face_screws_B", []).append([round(xf, 1), round(s_ * w_out(xf), 1), jz])
    C.union(t2, C.concat(jb2, "fbosses"))
    C.difference_each(t2, jh2, "face inserts")
    C.union(nose, t2)
    C.difference_each(face, fh, "face clearance")
    notes["face_split_x"] = round(xs_, 2); notes["face_sleeve_from_x"] = round(xsl, 2)
    # --- bumper bars (chin + brow), screwed from BEHIND the face wall: inserts in the bars, clearance holes in the face
    apex = np.array(D["lens_apex_B"]); ax = np.array(D["camera_axis_B"])
    xb0, xb1 = G["X_front_out"], G["X_front_out"] + P.BUMPER_PROUD
    def cone_z_at(x, which):
        tvv = math.tan(math.radians(P.FOV_V_DEG / 2 + P.FOV_MARGIN_DEG))
        up0 = np.array([0, 0, 1.0]); right = np.cross(ax, up0); right /= np.linalg.norm(right); up = np.cross(right, ax)
        d = (ax + which * tvv * up); t = (x - apex_[0]) / d[0]
        return apex_[2] + t * d[2]
    z_low_top = cone_z_at(xb0, -1) - 0.5             # chin: full height at the face, top sloped by the FOV cone (cut below) to the tip
    z_low_tip = cone_z_at(xb1, -1) - 0.5
    z_up_bot = cone_z_at(xb1, +1) + 0.5
    wb = G["Wn_out"] - P.CHAMFER - 0.5                # bar half length: inside the face's front chamfers
    bars = {}
    lower = C.box(xb0 - 0.5, xb1, -wb, wb, P.NOSE_BOTTOM_Z, z_low_top, "BUMPER_LOWER", col)
    notes["bumper_lower_tip_z"] = round(z_low_tip, 1)
    z_up_top = G["Z_nose_out"] - P.CHAMFER - 0.5      # brow top: under the hood's front chamfer
    upper = C.box(xb0 - 0.5, xb1, -wb, wb, z_up_bot, z_up_top, "BUMPER_UPPER", col)
    lower.name = "BUMPER_LOWER"; upper.name = "BUMPER_UPPER"
    notes["bumper_lower_z"] = [round(P.NOSE_BOTTOM_Z, 1), round(z_low_top, 1)]
    notes["bumper_upper_z"] = [round(z_up_bot, 1), round(z_up_top, 1)]
    cb = P.BUMPER_CHAMFER; ce = P.BUMPER_END_CHAMFER
    for bar in (lower, upper):
        (_, _), (_, _), (bz0, bz1) = C.bbox(bar)
        # edge chamfers: front edges (XZ) and end corners (XY)
        C.intersect(bar, C.prism_xz([(xb0 - 1, bz0), (xb1 - cb, bz0), (xb1, bz0 + cb), (xb1, bz1 - cb), (xb1 - cb, bz1), (xb0 - 1, bz1)], -wb - 1, wb + 1, "bchz", col))
        C.intersect(bar, C.prism_xy([(xb0 - 1, -wb), (xb1 - ce, -wb), (xb1, -wb + ce), (xb1, wb - ce), (xb1 - ce, wb), (xb0 - 1, wb)], bz0 - 1, bz1 + 1, "bchy", col))
        zc = (bz0 + bz1) / 2
        if bar is lower:
            zc = P.NOSE_BOTTOM_Z + 6.0                # chin screws/crush slots low, under the sloped top (cone at x + 6.5 is >= 24)
        if bar is upper:
            zc = min(zc, z_up_top - 4.5)              # screw head inside the nose, ahead of the upright (X > 155), below the roof inner
            notes["upper_bumper_screw_z"] = round(zc, 1)
        cs = [C.box(xb0 + 2.5, xb0 + 5.0, -wb - 1, wb + 1, zc - 3.6, zc - 1.6, "crush", col), C.box(xb0 + 6.5, xb0 + 9.0, -wb - 1, wb + 1, zc + 1.6, zc + 3.6, "crush", col)]
        C.difference_each(bar, cs, "crush slots")
        for ys in (-P.BUMPER_SCREW_Y, P.BUMPER_SCREW_Y):
            C.difference(bar, C.cylinder(ys, zc, xb0 - 2, xb0 + P.M3_INSERT_DEPTH, P.M3_INSERT_HOLE + P.PRINT_HOLE_COMP, "bins", axis="x", collection=col))
            C.difference(face, C.cylinder(ys, zc, G["X_front_in"] - 2, G["X_front_out"] + 2, P.M3_CLEAR + P.PRINT_HOLE_COMP, "bclr", axis="x", collection=col))
            notes.setdefault("bumper_screws_B", []).append([round(ys, 1), round(zc, 1)])
        bars[bar.name] = bar
    for bar in bars.values():
        C.difference(bar, pyr, keep_tool=True)
    bpy.data.objects.remove(pyr, do_unlink=True)
    # --- keepers (as merged; the L keeper carries the lip)
    keepers = {}
    for side, (x0, x1) in P.KEEPER_X.items():
        s = 1 if side == "L" else -1
        y_in = D["plate_half_w"] - P.FLANGE_IN
        ex0, ex1 = P.KEEPER_EXTEND.get(side, (x0, x1))
        kp = C.box(ex0, ex1, s * y_in, s * (y_in + P.KEEPER_W), -P.PLATE_T - P.SLIP - P.KEEPER_T, -P.PLATE_T - P.SLIP, "KEEPER_" + side, col)
        if side in P.KEEPER_LIP_SIDES:
            lip = C.box(ex0, ex1, s * (y_in + P.KEEPER_W - 3.0), s * (y_in + P.KEEPER_W), -P.PLATE_T - P.SLIP - P.KEEPER_T - P.KEEPER_LIP, -P.PLATE_T - P.SLIP - P.KEEPER_T + 0.5, "klip", col)
            C.union(kp, lip)
        for xs, ys in notes["keeper_screws_B"]:
            if x0 - 1 <= xs <= x1 + 1 and (ys > 0) == (s > 0):
                C.difference(kp, C.cylinder(xs, ys, -P.PLATE_T - P.SLIP - P.KEEPER_T - P.KEEPER_LIP - 1, -P.PLATE_T + 1, P.M3_CLEAR + P.PRINT_HOLE_COMP, "kh", collection=col))
        kp.name = "KEEPER_" + side
        keepers[kp.name] = kp
    parts = {"CAGE": cage, "NOSE": nose, "FACE": face, **bars, **keepers}
    for nm, o in parts.items():
        o.name = nm
        C.cleanup(o)
        man, bad = C.is_manifold(o)
        log(f"part {nm}: manifold={man} bad_edges={bad} vol={C.volume_mm3(o)/1000:.2f} cm3")
    return parts, notes


def tongue_ring(G, col, name, x0, x1, zmin, off_out, off_in):
    """Ring between the hull surfaces offset inward by off_out and off_in, X x0..x1, Z >= zmin (lofts, then clip)."""
    w_out, z_out, t_side, w_in = shape_funcs(G)
    ch = P.CHAMFER
    a = S.loft(name + "_o", S.shell_stations(x0 - 6, x1 + 6, 0, 0, lambda x: w_out(x) - off_out, lambda x: z_out(x) - off_out, lambda x: ch - 0.41 * off_out, -60.0), col)
    b = S.loft(name + "_i", S.shell_stations(x0 - 9, x1 + 9, 0, 0, lambda x: w_out(x) - off_in, lambda x: z_out(x) - off_in, lambda x: ch - 0.41 * off_in, -80.0), col)
    C.difference(a, b)
    C.intersect(a, C.box(x0, x1, -300, 300, zmin, 300, name + "_clip", col))
    return a


# ----------------------------------------------------------------------------------------------------------------------- print orientation
PRINT_ORIENT = {
    "CAGE": (Matrix(((1, 0, 0), (0, -1, 0), (0, 0, -1))), "PETG", "roof down (honeycomb on the bed; walls vertical; chamfers 45 deg; louvre lips 45 deg)"),
    "NOSE": (Matrix(((0, -1, 0), (0, 0, 1), (-1, 0, 0))), "PETG", "front (tongue end) down; taper walls lean <= 27 deg, hood ramp faces up"),
    "FACE": (Matrix(((0, -1, 0), (0, 0, 1), (-1, 0, 0))), "PETG (matte, accent colour)", "front face down (mouth on the bed; sleeve walls vertical)"),
    "BUMPER_LOWER": (Matrix(((0, 1, 0), (0, 0, 1), (1, 0, 0))), "PETG accent (crush slots) or TPU 95A", "mounting face (rear, -X) down"),
    "BUMPER_UPPER": (Matrix(((0, 1, 0), (0, 0, 1), (1, 0, 0))), "PETG accent (crush slots) or TPU 95A", "mounting face (rear, -X) down"),
    "KEEPER_L": (Matrix(((1, 0, 0), (0, -1, 0), (0, 0, -1))), "PETG", "web on the bed, lip up"),
    "KEEPER_R": (Matrix(((1, 0, 0), (0, 1, 0), (0, 0, 1))), "PETG", "flat"),
}
BB.PRINT_ORIENT = PRINT_ORIENT


# ----------------------------------------------------------------------------------------------------------------------- re-dressed cable routes
def redressed_routes(m, D, G):
    """Explicit re-dressed routes (B frame, mm; ESTIMATE) for the cables the model runs through the shell. Each: polyline + radius.
    Endpoints are the model's; the middle is dressed 11 mm inside the roof/rear wall and >= 6 mm inside the flanks."""
    W = G["W"]
    routes = {}
    pi = D["pi_pcb_bb"]; hat = D["stack_bb"]
    # CSI ribbon: out of the Pi CSI connector (model start), under the HAT to the left, fold down flat on the plate's left strip inside the
    # wall (centre y 44, z 0.6), forward to the plate's front edge, diagonal to the bracket centreline over the shelf, then the model's own
    # last leg (x >= 95) up to the camera FFC connector.
    rib = m.objs["CSI_white_16mm_ribbon"]["V"]
    near = rib[(rib[:, 0] < 10) & (np.abs(rib[:, 1]) < 36)]
    p0 = near[np.argmin(near[:, 2])] if len(near) else rib[np.argmin(rib[:, 2])]
    rib_front = rib[(rib[:, 0] >= 125.0) & (np.abs(rib[:, 1]) <= 15.0)]
    # vertices with the ribbon-plane normal: x = standing across the car, z = flat, y = on edge along the car
    poly = [(tuple(p0), "x"), ((p0[0], p0[1], 20.5), "z"), ((p0[0], 45.5, 20.5), "z"), ((p0[0], 46.5, 18.0), "y"), ((p0[0] + 2, 46.5, 10.0), "y"),
            ((54.0, 46.5, 10.0), "y"), ((80.0, 32.0, 14.0), "y"), ((110.0, 10.0, 30.0), "y")]
    if len(rib_front):
        order = np.argsort(rib_front[:, 0])
        poly += [(tuple(p), "y") for p in rib_front[order][::max(1, len(rib_front) // 8)]]
    routes["CSI_white_16mm_ribbon"] = dict(poly=[p for p, n in poly], normals=[n for p, n in poly], width=16.0, r=0.3,
                                           note="16 x 0.2 ribbon as a strip: flat under the HAT to the Pi's left edge, fold down, then ON EDGE along the left plate strip at y 46.5 (z 2..18) inside the wall, diagonal inboard over the bracket to the model's own centreline climb")
    # ESC lead (PWM0): up through the front-left plate slot, then ON EDGE along the strip at y 47, rearward, climb behind the stack to the HAT plug
    for nm in ("PWM0_ESC_lead_0", "PWM0_ESC_lead_1"):
        if nm in m.objs:
            V = m.objs[nm]["V"]
            a = V[np.argmax(V[:, 0])]; b = V[np.argmax(V[:, 2])]
            routes[nm] = dict(poly=[tuple(a), (a[0], 35.0, -6.0), (a[0], 35.0, 1.6), (a[0], 48.7, 2.5), (-12.0, 48.7, 2.5), (-14.0, 44.0, 18.0), tuple(b)], r=1.3,
                              note="flat lead ON EDGE along the strip outboard of the ribbon (y 48.7, z 1.3..3.8); the model lays it flat under the foot flange")
    # steering leads (PWM1): up through the plate's rear-right slot, forward through the rear foot arch, run behind the stack at X -19 (11 mm ahead of the rear wall)
    for nm in ("PWM1_steering_lead_0", "PWM1_steering_lead_1", "PWM1_steering_lead_2"):
        if nm in m.objs:
            V = m.objs[nm]["V"]
            top = V[np.argmax(V[:, 2])]; ent = V[np.argmin(V[:, 0])]
            routes[nm] = dict(poly=[tuple(ent), (ent[0], -36.0, 3.7), (-40.0, -36.0, 3.7), (-27.0, -36.0, 3.7), (-19.0, -33.5, 8.0), (-19.0, -33.5, 24.0), (-19.0, -10.0, 34.0), tuple(top)], r=1.3,
                              note="run behind the stack moved from X -33.5 (inside the rear wall) to -19; enters through the rear foot arch")
    # VIN pigtail: inboard of y 48 (over the HAT's left edge) instead of y 52.9
    for nm in ("VIN_pigtail_red", "VIN_pigtail_black"):
        if nm in m.objs:
            V = m.objs[nm]["V"]
            a = V[np.argmin(V[:, 0])]; b = V[np.argmax(V[:, 0])]
            routes[nm] = dict(poly=[tuple(a), (a[0], 47.0, 36.0), (b[0] - 6, 47.0, 36.0), tuple(b)], r=1.1, note="forward run at y 47, 3 mm above the HAT")
    return routes


def tube_cloud(poly, r, spacing=2.0, rng=None, normals=None, width=None):
    """Point cloud of a tube along the polyline; with normals + width, a strip (5 parallel tubes across the width)."""
    if normals is not None and width:
        P_ = np.array(poly, float); nv = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}
        out = []
        for off in np.linspace(-width / 2, width / 2, 5):
            q = []
            for k in range(len(P_)):
                t = (P_[min(k + 1, len(P_) - 1)] - P_[max(k - 1, 0)]); t /= max(1e-9, np.linalg.norm(t))
                w = np.cross(t, nv[normals[k]]); w /= max(1e-9, np.linalg.norm(w))
                q.append(P_[k] + off * w)
            out.append(tube_cloud(q, r, spacing))
        return np.vstack(out)
    pts = []
    P_ = np.array(poly, float)
    for a, b in zip(P_[:-1], P_[1:]):
        L = np.linalg.norm(b - a)
        if L < 1e-6:
            continue
        d = (b - a) / L
        tmp = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])
        u = np.cross(d, tmp); u /= np.linalg.norm(u); v = np.cross(d, u)
        n = max(2, int(L / spacing) + 1)
        for t in np.linspace(0, 1, n):
            c = a + t * (b - a)
            for ang in np.linspace(0, 2 * math.pi, 8, endpoint=False):
                pts.append(c + r * (math.cos(ang) * u + math.sin(ang) * v))
    return np.array(pts)


def redressed_sweep(m, D, G, P_, parts, body, routes, lblnames_extra=None):
    """A fourth sweep set: as modelled, but the routed cables above replaced by their re-dressed tubes (no point deletion)."""
    import bodywork_checks as K
    rng = np.random.default_rng(5)
    toV = m.to_V
    sub = {nm: tube_cloud(r["poly"], r["r"], normals=r.get("normals"), width=r.get("width")) for nm, r in routes.items()}
    car_parts = []; car_lbl = []; lblnames = []
    for name, d in m.objs.items():
        if d["cls"] in ("hard", "tyre", "tub", "fragile"):
            Sw = toV(sub[name]) if name in sub else d["Sw"]
            car_parts.append(Sw); car_lbl.append(np.full(len(Sw), len(lblnames))); lblnames.append(name)
    for nm, b in body.items():
        Sw = toV(b["S"]); car_parts.append(Sw); car_lbl.append(np.full(len(Sw), len(lblnames))); lblnames.append("BODY:" + nm)
    car = np.vstack(car_parts); car_lbl = np.concatenate(car_lbl)
    frag_names = []; frag_lbl = []; fragV = []
    for name, d in m.objs.items():
        if d["cls"] == "fragile":
            Sw = toV(sub[name]) if name in sub else d["Sw"]
            frag_names.append(name); frag_lbl.append(np.full(len(Sw), len(frag_names) - 1)); fragV.append(Sw)
    frag_lbl = np.concatenate(frag_lbl); fragV = np.vstack(fragV)
    cabV = np.vstack([toV(sub[name]) if name in sub else d["Sw"] for name, d in m.objs.items() if d["cls"] == "cable"])
    # crush the bars as in the pass criterion
    isbar = np.array([lblnames[l].startswith("BODY:BUMPER") for l in car_lbl])
    carB = np.vstack([m.to_B(car[isbar])])
    xf = G["X_front_out"]; proud = P_.BUMPER_PROUD
    xb = carB[:, 0]
    carB[:, 0] = xf + np.clip(xb - xf, 0, proud) * (proud - P_.DEFLECTION_BUMPER) / proud + np.minimum(xb - xf, 0)
    car_cr = car.copy(); car_cr[isbar] = toV(carB)
    res = K.sweep_set(m, D, G, P_, car_cr, car_lbl, fragV, frag_lbl, cabV, lblnames, frag_names, "redressed_routes_bumpers_crushed", crushed=True)
    # static clearance of each re-dressed tube to the body (B)
    clr = {}
    for nm, cl in sub.items():
        best = 1e9; part = None
        for pn, b in body.items():
            dist, p = K.min_dist_points_to_bvh(cl, b["bvh"], cap=6000, rng=rng)
            if dist < best:
                best, part = dist, pn
        clr[nm] = dict(min_mm=round(best, 2), part=part, note=routes[nm]["note"])
    res["route_clearance_to_body"] = clr
    res["routes_B"] = {nm: dict(poly=[[round(float(v), 1) for v in p] for p in r["poly"]], r=r["r"], note=r["note"]) for nm, r in routes.items()}
    # cable pass criterion (Astra's point): cable_raw - deflection >= 5 for every case
    cab_fail = [(s["kind"], s["dir"], s["cable_raw_mm"]) for s in res["sweeps"] if "cable_raw_mm" in s and s["cable_raw_mm"] - s["deflection"] < P_.CLEAR_FRONT_SIDE]
    res["summary"]["cable_rule_failed"] = len(cab_fail); res["summary"]["cable_rule_failed_dirs"] = cab_fail[:12]
    return res


# ----------------------------------------------------------------------------------------------------------------------- Astra-harness geometry
def export_geometry_json(parts, m, outdir):
    g = {}
    for nm, o in parts.items():
        o.data.calc_loop_triangles()
        V = np.array([tuple(v.co) for v in o.data.vertices], float)
        T = np.array([tuple(t.vertices) for t in o.data.loop_triangles], int)
        g[nm] = dict(vertices=m.to_V(V).round(4).tolist(), triangles=T.tolist(), kind="mount" if "KEEPER" in nm else "shell")
    with open(os.path.join(outdir, "geometry_vehicle_mm.json"), "w") as f:
        json.dump(g, f)
    log("geometry_vehicle_mm.json written for the Astra harness:", {k: len(v["triangles"]) for k, v in g.items()})


# ----------------------------------------------------------------------------------------------------------------------- renders
def studio():
    """Clean studio: light floor with a soft falloff, neutral world, the model's softboxes kept."""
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


def arrow(p0, p1, color, r=0.0012, name="arrow"):
    """3D arrow (metres, vehicle frame) for the airflow section."""
    import bmesh
    p0 = Vector(p0); p1 = Vector(p1); d = p1 - p0; L = d.length
    objs = []
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=max(1e-4, L - 4 * r), location=p0 + d * 0.5 * (L - 4 * r) / L, vertices=16)
    c = bpy.context.active_object; c.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); objs.append(c)
    bpy.ops.mesh.primitive_cone_add(radius1=2.2 * r, radius2=0, depth=4 * r, location=p1 - d * (2 * r) / L, vertices=16)
    k = bpy.context.active_object; k.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); objs.append(k)
    mt = bpy.data.materials.get("BW_arrow_" + color[0]) or bpy.data.materials.new("BW_arrow_" + color[0])
    mt.use_nodes = True; b = mt.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (*color[1], 1); b.inputs["Emission Color"].default_value = (*color[1], 1)
    try:
        b.inputs["Emission Strength"].default_value = 0.6
    except Exception:
        pass
    for o in objs:
        o.data.materials.append(mt); o.name = name
    return objs


def renders(m, D, G, parts, placed, outdir, checks=None, which="all"):
    import bodywork_checks as K
    rd = os.path.join(outdir, "renders"); os.makedirs(rd, exist_ok=True)
    sc = bpy.context.scene
    body = K._mat("BW_body", (0.42, 0.44, 0.48), 0.42)          # body colour: mid grey PETG
    accent = K._mat("BW_accent", (0.90, 0.30, 0.03), 0.5)       # accent: orange (face + bars = the sacrificial / replaceable set)
    face = K._mat("BW_face", (0.05, 0.05, 0.055), 0.75)         # matte black lips (the face) -- accent variant below
    for nm, o in placed.items():
        o.data.materials.clear()
        o.data.materials.append(accent if (nm.startswith("BUMPER") or nm == "FACE") else body)
        o.hide_render = False
    studio()
    S_ = 0.001
    centre = Vector((0.10, 0.0, 0.10))
    out = {}
    def want(k):
        return which == "all" or k in which.split(",")
    if want("hero"):
        cam = K._cam("BW_cam_hero", (0.56, 0.40, 0.30), centre, lens=55)
        K._render(os.path.join(rd, "hero_front34.png"), cam, P); out["hero"] = "renders/hero_front34.png"
    if want("front"):
        cam = K._cam("BW_cam_front", (1.3, 0.0, 0.12), (0.0, 0.0, 0.12), ortho=0.27)
        K._render(os.path.join(rd, "front_ortho.png"), cam, P); out["front"] = "renders/front_ortho.png"
    if want("rear"):
        cam = K._cam("BW_cam_rear", (-0.50, -0.42, 0.30), centre, lens=55)
        K._render(os.path.join(rd, "rear34_right.png"), cam, P); out["rear"] = "renders/rear34_right.png"
    if want("rearortho"):
        cam = K._cam("BW_cam_rearo", (-1.3, 0.0, 0.12), (0.0, 0.0, 0.12), ortho=0.27)
        K._render(os.path.join(rd, "rear_ortho.png"), cam, P); out["rearortho"] = "renders/rear_ortho.png"
    if want("top"):
        cam = K._cam("BW_cam_top", (0.11, 0.0, 1.3), (0.11, 0.0, 0.0), ortho=0.40)
        K._render(os.path.join(rd, "top_ortho.png"), cam, P); out["top"] = "renders/top_ortho.png"
    if want("side"):
        cam = K._cam("BW_cam_side", (0.11, 1.3, 0.09), (0.11, 0.0, 0.09), ortho=0.36)
        K._render(os.path.join(rd, "side_ortho_left.png"), cam, P); out["side"] = "renders/side_ortho_left.png"
    if want("pov"):
        apex = Vector(m.to_V(np.array([D["lens_apex_B"]]))[0]) * S_
        axv = m.B2V.to_3x3() @ Vector(D["camera_axis_B"])
        for tag, (fh, fv) in (("fov", (P.FOV_H_DEG, P.FOV_V_DEG)), ("fov_plus_margin", (P.FOV_H_DEG + 2 * P.FOV_MARGIN_DEG, P.FOV_V_DEG + 2 * P.FOV_MARGIN_DEG))):
            cd = bpy.data.cameras.new("BW_pov_" + tag); cam = bpy.data.objects.new("BW_pov_" + tag, cd)
            bpy.context.scene.collection.objects.link(cam)
            fwd = axv.normalized(); rgt = fwd.cross(Vector((0, 0, 1))).normalized(); upv = rgt.cross(fwd).normalized()
            o_ = apex + fwd * 0.0002
            cam.matrix_world = Matrix(((rgt.x, upv.x, -fwd.x, o_.x), (rgt.y, upv.y, -fwd.y, o_.y), (rgt.z, upv.z, -fwd.z, o_.z), (0, 0, 0, 1)))
            cd.sensor_fit = "HORIZONTAL"; cd.angle_x = math.radians(fh); cd.clip_start = 0.001
            aspect = math.tan(math.radians(fh / 2)) / math.tan(math.radians(fv / 2))
            hpx = 1200; vpx = int(round(hpx / aspect))
            K._render(os.path.join(rd, f"camera_pov_{tag}.png"), cam, P, w=hpx, h=vpx, samples=32)
            out["pov_" + tag] = f"renders/camera_pov_{tag}.png"
    if want("section"):
        # transverse section through the Pi cooler (vehicle x of the cooler centre), looking rearward: intake low, exhaust high
        cx = float(m.objs["Pi_cooler_base"]["Vw"][:, 0].mean()) * S_
        cam = K._cam("BW_cam_secx", (cx + 0.6, 0.0, 0.11), (cx, 0.0, 0.11), ortho=0.26)
        cam.data.clip_start = 0.6 - 0.0005
        zp = D["plate_top_vehicle_z"] * S_
        yw = (G["W_out"] + 2) * S_; yin = (G["W"] - 2) * S_
        rows = [z + P.LOUVRE_H / 2 for z in [P.LOUVRE_Z0 + i * P.LOUVRE_PITCH for i in range(P.LOUVRE_ROWS)]]
        blue = ("b", (0.1, 0.45, 1.0)); red = ("r", (1.0, 0.15, 0.1))
        xo = cx - 0.004
        for s in (1, -1):
            for zr in rows[:2]:
                z = zp + zr * S_
                arrow((xo, s * (yw + 0.028), z + 0.004), (xo, s * (yin - 0.006), z - 0.002), blue)
            for zr in rows[2:]:
                z = zp + zr * S_
                arrow((xo, s * (yin - 0.006), z + 0.002), (xo, s * (yw + 0.028), z - 0.004), red)
            arrow((xo, s * 0.050, zp + 0.012), (xo, s * 0.050, zp + 0.060), red)
            arrow((xo, s * 0.022, zp + 0.073), (xo, s * 0.022, zp + 0.100), red)
        arrow((xo, 0.046, zp + 0.016), (xo, 0.004, zp + 0.016), blue)
        arrow((xo, -0.040, zp + 0.016), (xo, 0.002, zp + 0.016), blue)
        K._render(os.path.join(rd, "section_x_cooler_airflow.png"), cam, P); out["section"] = "renders/section_x_cooler_airflow.png"
        for o in [o for o in bpy.data.objects if o.name.startswith("arrow")]:
            o.hide_render = True
        cam2 = K._cam("BW_cam_secy", (0.11, -0.6, 0.095), (0.11, 0.0, 0.095), ortho=0.34)
        cam2.data.clip_start = 0.6 - 0.0005
        K._render(os.path.join(rd, "section_y0_pi_camera.png"), cam2, P); out["section_y0"] = "renders/section_y0_pi_camera.png"
    if want("exploded"):
        offs = {"CAGE": (0, 0, 0.075), "NOSE": (0.05, 0, 0.075), "FACE": (0.095, 0, 0.075), "BUMPER_LOWER": (0.13, 0, 0.075), "BUMPER_UPPER": (0.13, 0, 0.075), "KEEPER_L": (0, 0, -0.035), "KEEPER_R": (0, 0, -0.035)}
        saved = {nm: o.matrix_world.copy() for nm, o in placed.items()}
        for nm, o in placed.items():
            o.matrix_world = Matrix.Translation(Vector(offs[nm])) @ o.matrix_world
        cam = K._cam("BW_cam_expl", (0.58, 0.46, 0.40), (0.13, 0.0, 0.12), lens=45)
        K._render(os.path.join(rd, "exploded.png"), cam, P); out["exploded"] = "renders/exploded.png"
        for nm, o in placed.items():
            o.matrix_world = saved[nm]
    if want("plates"):
        # print plates: print-oriented copies laid on two 180 x 180 plates (mm -> m), top ortho
        plate_mat = K._mat("BW_plate", (0.35, 0.36, 0.38), 0.6)
        layout = {"CAGE": (0, 8, 8), "KEEPER_L": (0, 150, 8), "KEEPER_R": (0, 150, 40),
                  "NOSE": (1, 6, 6), "FACE": (1, 104, 6), "BUMPER_LOWER": (1, 6, 110), "BUMPER_UPPER": (1, 70, 110)}
        made = []
        for pi_ in (0, 1):
            bpy.ops.mesh.primitive_cube_add(size=1, location=(0.6 + pi_ * 0.21 + 0.09, 0.5 + 0.09, -0.0015))
            pl = bpy.context.active_object; pl.scale = (0.18, 0.18, 0.003); pl.data.materials.append(plate_mat); made.append(pl)
        for nm, (pi_, px, py) in layout.items():
            o = parts[nm]
            c = C.copy_obj(o, nm + "_plate"); c.hide_viewport = False; c.hide_render = False
            R, mat, note = PRINT_ORIENT[nm]
            C.transform_mesh(c, R.to_4x4())
            (x0, x1), (y0, y1), (z0, z1) = C.bbox(c)
            C.transform_mesh(c, Matrix.Translation((-x0, -y0, -z0)))
            c.matrix_world = Matrix.Translation((0.6 + pi_ * 0.21 + px * S_, 0.5 + py * S_, 0)) @ Matrix.Scale(S_, 4)
            c.data.materials.clear(); c.data.materials.append(accent if (nm.startswith("BUMPER") or nm == "FACE") else body)
            for cc in list(c.users_collection):
                cc.objects.unlink(c)
            sc.collection.objects.link(c); made.append(c)
        cam = K._cam("BW_cam_plates", (0.6 + 0.195, 0.59, 1.0), (0.6 + 0.195, 0.59, 0.0), ortho=0.44)
        K._render(os.path.join(rd, "print_plates.png"), cam, P, w=1400, h=800); out["plates"] = "renders/print_plates.png"
        for o in made:
            o.hide_render = True
    if want("sweep") and checks:
        sw = checks.get("_sphere_worst", {})
        worst = min(sw.values(), key=lambda s: s["eff_mm"] - s["req"]) if sw else None
        for key, rec in (("worst", worst), ("front", sw.get("front"))):
            if rec is None:
                continue
            c = Vector(rec["centre_vehicle"]) * S_
            bpy.ops.mesh.primitive_uv_sphere_add(radius=P.SPHERE_D / 2 * S_, location=c, segments=48, ring_count=24)
            sp = bpy.context.active_object; sp.name = "IMPACTOR_sphere_" + key
            sp.data.materials.append(K._mat("BW_impactor", (0.85, 0.1, 0.1), 0.4, alpha=0.55))
            camloc = c + Vector((0.30, 0.30, 0.18)) if rec["dir"].startswith("front") else c + Vector((0.32, 0.25, 0.16))
            cam = K._cam("BW_cam_sweep_" + key, camloc, c, lens=60)
            K._render(os.path.join(rd, f"sweep_{key}_{rec['dir']}.png"), cam, P, w=1024, h=800)
            out["sweep_" + key] = f"renders/sweep_{key}_{rec['dir']}.png"
            sp.hide_render = True
    return out


# ----------------------------------------------------------------------------------------------------------------------- concept studies
def concepts(m, D, G, outdir):
    """Three silhouette studies (outer solids only, no openings) rendered small on the car."""
    import bodywork_checks as K
    rd = os.path.join(outdir, "renders"); os.makedirs(rd, exist_ok=True)
    col = bpy.data.collections.new("CONCEPTS"); bpy.context.scene.collection.children.link(col)
    body = K._mat("BW_body", (0.60, 0.62, 0.66), 0.42); accent = K._mat("BW_accent", (0.95, 0.38, 0.06), 0.5)
    studio()
    w_out, z_out, t_side, w_in = shape_funcs(G)
    variants = {
        "A_facet": dict(ch=5.0, ramp=(G["X_ramp0"], G["X_ramp1"]), note="45-deg chamfer rails, flat cage roof, S-ramp hood in the nose"),
        "B_soft": dict(ch=9.0, ramp=(G["X_ramp0"], G["X_ramp1"]), note="9 mm chamfers (reads as radii), same hood"),
        "C_wedge": dict(ch=5.0, ramp=(P.TAPER_START_X, G["X_ramp1"]), note="hood ramp starts at the taper start (one long wedge)"),
    }
    outs = {}
    for key, v in variants.items():
        r0, r1 = v["ramp"]
        zf = lambda x, r0=r0, r1=r1: G["Z_roof_out"] + (G["Z_nose_out"] - G["Z_roof_out"]) * S.smoothstep((x - r0) / (r1 - r0))
        o = S.loft("concept_" + key, S.shell_stations(G["X_rear_out"], G["X_front_out"], v["ch"], v["ch"], w_out, zf, lambda x: v["ch"], -60.0), col)
        C.difference(o, C.box(G["X_rear_out"] - 10, P.TAPER_START_X, -200, 200, -100, G["Z_foot"], "c1", col))
        C.difference(o, C.box(P.TAPER_START_X, G["X_front_out"] + 30, -200, 200, -100, P.MID_BOTTOM_Z, "c2", col))
        bar = C.box(G["X_front_out"], G["X_front_out"] + P.BUMPER_PROUD, -G["Wn"], G["Wn"], 5, 16, "cbar", col)
        bar2 = C.box(G["X_front_out"], G["X_front_out"] + P.BUMPER_PROUD, -G["Wn"], G["Wn"], 72, 92, "cbar2", col)
        placed = {}
        for nm, ob in (("shell", o), ("bar", bar), ("bar2", bar2)):
            c = C.copy_obj(ob, key + "_" + nm); c.hide_viewport = False; c.hide_render = False
            c.matrix_world = Matrix.Scale(0.001, 4) @ m.B2V
            c.data.materials.clear(); c.data.materials.append(body if nm == "shell" else accent)
            placed[nm] = c
            ob.hide_render = True; ob.hide_viewport = True
        cam = K._cam("BW_cam_concept_" + key, (0.56, 0.40, 0.30), Vector((0.10, 0.0, 0.10)), lens=55)
        K._render(os.path.join(rd, f"concept_{key}.png"), cam, P, w=700, h=500, samples=24)
        outs[key] = v["note"]
        for c in placed.values():
            c.hide_render = True
    with open(os.path.join(outdir, "concepts.json"), "w") as f:
        json.dump(outs, f, indent=1)
    return outs


# ----------------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="astra", choices=list(BB.VARIANT_BLEND))
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--no-checks", action="store_true")
    ap.add_argument("--renders", default="all")
    ap.add_argument("--concepts", action="store_true")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = ap.parse_args(argv)
    t0 = time.time()
    blend = os.path.join(ROOT, BB.VARIANT_BLEND[a.variant])
    if os.path.abspath(bpy.data.filepath) != os.path.abspath(blend):
        bpy.ops.wm.open_mainfile(filepath=blend)
    outdir = HERE if a.variant == "astra" else os.path.join(HERE, "variant_" + a.variant)
    os.makedirs(outdir, exist_ok=True)
    log(f"styled_v1 variant {a.variant}: loaded {blend}")
    m = BB.Model(P.SURFACE_SAMPLE_MM)
    BB._MODEL = m
    D = BB.derive_keepouts(m)
    D["strict_motion"] = strict_motion(m, D)
    G = BB.design(D)
    G["FACE_SPLIT"] = G["X_front_in"] - P.FACE_SPLIT_BACK
    if G["need_arch"]:
        P.LOUVRE_Z0 = max(P.LOUVRE_Z0, G["arch_z"] + 3.0)      # RULE (B): the first row stays above the wheel-arch cut (fable variant)
    log("design:", json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in G.items()}))
    col = bpy.data.collections.new("BODYWORK_B_mm")
    bpy.context.scene.collection.children.link(col)
    if a.concepts:
        outs = concepts(m, D, G, outdir)
        log("concepts:", outs)
        return
    parts, notes = build_parts(D, G, col, m)
    for o in parts.values():
        o.hide_render = True; o.hide_viewport = True
    stl_info = BB.export_stls(parts, outdir, m)
    colcar = bpy.data.collections.new("BODYWORK_on_car")
    bpy.context.scene.collection.children.link(colcar)
    placed = BB.place_on_car(parts, m, colcar)
    BB.export_assembly(placed, outdir)
    export_geometry_json(parts, m, outdir)
    result = dict(variant=a.variant, profile="styled", blend=BB.VARIANT_BLEND[a.variant], derived=D,
                  design={k: (round(v, 3) if isinstance(v, float) else v) for k, v in G.items()}, notes=notes, parts=stl_info,
                  params={k: getattr(P, k) for k in dir(P) if k.isupper()})
    with open(os.path.join(outdir, "checks.json"), "w") as f:      # partial save (geometry + notes) in case the checks are cut short
        json.dump(result, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(outdir, "bodywork.blend"), copy=True)
    if not a.no_checks:
        import bodywork_checks as K
        result["checks"] = K.run_all(m, D, G, parts, placed, outdir, P)
        # fourth set: re-dressed routes
        body = {}
        rng = np.random.default_rng(11)
        for nm, o in parts.items():
            V, T, S_ = K.part_cloud(o, P.SURFACE_SAMPLE_MM, rng)
            body[nm] = dict(V=V, T=T, S=S_, bvh=K.bvh_of(o))
        routes = redressed_routes(m, D, G)
        result["checks"]["impactor_sets"]["redressed_routes_bumpers_crushed"] = redressed_sweep(m, D, G, P, parts, body, routes)
        # optical reconciliation: margin of the body to the FOV cone from three origins (barrel front, nominal = PUPIL_BACK behind, glass centre)
        result["checks"]["fov_origins"] = fov_origins(m, D, G, parts, body)
        with open(os.path.join(outdir, "checks.json"), "w") as f:
            json.dump(result, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    if not a.no_render:
        result["renders"] = renders(m, D, G, parts, placed, outdir, result.get("checks"), which=a.renders)
    result["build_log"] = BB.LOG
    result["csg_failures"] = C.FAILED
    result["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(outdir, "checks.json"), "w") as f:
        json.dump(result, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(outdir, "bodywork.blend"), copy=True)
    log(f"done in {time.time()-t0:.0f} s -> {outdir}")


def fov_origins(m, D, G, parts, body):
    """Min angular margin of every body sample to the 120 x 80 view from several origins along the optical axis and lens heights."""
    S_all = np.vstack([b["S"] for b in body.values()])
    ax = np.array(D["camera_axis_B"]); up0 = np.array([0, 0, 1.0]); right = np.cross(ax, up0); right /= np.linalg.norm(right); up = np.cross(right, ax)
    apex = np.array(D["lens_apex_B"]); glass = m.objs["Camera_lens_glass"]["V"].mean(0)
    out = {}
    def margin(o, pitch_extra=0.0):
        cp, sp = math.cos(math.radians(pitch_extra)), math.sin(math.radians(pitch_extra))
        axp = ax * cp - up * sp; upp = np.cross(right, axp)
        q = S_all - o; al = q @ axp; rr = q @ right; uu = q @ upp; ah = al > 0.5
        hh = np.degrees(np.arctan2(np.abs(rr[ah]), al[ah])); vv = np.degrees(np.arctan2(np.abs(uu[ah]), al[ah]))
        mg = np.maximum(hh - P.FOV_H_DEG / 2, vv - P.FOV_V_DEG / 2)
        return round(float(mg.min()), 2)
    out["barrel_front_apex"] = margin(apex)
    out["mouth_origin_pupil_back_%.1f" % P.PUPIL_BACK] = margin(apex - P.PUPIL_BACK * ax)
    out["glass_centre"] = margin(glass)
    out["origin_1mm_back_astra_nominal"] = margin(apex - 1.0 * ax)
    out["origin_2mm_back"] = margin(apex - 2.0 * ax)
    out["origin_3mm_back"] = margin(apex - 3.0 * ax)
    for dz in (-3.0, 3.0):
        out[f"lens_z{dz:+.0f}mm"] = margin(apex + np.array([0, 0, dz]))
    for dp in (-3.0, 3.0):
        out[f"pitch{dp:+.0f}deg"] = margin(apex, dp)
    out["note"] = "min angular margin (deg) of the body to the 120x80 view; 5.0 = the brief's margin met; sensitivities tagged ESTIMATE"
    log("fov origins:", out)
    return out


if __name__ == "__main__":
    main()
