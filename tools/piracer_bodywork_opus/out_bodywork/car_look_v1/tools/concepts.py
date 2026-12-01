"""The car_look_v1 concepts (Opus). Each function builds one body with the Kit on the open car and returns (parts, info).
All numbers mm in the vehicle frame V (x forward from the rear axle, z up from the ground). The heights that protection or the camera
dictate are tied to the car's anchors A (lens, upright top, cable loops, tyre envelope) so the same code rebuilds on the fable car; the
rest are styling choices. Walls 1.6 mm (shell), 2.4 (bumpers, camera bezel); windows are 0.3 mm raised glass panels (no thinning)."""
import math
import numpy as np
import carlib as L

RY_P = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]      # +x -> -z : a part whose cut face is its max-x face prints on it
RY_M = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]      # -x -> -z : cut face = its min-x face
FLAT = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
FLIP = [[1, 0, 0], [0, -1, 0], [0, 0, -1]]      # upside down (roof on the bed)
T = 1.6                                        # shell wall


def rrect(u0, u1, v0, v1, r=3.0, k=4):
    return L.rounded_polygon([(u0, v0), (u1, v0), (u1, v1), (u0, v1)], [r] * 4, k_arc=k, k_edge=1)


def poly_r(pts, r=3.0, k=4):
    return L.rounded_polygon(pts, [r] * len(pts), k_arc=k, k_edge=1)


def rows(u0, u1, v0, h, pitch, n):
    return [(u0, u1, v0 + i * pitch, v0 + i * pitch + h) for i in range(n)]


def roofs(A):
    """Roof heights the protection rules give: over the camera upright (+2.2 clear + wall) and over the stack / cable loops."""
    return dict(cam=A["upright_top"] + 2.2 + T, stack=max(A["cable_top"] + 3.0, A["stack_top"] + 12.0) + T,
                cam_x=(A["upright_front_x"] - 9.0, A["upright_front_x"] + 2.5))


def z_low(A, x, deg=61.5, m=1.0):
    """C family: highest body z allowed ahead of the lens below the view (lower edge + 5 deg margin, 0.5 deg extra), minus m."""
    return A["lens"][2] - math.tan(math.radians(deg - 16.0 + A["cam_pitch_deg"])) * (x - A["lens"][0]) - m


def z_band(A, x, v=30.6, m=0.8):
    """H family: highest hood z ahead of the lens: the -30.6 deg camera-frame line (hood band <= 9.4 deg of the 80 deg height)."""
    return A["lens"][2] - math.tan(math.radians(v + A["cam_pitch_deg"])) * (x - A["lens"][0]) - m


def z_up(A, x, m=1.0):
    """Lowest body z allowed ahead of the lens above the view (upper edge + 5 deg margin)."""
    return A["lens"][2] + math.tan(math.radians(45.5 - A["cam_pitch_deg"])) * (x - A["lens"][0]) + m


def tail_lights(K, body, xr, z0, z1, y0, y1, reach=25.0):
    for s in (1, -1):
        K.glass(body, "x", rrect(min(s * y0, s * y1), max(s * y0, s * y1), z0, z1, 2.0), xr - 3, xr + reach, mat=K.m_tail, name=f"tail{s}")
    return body


def led_slot(K, body, xr, A, w=16.0, h=10.0):
    """Through slot in the tail panel in front of the model's rear LED (it shows as the centre tail light; counts as rear exhaust)."""
    y, z = A["tail_led"][1], A["tail_led"][2]
    return K.slots(body, "tail_led_slot", "x", [(y - w / 2, y + w / 2, z - h / 2, z + h / 2)], xr - 6, xr + 6, "exhaust", "slot at the rear LED (centre tail light)", K.m_tail)


def bumpers(K, XF, XR, zf=(34, 56), zr=(34, 56), wf=80, wr=80, df=9.0, dr=9.0, rt=3.0):
    bf = K.bumper("BUMPER_F", dict(x0=XF + 0.3, x1=XF + df, wb=[(XF + 0.3, wf), (XF + df - 3, wf - 1), (XF + df, wf - 6)],
                                   top=[(XF, zf[1]), (XF + df, zf[1])], zb=zf[0], rt=rt, rb=rt, open0=True))
    br = K.bumper("BUMPER_R", dict(x0=XR - dr, x1=XR - 0.3, wb=[(XR - dr, wr - 6), (XR - dr + 3, wr - 1), (XR - 0.3, wr)],
                                   top=[(XR - dr, zr[1]), (XR, zr[1])], zb=zr[0], rt=rt, rb=rt, open1=True))
    return dict(BUMPER_F=bf, BUMPER_R=br)


def side_pair(K, body, name, x0, x1, top, y_in, y_out, zb, rt=4.0, hollow=True, mat=None, tumble=0.0, step=2.0):
    """A volume on each flank only, between |y| = y_in and y_out (each may be ctrl points along x), unioned (hollow, open below)."""
    fi = L.as_fn(y_in); fo = L.as_fn(y_out)
    xs = np.linspace(x0, x1, 25)
    yc = [(float(x), float(0.5 * (fi(x) + fo(x)))) for x in xs]; hw = [(float(x), float(0.5 * (fo(x) - fi(x)))) for x in xs]
    for s in (1, -1):
        sp = dict(x0=x0, x1=x1, top=top, wb=hw, yc=[(x, s * y) for x, y in yc], rt=rt, zb=zb, step=step, tumble=tumble)
        K.add_solid(body, f"{name}{'L' if s > 0 else 'R'}", sp, t=(T if hollow else None), mat=mat, hollow=hollow)
    return body


def arch_flare(K, body, name, cx, ax, top, y_in, y_out, zb, mat=None, lip=6.0):
    """Flare hugging the arch: outline = the arch + lip, on both flanks."""
    x0, x1 = cx - ax - lip, cx + ax + lip
    tl = [(cx - ax - lip, zb + 12), (cx - ax, top - 10), (cx - 0.6 * ax, top + lip - 1), (cx + 0.6 * ax, top + lip - 1), (cx + ax, top - 10), (cx + ax + lip, zb + 12)]
    return side_pair(K, body, name, x0, x1, tl, y_in, y_out, zb, rt=2.5, hollow=True, mat=mat)


def std_info(split_x, extra=None):
    d = dict(print_orient=dict(REAR=RY_P, FRONT=RY_M, BUMPER_F=RY_M, BUMPER_R=RY_P),
             explode=dict(REAR=(-35, 0, 75), FRONT=(45, 0, 75), BUMPER_F=(90, 0, 0), BUMPER_R=(-65, 0, 0)),
             split=f"x {split_x:.0f}")
    if extra:
        d.update(extra)
    return d


# =========================================================================================================================== C1 van
def C1_van(K):
    """Boxy delivery van (cab-over): flat face, the windshield is the camera's open aperture, louvred cargo vents, roof vents."""
    A = K.A; R = roofs(A)
    XF = A["lens"][0] + 19.0; XR = -46.0
    ZR = max(R["cam"], R["stack"]) + 0.5
    belt = 113.0
    lower = dict(x0=XR, x1=XF, top=[(XR, belt), (XF, belt)],
                 wb=[(XR, 80), (XR + 7, 84), (XF - 14, 84), (XF - 4, 81), (XF, 76)], rt=4.0, zb=25.0, step=2.5)
    upper = dict(x0=XR, x1=XF, top=[(XR, ZR - 5), (XR + 9, ZR), (XF - 11, ZR), (XF, ZR - 3)],
                 wb=[(XR, 79), (XR + 7, 83), (XF - 14, 83), (XF - 4, 80), (XF, 75)], tumble=4.0, rt=12.0, zb=104.0, step=2.5)
    body = K.shell([("lower", lower, T), ("upper", upper, T)])
    K.sill(body, [(XR, 40.0), (XF, 40.0)])
    K.arches(body, n=3.4)
    K.lens(body, "windshield", "x", rrect(-68, 68, 95, ZR - 10, 7), XF - 1.0, XF + 0.3, K.m_glass)      # flat face: a raised 0.3 mm plate
    K.glass(body, "y", rrect(198, XF - 8, 117, ZR - 10, 5), -100, 100, name="door_win")
    for s in (1, -1):
        K.glass(body, "x", rrect(min(s * 6, s * 68), max(s * 6, s * 68), 124, ZR - 10, 5), XR - 3, XR + 3, name=f"rear_win{s}")
    K.slots(body, "grille", "x", rows(-40, 40, 62, 3.5, 5.5, 5), XF - 5, XF + 5, "intake", "front grille, 5 slots 80 x 3.5")
    K.slots(body, "cargo_louvres", "y", rows(-24, 36, 126, 4.0, 6.5, 4), -100, 100, "exhaust", "louvred cargo panels high at the rear, both sides")
    K.slots(body, "roof_slots", "z", [(x, x + 4.0, -30, 30) for x in np.arange(52, 112, 8)], ZR - 8, ZR + 5, "exhaust", "transverse roof slots over the Pi stack")
    led_slot(K, body, XR, A)
    for s in (1, -1):
        K.lens(body, f"head{s}", "x", rrect(min(s * 50, s * 74), max(s * 50, s * 74), 72, 86, 2.5), XF - 1, XF + 0.8, K.m_lamp)
        K.lens(body, f"ind{s}", "x", rrect(min(s * 50, s * 74), max(s * 50, s * 74), 64, 69.5, 1.5), XF - 1, XF + 0.8, K.m_amber)
    tail_lights(K, body, XR, 92, 128, 64, 78)
    K.camera(body)
    parts = K.split(body, 125.0)
    parts.update(bumpers(K, XF, XR, wf=80, wr=80))
    return parts, std_info(125.0, dict(roof_z=ZR, front_face_x=XF, rear_face_x=XR, camera_as="behind the open windshield aperture (dashcam); black bezel inside"))


# =========================================================================================================================== C2 rally-raid buggy
def C2_rally(K):
    """Rally-raid buggy: narrow centre tub with the wheels standing out under four fender pods, bubble canopy with a roof scoop and a
    shark fin, the camera behind a big black intake under the windshield, sloped nose with a skid plate."""
    A = K.A; R = roofs(A)
    lx = A["lens"][0]
    XR = -44.0; XN = lx + 33.0
    xv = lx + 19.5                                    # visor lip
    ZC = R["cam"] + 0.3
    deck = max(126.5 + 3, A["tail_led"][2] + 8) + T + 0.5
    tub = dict(x0=XR, x1=XN, top=[(XR, deck - 12), (XR + 6, deck), (40, deck), (50, 102), (116, 100), (lx - 10, 108), (lx + 6, min(110, z_low(A, lx + 6))),
                                   (lx + 16, z_low(A, lx + 16)), (lx + 26, z_low(A, lx + 26)), (XN, min(70, z_low(A, XN)))],
               wb=[(XR, 62), (XR + 6, 68), (40, 68), (54, 76), (128, 76), (150, 68), (lx - 6, 60), (XN, 46)], tumble=4, rt=8.0, zb=30.0, step=1.5)
    canopy = dict(x0=36, x1=xv, top=[(36, deck - 1), (48, R["stack"] + 0.5), (160, R["stack"] + 2.5), (R["cam_x"][0] - 8, ZC), (R["cam_x"][1] + 2, ZC),
                                     (xv - 4, z_up(A, xv - 4) + 2.5), (xv, z_up(A, xv) + 1.5)],
                  wb=[(36, 60), (50, 68), (200, 68), (lx, 64), (xv, 56)], tumble=13, rt=17.0, zb=88.0, step=2.0)
    body = K.shell([("tub", tub, T), ("canopy", canopy, T)])
    # four fender pods (the arches are cut through them)
    for key, (x0, x1, top) in (("F", (106, 212, 92.0)), ("R", (-44, 44, 94.0))):
        side_pair(K, body, "pod" + key, x0, x1, [(x0, top - 24), (x0 + 12, top - 3), (x0 + 30, top), (x1 - 30, top), (x1 - 12, top - 3), (x1, top - 24)],
                  72.0, [(x0, 84.0), (x0 + 14, 89.0), (x1 - 14, 89.0), (x1, 84.0)], 40.0, rt=12.0, tumble=4.0)
    scoop = dict(x0=95, x1=150, top=[(95, R["stack"] + 2), (110, R["stack"] + 9), (150, R["stack"] + 9.5)],
                 wb=[(95, 14), (112, 20), (150, 20)], tumble=3, rt=5.0, zb=R["stack"] - 4, step=2.0)
    K.add_solid(body, "scoop", scoop, t=T)
    fin = dict(x0=-36, x1=40, top=[(-36, deck + 1), (-26, deck + 13), (14, R["stack"] + 6), (40, R["stack"] + 2)],
               wb=[(-36, 1.6), (40, 1.6)], rt=1.0, rb=0.5, zb=deck - 1.0, step=2.0)
    K.add_solid(body, "fin", fin, hollow=False)
    K.sill(body, [(XR, 52.0), (XN, 52.0)])
    K.arches(body, n=2.6, extra_top=2.0)
    K.glass(body, "x", rrect(-50, 50, z_up(A, xv) + 2.0, ZC - 2.5, 6), lx - 6, xv + 3, name="windshield")
    K.glass(body, "y", poly_r([(56, 126), (lx - 8, 126), (lx - 12, R["stack"] - 3), (64, R["stack"] - 3)], 5), -100, 100, name="side_glass")
    K.slots(body, "scoop_mouth", "x", [(-15, 15, R["stack"] + 2.5, R["stack"] + 7.5)], 140, 160, "intake", "roof scoop mouth 30 x 5 (ram air)")
    K.slots(body, "deck_louvres", "z", [(x, x + 4.0, -52, -6) for x in np.arange(-30, 26, 8)] + [(x, x + 4.0, 6, 52) for x in np.arange(-30, 26, 8)],
            deck - 6, deck + 6, "exhaust", "transverse louvres in the rear deck, both sides of the fin")
    K.slots(body, "canopy_rear", "x", rows(-30, 30, deck + 4, 3.5, 5.0, 2), 30, 46, "exhaust", "slots in the canopy back wall")
    led_slot(K, body, XR, A)
    for s in (1, -1):
        K.glass(body, "x", rrect(min(s * 66, s * 84), max(s * 66, s * 84), 76, 86, 3.0), 190, 220, mat=K.m_lamp, name=f"head{s}")
    tail_lights(K, body, XR, deck - 22, deck - 8, 34, 58)
    K.camera(body)
    parts = K.split(body, 118.0)
    parts.update(bumpers(K, XN, XR, zf=(38, 58), zr=(40, 60), wf=44, wr=62, df=8, dr=8))
    return parts, std_info(118.0, dict(roof_z=ZC, front_x=XN, rear_face_x=XR, camera_as="behind the big black intake under the windshield (the bezel)"))


# =========================================================================================================================== C3 one-box city hatch
def C3_cityhatch(K):
    """Compact hatchback with a contrasting roof (Mini-like): high belt, two side windows and a thick C-pillar, steep hatch, round
    headlights in a sloped nose, the camera in the dark band at the windshield base, round arches. The roof is a separate white part."""
    A = K.A; R = roofs(A)
    lx = A["lens"][0]
    XR = -42.0; XN = lx + 31.0; xv = lx + 19.5
    ZC = R["cam"] + 0.3
    belt = 117.0
    lower = dict(x0=XR, x1=XN, top=[(XR, belt - 8), (XR + 7, belt), (190, belt), (lx - 14, z_low(A, lx + 2) - 1), (lx + 2, z_low(A, lx + 2)),
                                      (lx + 12, z_low(A, lx + 12)), (lx + 22, z_low(A, lx + 22)), (XN, min(80, z_low(A, XN)))],
                 wb=[(XR, 76), (XR + 8, 83), (196, 83), (lx, 79), (lx + 20, 71), (XN, 58)], tumble=2, rt=12.0, zb=30.0, step=1.5)
    rl = [(34, R["stack"] + 0.5), (70, R["stack"] + 2.5), (150, R["stack"] + 7), (R["cam_x"][0], ZC), (R["cam_x"][1], ZC)]
    green = dict(x0=-36, x1=xv, top=[(-36, belt - 2), (-28, 124), (-12, 135), (10, 143.5)] + rl + [(xv - 5, z_up(A, xv - 5) + 3), (xv, z_up(A, xv) + 1.5)],
                 wb=[(-36, 74), (-20, 79), (200, 79), (lx, 75), (xv, 63)], tumble=13, rt=16.0, zb=96.0, step=2.0)
    body = K.shell([("lower", lower, T), ("green", green, T)])
    K.sill(body, [(XR, 44.0), (XN, 44.0)])
    K.arches(body, n=2.2, extra_top=1.0)
    K.glass(body, "x", rrect(-56, 56, z_up(A, xv) + 2.0, ZC - 6, 8), lx - 10, xv + 3, name="windshield")
    for nm, (x0, x1) in (("win_f", (152, lx - 12)), ("win_r", (74, 146))):
        K.glass(body, "y", poly_r([(x0, belt + 4), (x1, belt + 4), (x1 - 3, R["stack"] - 3), (x0 + 3, R["stack"] - 3)], 4), -100, 100, name=nm)
    K.glass(body, "x", rrect(-48, 48, belt + 6, 140, 8), XR - 2, 20, name="hatch_glass")
    K.slots(body, "grille", "x", rows(-28, 28, 52, 3.0, 5.0, 4), XN - 10, XN + 4, "intake", "low grille, 4 slots 56 x 3")
    K.slots(body, "hatch_louvres", "x", rows(-38, 38, belt + 9, 3.0, 5.0, 4), XR - 4, 6, "exhaust", "louvred hatch glass (4 slots 76 x 3)")
    K.slots(body, "roof_slots", "z", [(x, x + 4.0, -24, 24) for x in np.arange(56, 116, 8)], 140, 175, "exhaust", "roof slots over the Pi stack (in the white roof)")
    led_slot(K, body, XR, A)
    for s in (1, -1):
        circ = [(s * 52 + 9.5 * math.cos(2 * math.pi * i / 28), 90 + 9.5 * math.sin(2 * math.pi * i / 28)) for i in range(28)]
        K.glass(body, "x", circ, lx + 6, XN + 2, mat=K.m_lamp, name=f"head{s}")
    tail_lights(K, body, XR, 96, 114, 56, 72)
    K.camera(body)
    roof_line = [(14, 137)] + [(x, z - 7.0) for x, z in rl] + [(xv - 2, z_up(A, xv - 2) + 1.5 - 6.0), (xv + 4, z_up(A, xv) - 6)]
    roof = K.split_above(body, roof_line, name="ROOF")
    parts = K.split(body, 120.0)
    rp = K.split(roof, 120.0, names=("ROOF_R", "ROOF_F"))
    parts.update(rp)
    parts.update(bumpers(K, XN, XR, zf=(40, 60), zr=(40, 62), wf=60, wr=76, df=7, dr=7, rt=4))
    info = std_info(120.0, dict(roof_z=ZC, front_x=XN, rear_face_x=XR, camera_as="in the dark band at the windshield base (black bezel)",
                                part_rgb=dict(ROOF_R=(0.92, 0.92, 0.90), ROOF_F=(0.92, 0.92, 0.90))))
    info["print_orient"].update(ROOF_R=FLIP, ROOF_F=FLIP)
    info["explode"].update(ROOF_R=(-35, 0, 120), ROOF_F=(45, 0, 120))
    return parts, info


# =========================================================================================================================== H fronts
def x_band(A, z, v=30.6, m=0.8):
    """x where the H band line reaches height z (a flat hood at z may run forward to here)."""
    return A["lens"][0] + (A["lens"][2] - m - z) / math.tan(math.radians(v + A["cam_pitch_deg"]))


# =========================================================================================================================== H1 pickup
def H1_pickup(K):
    """Crew-cab pickup: upright windshield (the camera behind its lower middle), short flat hood whose front edge is the hood band,
    tall cab, short bed under a tonneau with rails, box flares."""
    A = K.A; R = roofs(A)
    lx = A["lens"][0]
    XR = -44.0
    xf = lx + 20.0                                   # windshield face
    zh = 92.0                                        # hood / fender line
    xe = x_band(A, zh + 1.0)                         # hood front edge (in the band)
    XN = xe + 5.0
    ZC = R["cam"] + 0.3
    bed = max(A["tail_led"][2] + 6, 126.5 + 3) + T + 1.0            # tonneau over the LED jumpers (z 126 at x 15)
    lower = dict(x0=XR, x1=XN, top=[(XR, bed), (36, bed), (38.5, 112), (xf - 0.6, 112), (xf + 0.6, zh), (xe - 3, zh), (xe + 1, zh - 3), (XN, zh - 12)],
                 wb=[(XR, 80), (XR + 5, 84), (xf, 84), (XN - 4, 80), (XN, 72)], rt=5.0, zb=30.0, step=1.2)
    cab = dict(x0=31, x1=xf, top=[(31, bed - 2), (34, R["stack"] + 5), (120, R["stack"] + 8), (R["cam_x"][0] - 4, ZC), (R["cam_x"][1], ZC),
                                  (xf - 3, z_up(A, xf - 3) + 3.0), (xf, z_up(A, xf) + 1.5)],
               wb=[(31, 80), (40, 82), (xf - 10, 82), (xf, 79)], tumble=8, rt=10.0, zb=90.0, step=1.5)
    body = K.shell([("lower", lower, T), ("cab", cab, T)])
    for s in (1, -1):
        rail = dict(x0=XR + 0.5, x1=30.5, top=[(XR, bed + 3), (30.5, bed + 3)], wb=[(XR, 6), (30.5, 6)], yc=s * 78.0, rt=1.5, zb=bed - 4, step=4)
        K.add_solid(body, f"rail{s}", rail, hollow=False)
    for key, cx, ax in (("F", A["axle_f_x"], 42.0), ("R", A["axle_r_x"], 35.5)):
        arch_flare(K, body, "flare" + key, cx, ax, 82.0, 82.4, 88.6, 44.0, mat=K.m_accent)
    K.sill(body, [(XR, 50.0), (XN, 50.0)])
    K.arches(body, n=3.0, extra_top=3.0)
    K.glass(body, "x", rrect(-66, 66, zh + 6, ZC - 3.5, 6), lx - 8, xf + 3, name="windshield")
    for nm, (x0, x1) in (("win_f", (150, xf - 14)), ("win_r", (44, 144))):
        K.glass(body, "y", poly_r([(x0, 117), (x1, 117), (x1 - 2, R["stack"] + 1), (x0 + 2, R["stack"] + 1)], 4), -100, 100, name=nm)
    K.glass(body, "x", rrect(-50, 50, bed + 6, R["stack"] + 1, 5), 26, 36, name="back_glass")
    K.slots(body, "grille", "x", rows(-44, 44, zh - 30, 3.5, 6.0, 4), XN - 6, XN + 4, "intake", "grille, 4 slots 88 x 3.5")
    K.slots(body, "cowl_slots", "z", [(xf + 3, xf + 7, -50, -12), (xf + 3, xf + 7, 12, 50)], zh - 6, zh + 6, "intake", "cowl slots at the windshield base")
    K.slots(body, "tonneau_slots", "z", [(x, x + 4.0, -56, 56) for x in np.arange(-34, 24, 8)], bed - 6, bed + 6, "exhaust", "slots in the bed tonneau")
    K.slots(body, "roof_slots", "z", [(x, x + 4.0, -28, 28) for x in np.arange(56, 116, 8)], R["stack"] + 2, ZC + 12, "exhaust", "roof slots over the Pi stack")
    led_slot(K, body, XR, A)
    for s in (1, -1):
        K.glass(body, "x", rrect(min(s * 48, s * 72), max(s * 48, s * 72), zh - 15, zh - 5, 2.0), xe - 8, XN + 2, mat=K.m_lamp, name=f"head{s}")
    tail_lights(K, body, XR, bed - 30, bed - 4, 66, 80)
    K.camera(body)
    parts = K.split(body, 112.0)
    parts.update(bumpers(K, XN, XR, zf=(36, 62), zr=(40, 62), wf=80, wr=82, df=10, dr=8))
    return parts, std_info(112.0, dict(roof_z=ZC, bed_z=bed, hood_z=zh, hood_edge_x=round(xe, 1), front_x=XN, rear_face_x=XR,
                                       camera_as="behind the lower middle of the upright windshield (black bezel); the hood edge is the band"))


# =========================================================================================================================== H2 hot rod
def H2_hotrod(K):
    """Gasser hot rod coupe: narrow body between separate fenders and running boards, a cowl-induction scoop that grows out of the
    windshield and ends in the camera mouth, louvred hood sides, chopped cabin, upright grille shell with round headlights on bars."""
    A = K.A; R = roofs(A)
    lx = A["lens"][0]
    XR = -40.0
    xs = lx + 20.0                                     # scoop mouth face
    XG = lx + 27.0                                     # grille shell face
    zh = z_band(A, XG, m=1.0)                          # hood top (its front edge is the hood band)
    ZC = R["cam"] + 0.3
    deck = max(126.5 + 3, A["tail_led"][2] + 8) + T + 0.5
    wsx = 186.0                                        # windshield base
    body_lo = dict(x0=XR, x1=XG, top=[(XR, deck - 14), (XR + 8, deck), (42, deck), (48, 112), (wsx - 6, 112), (wsx + 4, 120), (lx - 4, 120), (lx + 5, zh + 3), (XG - 6, zh), (XG, zh - 3)],
                   wb=[(XR, 60), (XR + 8, 70), (50, 74), (132, 74), (wsx - 6, 70), (wsx + 10, 46), (XG - 4, 42), (XG, 38)], tumble=4, rt=7.0, zb=46.0, step=1.2)
    cabin = dict(x0=40, x1=wsx + 2, top=[(40, deck - 1), (48, R["stack"] + 1), (wsx - 18, R["stack"] + 1.5), (wsx + 2, 113)],
                 wb=[(40, 66), (50, 68), (wsx - 8, 68), (wsx + 2, 64)], tumble=8, rt=6.0, zb=104.0, step=1.5)
    scoop = dict(x0=wsx - 4, x1=xs, top=[(wsx - 4, 128), (wsx + 6, 142), (wsx + 19, 157), (wsx + 26, ZC), (xs - 2, ZC), (xs, ZC - 2)],
                 wb=[(wsx - 4, 34), (wsx + 20, 38), (R["cam_x"][0], 42), (xs, 44)], tumble=3, rt=6.0, zb=zh - 10, step=1.2)
    body = K.shell([("body", body_lo, T), ("cabin", cabin, T), ("scoop", scoop, T)])
    # front fender pontoons (hug the body behind the arch, stand free beside the narrow hood), rear fenders, running boards
    side_pair(K, body, "ffender", 104, 214, [(104, 60), (116, 84), (134, 93), (178, 93), (200, 84), (214, 62)],
              [(104, 72.0), (186, 72.0), (200, 46.0), (214, 46.0)], 90.0, 44.0, rt=12.0, tumble=6.0)
    side_pair(K, body, "rfender", -40, 42, [(-40, 74), (-28, 92), (-6, 97), (22, 97), (36, 86), (42, 70)], 66.0, 89.0, 42.0, rt=12.0, tumble=6.0)
    side_pair(K, body, "board", 40, 106, [(40, 60), (106, 60)], 72.0, 89.0, 52.0, rt=2.0)
    K.sill(body, [(XR, 48.0), (XG, 48.0)])
    K.arches(body, n=2.2, extra_top=2.0)
    K.glass(body, "x", rrect(-62, 62, 116, R["stack"] - 3, 3), wsx - 8, wsx + 6, name="windshield")
    K.glass(body, "y", poly_r([(56, 116), (wsx - 10, 116), (wsx - 12, R["stack"] - 4), (60, R["stack"] - 4)], 3), -100, 100, name="side_win")
    K.glass(body, "x", rrect(-48, 48, 116, R["stack"] - 5, 4), 36, 48, name="rear_win")
    K.slots(body, "grille", "x", [(y, y + 3.0, 54, zh - 4) for y in np.arange(-25.5, 24, 6)], XG - 8, XG + 4, "intake", "upright grille, 9 bars")
    for s in (1, -1):
        K.slots(body, "hood_louvres", "y", [(x, x + 3.0, zh - 20, zh - 7) for x in np.arange(wsx + 16, XG - 12, 6)], min(s * 34, s * 52), max(s * 34, s * 52), "exhaust", "hood-side louvres, both sides")
    K.slots(body, "trunk_louvres", "z", [(x, x + 4.0, -44, 44) for x in np.arange(-30, 26, 8)], deck - 6, deck + 6, "exhaust", "trunk-lid louvres")
    K.slots(body, "roof_slots", "z", [(x, x + 4.0, -26, 26) for x in np.arange(60, 120, 8)], R["stack"] - 4, R["stack"] + 8, "exhaust", "roof slots")
    led_slot(K, body, XR, A)
    tail_lights(K, body, XR, A["tail_led"][2] - 6, A["tail_led"][2] + 6, 30, 46)
    K.camera(body)
    for s in (1, -1):
        hl = dict(x0=XG - 12, x1=XG - 2, top=[(XG - 12, 98), (XG - 2, 98)], wb=[(XG - 12, 9), (XG - 2, 9)], yc=s * 62.0, rt=8.5, rb=8.5, zb=80.0, step=1.0)
        K.add_obj(body, K.loft_spec(f"lamp{s}", hl, 0.0, K.m_chrome), keep_outer=False)
        circ = [(s * 62 + 7 * math.cos(2 * math.pi * i / 24), 89 + 7 * math.sin(2 * math.pi * i / 24)) for i in range(24)]
        K.lens(body, f"lens{s}", "x", circ, XG - 3, XG - 1.2, K.m_lamp)
        K.add_obj(body, L.box(f"bar{s}", XG - 10, XG - 4, min(s * 34, s * 56), max(s * 34, s * 56), 72, 78, K.col, K.m_chrome), keep_outer=False)
    parts = K.split(body, 110.0)
    parts.update(bumpers(K, XG, XR, zf=(44, 54), zr=(46, 56), wf=52, wr=62, df=8, dr=8, rt=3))
    return parts, std_info(110.0, dict(roof_z=R["stack"] + 1.5, scoop_z=ZC, hood_z=zh, front_x=XG, rear_face_x=XR,
                                       camera_as="in the cowl-induction scoop's mouth (the scoop is also an intake); hood band ahead"))


# =========================================================================================================================== H3 SUV
def H3_suv(K):
    """Coupe-SUV / crossover: a 46-deg sloping bonnet along the band line (the camera at its top, under the raked windshield), roof
    sloping down to a raked tailgate, roof rails, black arch flares and side steps, a spare-wheel cover on the tailgate whose hub is the
    rear LED."""
    A = K.A; R = roofs(A)
    lx = A["lens"][0]
    XR = -44.0
    xv = lx + 20.0
    XN = lx + 50.0
    ZC = R["cam"] + 0.3
    belt = 116.0
    lower = dict(x0=XR, x1=XN, top=[(XR, belt), (175, belt), (lx - 16, z_band(A, lx + 3) - 1), (lx + 3, z_band(A, lx + 3)), (lx + 16, z_band(A, lx + 16)),
                                     (lx + 32, z_band(A, lx + 32)), (lx + 44, z_band(A, lx + 44)), (XN, z_band(A, XN) - 2)],
                 wb=[(XR, 80), (XR + 6, 84), (200, 84), (lx + 10, 80), (lx + 36, 76), (XN, 66)], rt=8.0, zb=30.0, step=1.2)
    rl = [(XR + 24, 141), (6, R["stack"] + 1.0), (70, R["stack"] + 3.0), (160, R["stack"] + 8.0), (R["cam_x"][0], ZC), (R["cam_x"][1], ZC)]
    green = dict(x0=XR + 3, x1=xv, top=[(XR + 3, belt - 1), (XR + 9, 127)] + rl + [(xv - 3, z_up(A, xv - 3) + 3), (xv, z_up(A, xv) + 1.5)],
                 wb=[(XR + 3, 80), (XR + 10, 82), (lx - 10, 82), (xv, 74)], tumble=9, rt=11.0, zb=100.0, step=1.5)
    body = K.shell([("lower", lower, T), ("green", green, T)])
    for key, cx, ax in (("F", A["axle_f_x"], 41.0), ("R", A["axle_r_x"], 35.0)):
        arch_flare(K, body, "flare" + key, cx, ax, 81.5, 82.4, 88.6, 46.0, mat=K.m_accent)
    side_pair(K, body, "step", 44, 108, [(44, 52), (108, 52)], 82.4, 89.0, 46.0, rt=1.5, mat=K.m_accent)
    rail_top = [(x, z + 4.0) for x, z in rl[1:5]]
    side_pair(K, body, "rail", rl[1][0], rl[4][0], [(x, z - 0.5) for x, z in rail_top], 54.0, 58.0, min(z for _, z in rl[1:5]) - 4, rt=1.2, hollow=False, mat=K.m_accent)
    K.sill(body, [(XR, 46.0), (XN, 46.0)])
    K.arches(body, n=3.2, extra_top=3.0)
    K.glass(body, "x", rrect(-62, 62, z_up(A, xv) + 2.5, ZC - 4, 6), lx - 8, xv + 3, name="windshield")
    for nm, (x0, x1, t0, t1) in (("win_f", (152, lx - 12, 150, 154)), ("win_r", (70, 146, 148, 150)), ("win_q", (8, 64, 144, 147))):
        K.glass(body, "y", poly_r([(x0, belt + 4), (x1, belt + 4), (x1 - 2, t1), (x0 + 2, t0)], 3), -100, 100, name=nm)
    K.glass(body, "x", rrect(-56, 56, 134, 141, 4), XR - 3, XR + 30, name="tail_glass")
    K.slots(body, "grille", "x", rows(-40, 40, 52, 3.5, 6.0, 3), XN - 8, XN + 4, "intake", "grille, 3 slots 80 x 3.5")
    K.slots(body, "side_gills", "y", [(x, x + 3.5, 66, 96) for x in np.arange(204, 222, 6)], -100, 100, "intake", "gills behind the front arches, both sides")
    K.slots(body, "roof_slots", "z", [(x, x + 4.0, -40, 40) for x in np.arange(52, 116, 8)], 140, 175, "exhaust", "roof slots between the rails")
    K.slots(body, "tail_louvres", "x", [(-62, -40, z, z + 3.0) for z in (118, 123, 128)] + [(40, 62, z, z + 3.0) for z in (118, 123, 128)], XR - 4, XR + 8, "exhaust", "tailgate louvres beside the spare wheel")
    led_slot(K, body, XR, A)
    for s in (1, -1):
        K.glass(body, "z", poly_r([(XN - 20, min(s * 40, s * 62)), (XN - 3, min(s * 40, s * 62)), (XN - 3, max(s * 40, s * 62)), (XN - 20, max(s * 40, s * 62))], 3),
                40, 140, mat=K.m_lamp, name=f"head{s}")
    tail_lights(K, body, XR, 96, 130, 66, 80)
    # spare-wheel cover on the tailgate; its hub opening is the rear LED
    yl, zl = A["tail_led"][1], A["tail_led"][2]
    cup = L.cylinder("spare", "x", (yl, zl), 25.0, XR - 10, XR + 1.0, K.col, K.m_accent, seg=56)
    L.boolean(cup, L.cylinder("spare_i", "x", (yl, zl), 23.4, XR - 8.4, XR + 3, K.col, K.m_accent, seg=56), "DIFFERENCE")
    L.boolean(cup, L.cylinder("spare_h", "x", (yl, zl), 6.0, XR - 12, XR + 3, K.col, K.m_tail, seg=32), "DIFFERENCE")
    K.add_obj(body, cup, keep_outer=False)
    K.camera(body)
    parts = K.split(body, 112.0)
    parts.update(bumpers(K, XN, XR, zf=(36, 60), zr=(38, 58), wf=66, wr=82, df=9, dr=8))
    return parts, std_info(112.0, dict(roof_z=ZC, front_x=XN, rear_face_x=XR, spare_wheel=True,
                                       camera_as="at the top of the sloping bonnet under the raked windshield (black cowl bezel); the bonnet is the band"))


CONCEPTS = {
    "C1": (C1_van, dict(name="van", family="C", rgb=(0.86, 0.60, 0.10))),
    "C2": (C2_rally, dict(name="rally-raid buggy", family="C", rgb=(0.90, 0.30, 0.05))),
    "C3": (C3_cityhatch, dict(name="compact hatch, two-tone roof", family="C", rgb=(0.70, 0.06, 0.07))),
    "H1": (H1_pickup, dict(name="crew-cab pickup", family="H", rgb=(0.10, 0.24, 0.50))),
    "H2": (H2_hotrod, dict(name="hot-rod gasser", family="H", rgb=(0.04, 0.42, 0.38))),
    "H3": (H3_suv, dict(name="coupe-SUV", family="H", rgb=(0.52, 0.46, 0.33))),
}
