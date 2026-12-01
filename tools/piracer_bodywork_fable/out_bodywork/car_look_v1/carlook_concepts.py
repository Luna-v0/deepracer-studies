"""The four car-look concepts as parameter curves (Fable, 2026-11-04). mm, body frame B. Every constant is a RULE (a styling or
packaging choice) unless tagged; the packaging landmarks come from envelopes_astra.json (DERIVED, see build_carlook.py).
Z landmarks (B): ground -77.8, wheel centre -48, tyre top (static) -20, strict tyre envelope top -5.3, plate top 0, stack rigid top 48.6,
cable loops 66 (roof inner >= 69), lens apex 57.7 at X 154.3, upright top 81.5 over X 135..155 (nose roof inner >= 86.5).
X landmarks (B): rear tyre -101..-46 (axle -74), plate -55..55, stack -18..49, front tyre 55..110 (axle 83; strict env 48..115), face 166.4."""
import math
from carlook_geom import ramp, end_round, lerp, smooth

X_TAIL = -114.0          # RULE: tail face (vehicle x -39.5: 13 mm behind the rear tyre envelope)
X_TAIL_SPLIT = -40.0     # RULE: tail / cabin split (C-pillar / tailgate line; vehicle 34.5)
X_CABIN_SPLIT = 100.0    # RULE: cabin / nose split (A-pillar base / hood line); cabin part = 140 mm long
X_FACE = 166.4           # DERIVED at build time (build_carlook.main): lens front + 11 (astra 166.4, fable 162.6); this is the astra default
FACE_WALL = 3.2          # RULE (REVIEW s.4)
T_SIDE = 1.6             # RULE: skin
T_ROOF = 2.4             # RULE: roof (rollover)
T_TAIL = 2.0             # RULE: tail wall (rear hits land 105 mm behind the ports; the slots and the rear grille stiffen it)
AXLE_F = 82.6            # DERIVED: front tyre centre X (astra)
AXLE_R = -73.7           # DERIVED: rear tyre centre X


def bump(x, xc, half, top=0.6):
    """Smooth flat-topped bump: 1 within +-half*top of xc, falling to 0 at +-half."""
    d = abs(x - xc)
    if d <= half * top:
        return 1.0
    if d >= half:
        return 0.0
    return 1.0 - smooth((d - half * top) / (half * (1 - top)))


def gauss(x, xc, s):
    return math.exp(-0.5 * ((x - xc) / s) ** 2)


# Each concept: dict with
#   family: "C" or "H"; name; blurb; colours; profile(x) -> dict for carlook_geom.section; zroof_hood(x) (H only), x_hood_end (H only)
#   windows: list of (x0, x1, z0, rows, tag)  louvred side windows (both flanks)
#   rear_window: (y_half, z0, z1)  slots across the tail face
#   gills: (x0, x1, z0, rows)  louvres behind the front arch
#   lights: dict(head=(y, z, d, kind), tail=(y0, y1, z0, z1))
#   grille: (y_half, z0, z1, kind)  slots in the lower front face (C) or the hood front (H)
#   roof_vent: (x0, x1, y_half) or None
#   extras: list of named features
#   bumper: dict(lower=(y_half, z0, z1, proud), upper=(y_half, proud))
#   arch: dict(margin, lip_w, lip_proud, square)
#   doors: list of X of engraved shut lines

def c1_profile(x):
    """C1 microbus: flat sides, flat roof 90, big greenhouse, rounded plan at both ends."""
    f_plan = end_round(x, X_TAIL, 22.0, 0.78, -1) * end_round(x, X_FACE, 18.0, 0.86, +1)
    W = 84.0 * f_plan
    zb = -34.0
    zroof = 90.0 - 7.0 * (1 - end_round(x, X_TAIL, 16.0, 0.0, -1))
    sh = 6.0
    return dict(W=W, zb=zb, rb=5.0, zsh=28.0 - sh, Wg=W - sh, zbelt=28.0, Wgt=W - sh - 5.0, zroof=zroof, rry=10.0, rrz=10.0)


C1 = dict(
    id="C1", family="C", name="Kei microbus", blurb="a one-box kei van: flat tall front with the camera in the windshield, three side windows, flat roof, short overhangs",
    colour=(0.16, 0.45, 0.62), accent=(0.06, 0.06, 0.065), profile=c1_profile,
    windows=[(-104.0, -48.0, 34.0, 3, "rear_quarter"), (-36.0, 8.0, 34.0, 3, "middle"), (18.0, 96.0, 34.0, 3, "door")],
    rear_window=(50.0, 38.0, 68.0), gills=(122.0, 142.0, 1.0, 2),
    lights=dict(head=(58.0, 0.0, 16.0, "round_bezel"), tail=(38.0, 60.0, 10.0, 36.0)),
    grille=(50.0, -30.0, 8.0, "horizontal"), roof_vent=(-34.0, -2.0, 44.0),
    bumper=dict(lower=(52.0, -32.0, -16.0, 15.0)), arch=dict(margin=5.0, lip_w=6.0, lip_proud=2.0, square=False),
    doors=[12.0], tail_zroof_flat=False, extras=[])


def c2_profile(x):
    """C2 retro bubble: fender bulges at the axles, rounded plan, domed roof, fastback tail."""
    f_plan = end_round(x, X_TAIL, 32.0, 0.72, -1) * end_round(x, X_FACE, 28.0, 0.72, +1)
    W = (76.0 + 6.0 * (gauss(x, AXLE_F, 26.0) + gauss(x, AXLE_R, 26.0))) * f_plan
    zb = -36.0
    if x < 50.0:
        zroof = 92.0 - 28.0 * ((50.0 - x) / 164.0) ** 2                     # dome: 92 at X 50 falling to 64 at the tail
    else:
        zroof = 92.0 - 3.0 * ((x - 50.0) / 116.4) ** 2                      # 89 at the face (>= 89 over the upright)
    sh = 7.0
    zbelt = 30.0
    return dict(W=W, zb=zb, rb=8.0, zsh=zbelt - sh, Wg=W - sh, zbelt=zbelt, Wgt=max(20.0, W - sh - 10.0), zroof=zroof, rry=20.0, rrz=16.0)


C2 = dict(
    id="C2", family="C", name="Retro bubble", blurb="a Fiat-500 / Beetle-like bubble: bulged fenders, domed roof, fastback tail, round headlights, the camera in an oval 'eye' in the windshield",
    colour=(0.86, 0.80, 0.62), accent=(0.55, 0.08, 0.08), profile=c2_profile,
    windows=[(-96.3, -46.3, 36.0, 3, "rear_quarter"), (12.3, 95.7, 36.0, 3, "door")],
    rear_window=(36.0, 36.0, 60.0, 10.0), gills=(122.0, 140.0, 0.0, 2),
    lights=dict(head=(50.0, 4.0, 20.0, "round_bezel"), tail=(26.0, 44.0, 12.0, 32.0)),
    grille=(38.0, -32.0, 2.0, "horizontal"), roof_vent=(-34.0, -2.0, 36.0),
    bumper=dict(lower=(44.0, -34.0, -18.0, 15.0)), arch=dict(margin=5.0, lip_w=6.0, lip_proud=2.0, square=False),
    doors=[6.0], tail_zroof_flat=False, extras=["eye_bezel"])


def h1_profile(x):
    """H1 rally hot hatch: box flares, rising belt, roof sloping to a spoiler at the tail, cab-forward A-pillar."""
    f_plan = end_round(x, X_TAIL, 12.0, 0.9, -1) * end_round(x, X_FACE, 22.0, 0.8, +1)
    W = (76.0 + 9.0 * (bump(x, AXLE_F, 46.0) + bump(x, AXLE_R, 44.0))) * f_plan
    zb = -36.0
    if x < X_TAIL_SPLIT:
        zroof = ramp(x, X_TAIL_SPLIT, X_TAIL, 84.0, 76.0)
    elif x < 135.0:
        zroof = lerp(84.0, 90.0, (x - X_TAIL_SPLIT) / (135.0 - X_TAIL_SPLIT))     # roof falls from the header to the tail (cabin printed standing)
    else:
        zroof = 90.0
    zbelt = ramp(x, X_CABIN_SPLIT, X_TAIL, 30.0, 36.0)
    sh = 6.0
    return dict(W=W, zb=zb, rb=4.0, zsh=zbelt - sh, Wg=W - sh, zbelt=zbelt, Wgt=W - sh - 9.0, zroof=zroof, rry=12.0, rrz=10.0)


def h1_hood(x):
    """Hood line (top Z of the hood loft) ahead of the cowl: flat 45.3 inside the body, 45 deg down ahead of the face (10 deg intrusion)."""
    return 45.3 - max(0.0, x - X_FACE)


H1 = dict(
    id="H1", family="H", name="Rally hot hatch", blurb="a three-door hot hatch with box flares, a steep clamshell hood with louvres, a grille with rectangular lamps, a tail spoiler",
    colour=(0.12, 0.30, 0.70), accent=(0.06, 0.06, 0.065), profile=h1_profile, hood=h1_hood, x_hood_end=191.4,
    windows=[(-96.3, -46.3, 40.0, 3, "rear_quarter"), (6.3, 95.7, 38.0, 3, "door")],
    rear_window=(50.0, 42.0, 70.0), gills=(122.0, 138.0, 0.0, 2),
    lights=dict(head=(58.0, 10.0, 14.0, "rect"), tail=(44.0, 66.0, 14.0, 38.0)),
    grille=(46.0, -26.0, 6.0, "horizontal"), roof_vent=None, hood_vents=(170.0, 186.0, 40.0),
    bumper=dict(lower=(52.0, -30.0, -14.0, 12.0)), arch=dict(margin=5.0, lip_w=5.0, lip_proud=2.5, square=False),
    doors=[0.0], tail_zroof_flat=True, extras=["spoiler"])


def h2_profile(x):
    """H2 boxy off-roader: slab sides, flat roof 92 the whole length, crisp corners, high sill."""
    f_plan = end_round(x, X_TAIL, 8.0, 0.94, -1) * end_round(x, X_FACE, 10.0, 0.92, +1)
    W = 78.0 * f_plan
    zb = -24.0
    zroof = 92.0
    zbelt = 34.0
    sh = 4.0
    return dict(W=W, zb=zb, rb=3.0, zsh=zbelt - sh, Wg=W - sh, zbelt=zbelt, Wgt=W - sh - 3.0, zroof=zroof, rry=6.0, rrz=6.0)


def h2_hood(x):
    return 45.3 - max(0.0, x - X_FACE)


H2 = dict(
    id="H2", family="H", name="Boxy off-roader", blurb="a G-Class / Jimny box: flat roof with skid rails, square flared arches, vertical windshield, slotted grille with round lamps, bull bar, spare wheel on the tailgate",
    colour=(0.45, 0.48, 0.30), accent=(0.06, 0.06, 0.065), profile=h2_profile, hood=h2_hood, x_hood_end=196.4,
    windows=[(-96.3, -46.3, 40.0, 3, "rear_quarter"), (6.3, 95.7, 40.0, 3, "door")],
    rear_window=(62.0, 42.0, 72.0), gills=(124.0, 140.0, 0.0, 2),
    lights=dict(head=(56.0, 0.0, 22.0, "round_bezel"), tail=(48.0, 70.0, 10.0, 40.0)),
    grille=(36.0, -18.0, 12.0, "vertical"), roof_vent=(-30.0, 0.0, 40.0),
    bumper=dict(lower=(60.0, -34.0, -18.0, 15.0)), arch=dict(margin=5.0, lip_w=5.0, lip_proud=3.0, square=True),
    doors=[0.0], tail_zroof_flat=True, extras=["roof_rails", "spare_wheel"])

CONCEPTS = {"C1": C1, "C2": C2, "H1": H1, "H2": H2}
