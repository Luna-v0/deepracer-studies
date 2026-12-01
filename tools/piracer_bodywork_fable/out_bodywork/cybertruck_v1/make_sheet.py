"""cybertruck_sheet.png: concept D (painted and bare print) beside round 4's A and B and Astra's wedge C4. Side views at one scale
(orthographic 0.40 m across 1400 px; Astra's side render rescaled by 547/479 as in round 4). Usage: python3 make_sheet.py"""
import os, json
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__))
OB = os.path.dirname(HERE); T = os.path.dirname(os.path.dirname(OB))
R4 = os.path.join(OB, "real_car_v2"); AS = os.path.join(T, "piracer_bodywork_astra", "out_bodywork", "car_look_v1")
VIEWS = ["front34", "side", "rear34", "front", "pov"]
WT = 452; HT = int(WT * 1000 / 1400)
FONT = next((c for c in ("/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf") if os.path.exists(c)), None)
FONTB = FONT.replace("DejaVuSans.ttf", "DejaVuSans-Bold.ttf") if FONT and os.path.exists(FONT.replace("DejaVuSans.ttf", "DejaVuSans-Bold.ttf")) else FONT
font = lambda sz, b=False: ImageFont.truetype(FONTB if b else FONT, sz) if FONT else ImageFont.load_default()


def tile(path, rescale=None):
    if not path or not os.path.exists(path):
        im = Image.new("RGB", (WT, HT), (225, 226, 230)); ImageDraw.Draw(im).text((10, 10), "not available", fill=(90, 90, 90), font=font(13)); return im
    im = Image.open(path).convert("RGB")
    if rescale:
        w, h = im.size; im2 = im.resize((int(w * rescale), int(h * rescale)), Image.LANCZOS)
        l = (im2.width - w) // 2; t = (im2.height - h) // 2 + int(0.06 * h); im = im2.crop((l, t, l + w, t + h))
    if abs(im.width / im.height - 1.4) > 0.02:
        bg = Image.new("RGB", (WT, HT), (238, 239, 243)); s = min(WT / im.width, HT / im.height)
        r = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS); bg.paste(r, ((WT - r.width) // 2, (HT - r.height) // 2)); return bg
    return im.resize((WT, HT), Image.LANCZOS)


def label(folder, extra=""):
    R = json.load(open(os.path.join(folder, "checks.json"))); ch = R["checks"]; N = R["notes"]
    mc = json.load(open(os.path.join(folder, "mass_common.json")))["_total"]
    cam = ch["camera"]["pin120x80"]; cm2 = ch["camera"]["cm2_62x49"]; S = ch["impactor_summary"]
    L = [f"mass {mc['common_basis_total_g']:.0f} g common basis (soft limit 180) | roof {N['roof_ground_mm']:.0f} mm, length {N['length_mm']:.0f} mm | lens {ch['camera']['lens_ground_mm']:.0f} mm above the ground" + extra]
    if cam["points_inside_view"] == 0:
        L.append(f"camera 120 x 80: clear, margins top/bottom/side {cam['top_margin_deg']}/{cam['bottom_margin_deg']}/{cam['side_margin_deg']} deg (need 5)")
    else:
        L.append(f"camera 120 x 80: hood band {cam['bottom_band_deg']:.1f} deg = {100 * cam['bottom_band_fraction_of_rows']:.0f} % of rows; 62 x 49 lens: {cm2['bottom_band_deg']:.1f} deg = {100 * cm2['bottom_band_fraction_of_rows']:.0f} %")
    sw = f"smoke sweep failed astra {S['failed']}/{S['cases']} (min {S['min_eff_mm']} mm)"
    for v in ("fable", "roll4"):
        p = os.path.join(folder, "variant_" + v, "checks.json")
        if os.path.exists(p):
            s2 = json.load(open(p))["checks"]["impactor_summary"]; sw += f", {v} {s2['failed']}/{s2['cases']} (min {s2['min_eff_mm']})"
    L.append(sw + f" | tyre envelope {ch['steering_suspension']['tyre_envelope_min_mm']} mm (need 5)")
    L.append(f"vents cut: intake {ch['vents']['intake_cm2']} cm2, exhaust {ch['vents']['exhaust_cm2']} cm2 (+ open floor, + camera slot; target 60 / 60)")
    return L


D = os.path.join(HERE, "D")
ROWS = [
    ("D  Faceted wedge inspired by a Cybertruck  |  ROUND 5  |  camera moved down into the front light bar (new low bracket); finish: steel-grey print, dark glass, light strips",
     [os.path.join(D, "renders", f"fable_D_{v}.png") for v in VIEWS], None, lambda: label(D)),
    ("D as a bare one-colour grey print (no paint)  |  D on the fable-set car (plate 60 mm)  |  D from above",
     [os.path.join(D, "renders", "fable_bare_D_front34.png"), os.path.join(D, "renders", "fable_bare_D_side.png"), os.path.join(D, "renders", "fable_bare_D_rear34.png"),
      os.path.join(D, "variant_fable", "renders", "fable_D_side.png"), os.path.join(D, "renders", "fable_D_top.png")], None, lambda: []),
    ("A  Compact two-box 4x4  |  round 4  |  camera moved behind the windshield top", [os.path.join(R4, "A", "renders", f"fable_A_{v}.png") for v in VIEWS], None, lambda: label(os.path.join(R4, "A"))),
    ("B  Kombi  |  round 4  |  no hardware change", [os.path.join(R4, "B", "renders", f"fable_B_{v}.png") for v in VIEWS], None, lambda: label(os.path.join(R4, "B"))),
    ("Astra C4  Supercar wedge  |  round 3 (rejected by Astra as a supercar); Astra's own rig, side view rescaled to the common scale, seen from the right",
     [os.path.join(AS, "C4", f"astra_C4_{v}.png") for v in VIEWS], {1: 547.0 / 479.0},
     lambda: ["mass 294 g (solid-CAD upper estimate) | camera where it is (lens 135 mm)", "camera 120 x 80: clear, margin 6.0 deg nominal (alternate camera poses fail)",
              "wheel gap 4.57 mm (fails 5); no full sweep", "vents: intake 59.8 cm2, exhaust 66.5 cm2"]),
]
pad = 8; lab_h = 92; title_h = 60
W = 5 * WT + 6 * pad; H = title_h + len(ROWS) * (HT + lab_h + pad) + 30
sheet = Image.new("RGB", (W, H), (238, 239, 243)); d = ImageDraw.Draw(sheet)
d.text((pad, 8), "PiRacer bodywork, round 5 (Fable 5.2, 2026-11-10): a body inspired by a Cybertruck (D), beside round 4's A and B and Astra's wedge. Merged car model v3 (astra set).", fill=(15, 20, 40), font=font(19, True))
d.text((pad, 36), "Columns: front 3/4, side (orthographic, SAME SCALE in every row), rear 3/4, front, what the camera sees (pinhole 120 x 80 deg). CAD concepts only: nothing printed, nothing verified on the real car. No logos or lettering.", fill=(60, 60, 70), font=font(14))
y = title_h
for title, paths, resc, lab in ROWS:
    for i, p in enumerate(paths):
        sheet.paste(tile(p, (resc or {}).get(i)), (pad + i * (WT + pad), y))
    yy = y + HT + 4
    d.text((pad, yy), title, fill=(10, 30, 90) if title.startswith("D") else (40, 40, 50), font=font(16, True)); yy += 22
    for l in lab():
        d.text((pad, yy), l, fill=(25, 25, 30), font=font(13)); yy += 16
    y += HT + lab_h + pad
d.text((pad, H - 24), "Masses: PETG 1.27 g/cm3, 4 perimeters, 4+4 skins, 20 % infill, + 11.44 g hardware. Sweeps: 40 mm sphere, 15 mm edge, flat walls; Pi / HAT / camera kept >= 5 mm (10 mm from above).", fill=(60, 60, 70), font=font(13))
out = os.path.join(HERE, "cybertruck_sheet.png"); sheet.save(out); print("wrote", out, sheet.size)
