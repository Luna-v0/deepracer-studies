"""real_car_sheet.png: the two round-4 concepts beside the best round-3 ones. Side views are all at the same scale (orthographic, 0.40 m
across 1400 px; Astra's side render is rescaled by 547/479, measured on the wheel centres). Plain python + PIL.
Usage: python3 make_sheet.py"""
import os, json
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__))
T = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))          # .../tools
F3 = os.path.join(os.path.dirname(HERE), "car_look_v1")
OP = os.path.join(T, "piracer_bodywork_opus", "out_bodywork", "car_look_v1")
AS = os.path.join(T, "piracer_bodywork_astra", "out_bodywork", "car_look_v1")
VIEWS = ["front34", "side", "rear34", "front", "pov"]
WT = 452; HT = int(WT * 1000 / 1400)
FONT = next((c for c in ("/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf") if os.path.exists(c)), None)
FONTB = FONT.replace("DejaVuSans.ttf", "DejaVuSans-Bold.ttf") if FONT and os.path.exists(FONT.replace("DejaVuSans.ttf", "DejaVuSans-Bold.ttf")) else FONT


def font(sz, bold=False):
    try:
        return ImageFont.truetype(FONTB if bold else FONT, sz)
    except Exception:
        return ImageFont.load_default()


def tile(path, rescale=None):
    if not path or not os.path.exists(path):
        im = Image.new("RGB", (WT, HT), (225, 226, 230)); ImageDraw.Draw(im).text((10, 10), "not available", fill=(90, 90, 90), font=font(13)); return im
    im = Image.open(path).convert("RGB")
    if rescale:
        w, h = im.size; im2 = im.resize((int(w * rescale), int(h * rescale)), Image.LANCZOS)
        l = (im2.width - w) // 2; t = (im2.height - h) // 2 + int(0.06 * h)
        im = im2.crop((l, t, l + w, t + h))
    if abs(im.width / im.height - 1.4) > 0.02:        # POV tiles: letterbox onto the tile
        bg = Image.new("RGB", (WT, HT), (238, 239, 243)); s = min(WT / im.width, HT / im.height)
        r = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS); bg.paste(r, ((WT - r.width) // 2, (HT - r.height) // 2)); return bg
    return im.resize((WT, HT), Image.LANCZOS)


def mine(cid):
    R = json.load(open(os.path.join(HERE, cid, "checks.json"))); ch = R["checks"]
    mc = json.load(open(os.path.join(HERE, cid, "mass_common.json")))["_total"] if os.path.exists(os.path.join(HERE, cid, "mass_common.json")) else None
    cam = ch["camera"]["pin120x80"]; cm2 = ch["camera"]["cm2_62x49"]; S = ch["impactor_summary"]; N = R["notes"]
    var = []
    for v in ("fable", "roll4"):
        p = os.path.join(HERE, cid, "variant_" + v, "checks.json")
        if os.path.exists(p):
            c2 = json.load(open(p))["checks"]; var.append((v, c2["impactor_summary"], c2["camera"]["pin120x80"], c2["steering_suspension"]))
    L = []
    mass = f"mass {mc['common_basis_total_g']:.0f} g common basis" if mc else f"mass {ch['mass']['body_plus_hardware_solid_g']:.0f} g solid basis"
    L.append(f"{mass} (soft limit 180) | {len([k for k in ch['parts'] if k != 'CAM_BRACKET'])} body parts, all <= 180 mm: {all(p['fits_180'] for p in ch['parts'].values())}"
             f" | roof {N['roof_ground_mm']:.0f} mm, length {N['length_mm']:.0f} mm")
    if cam["points_inside_view"] == 0:
        L.append(f"camera 120 x 80: clear, margins top/bottom/side {cam['top_margin_deg']}/{cam['bottom_margin_deg']}/{cam['side_margin_deg']} deg (need 5); no hardware change")
    else:
        L.append(f"camera 120 x 80: hood band {cam['bottom_band_deg']:.1f} deg = {100 * cam['bottom_band_fraction_of_rows']:.0f} % of image rows (round-3 limit was 10 deg); "
                 f"62 x 49 lens: {cm2['bottom_band_deg']:.1f} deg = {100 * cm2['bottom_band_fraction_of_rows']:.0f} % of rows")
    sw = f"smoke sweep failed astra {S['failed']}/{S['cases']} (min {S['min_eff_mm']} mm)"
    for v, s2, c2, st in var:
        sw += f", {v} {s2['failed']}/{s2['cases']} (min {s2['min_eff_mm']})"
    L.append(sw + f" | tyre envelope {ch['steering_suspension']['tyre_envelope_min_mm']} mm (need 5)")
    L.append(f"vents cut: intake {ch['vents']['intake_cm2']} cm2, exhaust {ch['vents']['exhaust_cm2']} cm2 (+ open floor, + camera aperture; target 60 / 60)")
    return L


ROWS = [
    ("A", "A  Compact two-box 4x4 (Suzuki Jimny / Fiat Panda 4x4 class)  |  ROUND 4, recommended  |  needs the camera moved behind the windshield top (new bracket)",
     lambda v: os.path.join(HERE, "A", "renders", f"fable_A_{v}.png"), None, None),
    ("B", "B  Kombi (VW T2 class cab-over)  |  ROUND 4, alternative  |  no hardware change, camera view clear",
     lambda v: os.path.join(HERE, "B", "renders", f"fable_B_{v}.png"), None, None),
    ("H2", "Fable H2  Boxy off-roader  |  round 3 (Fable's pick)", lambda v: os.path.join(F3, "H2", "renders", f"fable_H2_{v}.png"), None,
     ["mass 400 g common basis | 7 parts | roof 167 mm", "camera 120 x 80: hood band 8.8 deg by its own check; 9.9 deg = 15.4 % of rows in the Genesis camera test",
      "full sweep 0/64 failed (min 11.0 mm; round-3 harness with dressed cable sets) | tyre envelope 5.0 mm", "vents cut: intake 19.5 cm2, exhaust 129.3 cm2"]),
    ("C1", "Fable C1  Kei microbus  |  round 3 (clear-view fallback)", lambda v: os.path.join(F3, "C1", "renders", f"fable_C1_{v}.png"), None,
     ["mass 370 g common basis | 7 parts | roof 167 mm", "camera 120 x 80: clear, margin 5.45 deg side / 5.69 bottom", "smoke sweep 0/18 failed (min 6.8 mm) | tyre envelope 5.0 mm",
      "vents cut: intake 30.4 cm2, exhaust 140.5 cm2"]),
    ("OC3", "Opus C3  Compact hatch, two-tone roof  |  round 3 (Opus's first rank); perspective views in Opus's own rig", lambda v: os.path.join(OP, "C3", f"opus_C3_{v}.png"), None,
     ["mass 294 g common basis | 6 parts", "camera 120 x 80: clear, margin 5.8 deg (fails on the fable-set car: 1.3 deg)", "smoke sweep 14/14 passed on all three cars | tyre envelope 5.7 / 0.24 (roll4) / 5.7 mm",
      "vents cut: intake 6.7 cm2, exhaust 26.1 cm2"]),
    ("AC3", "Astra C3  Cab-forward pickup  |  round 3 (Astra's first rank); Astra's own rig, side view rescaled to the common scale and seen from the right",
     lambda v: os.path.join(AS, "C3", f"astra_C3_{v}.png"), {"side": 547.0 / 479.0},
     ["mass 307 g (solid-CAD upper estimate) | 7 parts", "camera 120 x 80: clear, margin 6.0 deg (alternate camera poses fail)", "own stricter harness: 41/64 cases pass (46 on the fable car); ribbon and ESC lead intersect the shell",
      "vents: intake 59.8 cm2, exhaust 66.5 cm2"]),
]


def main():
    pad = 8; lab_h = 92; title_h = 78
    W = 5 * WT + 6 * pad
    extras = [("A as printed in one colour (no paint, no vinyl)", os.path.join(HERE, "A", "renders", "fable_A_front34_as_printed_one_colour.png")),
              ("A on the fable-set car (plate top 60 mm instead of 78)", os.path.join(HERE, "A", "variant_fable", "renders", "fable_A_side.png")),
              ("A camera view with a 62 x 49 deg lens (Camera Module 2)", os.path.join(HERE, "A", "renders", "fable_A_pov_cm2.png")),
              ("A from above", os.path.join(HERE, "A", "renders", "fable_A_top.png")),
              ("B as printed in one colour", os.path.join(HERE, "B", "renders", "fable_B_front34_as_printed_one_colour.png"))]
    H = title_h + len(ROWS) * (HT + lab_h + pad) + (HT + 30 + pad) + 34
    sheet = Image.new("RGB", (W, H), (238, 239, 243)); d = ImageDraw.Draw(sheet)
    d.text((pad, 8), "PiRacer bodywork, round 4 (Fable 5.2, 2026-11-10): \"more like a real car\". Two new concepts beside the best of round 3, on the merged car model v3 (astra set).",
           fill=(15, 20, 40), font=font(19, True))
    d.text((pad, 36), "Columns: front 3/4, side (orthographic, SAME SCALE in every row), rear 3/4, front, what the camera sees (pinhole 120 x 80 deg). CAD concepts only: nothing is printed, "
           "nothing is verified on the real car.", fill=(60, 60, 70), font=font(14))
    d.text((pad, 56), "Round-4 renders show a two-colour finish (glass, lamps, black flares = paint or vinyl on a one-colour print, white roof = a filament change); the last strip shows the bare print.",
           fill=(60, 60, 70), font=font(14))
    y = title_h
    for cid, title, pathf, resc, lab in ROWS:
        for i, v in enumerate(VIEWS):
            sheet.paste(tile(pathf(v), (resc or {}).get(v)), (pad + i * (WT + pad), y))
        yy = y + HT + 4
        d.text((pad, yy), title, fill=(10, 30, 90) if cid in ("A", "B") else (40, 40, 50), font=font(16, True)); yy += 22
        for l in (lab if lab is not None else mine(cid)):
            d.text((pad, yy), l, fill=(25, 25, 30), font=font(13)); yy += 16
        y += HT + lab_h + pad
    for i, (cap, p) in enumerate(extras):
        x = pad + i * (WT + pad)
        sheet.paste(tile(p), (x, y)); d.text((x, y + HT + 4), cap, fill=(25, 25, 30), font=font(13))
    d.text((pad, H - 26), "Masses: PETG 1.27 g/cm3, 4 perimeters, 4+4 skins, 20 % infill, + 11.44 g hardware. Sweeps: 40 mm sphere, 15 mm edge, flat walls; Pi / HAT / camera kept >= 5 mm (10 mm from the roof).",
           fill=(60, 60, 70), font=font(13))
    out = os.path.join(HERE, "real_car_sheet.png"); sheet.save(out); print("wrote", out, sheet.size)


if __name__ == "__main__":
    main()
