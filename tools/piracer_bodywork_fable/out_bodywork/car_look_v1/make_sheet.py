"""concepts_sheet.png: the four car-look concepts side by side (same renders, same scale), labelled with family, mass and the numbers
that matter. Plain python + PIL. Usage: python3 make_sheet.py [--verify]  (reads <concept>/checks.json and the renders)."""
import os, json, sys
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__))
CONCEPTS = ["C1", "C2", "H1", "H2"]
VIEWS = ["front34", "side", "rear34", "front", "pov"]
W_TILE = 460
FONT = None
for cand in ("/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf"):
    if os.path.exists(cand):
        FONT = cand; break


def font(sz):
    try:
        return ImageFont.truetype(FONT, sz) if FONT else ImageFont.load_default()
    except Exception:
        return ImageFont.load_default()


def common_mass(cid):
    """COMMON-BASIS mass from verify_exports.log (astra line) if present."""
    p = os.path.join(HERE, cid, "verify_exports.log")
    if not os.path.exists(p):
        return None
    for l in open(p):
        if l.strip().startswith("COMMON-BASIS MASS astra"):
            return l.split("=")[-1].strip()
    return None


def label_for(cid, R):
    ch = R.get("checks", {}); cv = R.get("camera_view", {}); N = R["notes"]
    fam = R["family"]; name = R["concept_name"]
    m_solid = ch.get("mass", {}).get("total_g")
    cm = common_mass(cid)
    L = [f"{cid}  {name}  (Family {fam})"]
    L.append(f"mass: common basis {cm or '-'}; solid-basis {m_solid} g" if m_solid else "mass: -")
    if fam == "C":
        L.append(f"camera: clear view, margin {cv.get('side_edge_margin_deg')}/{cv.get('bottom_edge_margin_deg')} deg (side/bottom), FOV check {'pass' if ch.get('fov', {}).get('pass_') else 'FAIL'}")
    else:
        L.append(f"camera: hood band {cv.get('hood_band_deg_of_80')} deg of the 80 ({round(100 * cv.get('hood_band_fraction_of_image_height', 0))} % of the image height), top/sides clear")
    S = ch.get("impactor_summary", {})
    L.append(f"sweep ({ch.get('mode', '-')}): {S.get('failed')} / {S.get('cases')} failed, min {S.get('min_eff_mm')} mm; tyre env {ch.get('steering_suspension', {}).get('tyre_envelope_min_mm')} mm")
    L.append(f"vents: intake {N.get('vent_intake_cm2')} cm2, exhaust {N.get('vent_exhaust_cm2')} cm2; parts {len(R['parts'])}, fit 180: {all(p['fits_180'] for p in R['parts'].values())}")
    return L


def main():
    tiles = {}
    for cid in CONCEPTS:
        rd = os.path.join(HERE, cid, "renders")
        row = []
        for v in VIEWS:
            p = os.path.join(rd, f"fable_{cid}_{v}.png")
            if os.path.exists(p):
                im = Image.open(p).convert("RGB")
                h = int(W_TILE * im.height / im.width)
                row.append(im.resize((W_TILE, h), Image.LANCZOS))
            else:
                row.append(None)
        tiles[cid] = row
    h_row = max(max((t.height for t in tiles[c] if t), default=300) for c in CONCEPTS)
    text_h = 118
    pad = 10
    Wd = pad + len(VIEWS) * (W_TILE + pad)
    Hd = 70 + len(CONCEPTS) * (h_row + text_h + pad)
    sheet = Image.new("RGB", (Wd, Hd), (236, 238, 242))
    d = ImageDraw.Draw(sheet)
    d.text((pad, 14), "PiRacer bodywork, round 3 (Fable): four car-look concepts on the merged model v3 (astra set). Same rig: front 3/4, side ortho, rear 3/4, front ortho, camera POV (120 x 80).", fill=(20, 20, 20), font=font(22))
    d.text((pad, 42), "C = camera view fully clear (5 deg margin); H = a hood band in the bottom of the image (measured). Masses on the common print basis (PETG 1.27, 4 perimeters, 4+4 skins, 20 % infill, + 11.44 g hardware).", fill=(60, 60, 60), font=font(17))
    y = 70
    for cid in CONCEPTS:
        x = pad
        for v, t in zip(VIEWS, tiles[cid]):
            if t is not None:
                sheet.paste(t, (x, y))
                d.text((x + 6, y + 4), v, fill=(255, 255, 255), font=font(16))
            else:
                d.rectangle([x, y, x + W_TILE, y + h_row], outline=(150, 150, 150))
                d.text((x + 10, y + 10), f"{v}: missing", fill=(120, 0, 0), font=font(16))
            x += W_TILE + pad
        cj = os.path.join(HERE, cid, "checks.json")
        if os.path.exists(cj):
            R = json.load(open(cj))
            ty = y + h_row + 4
            for i, line in enumerate(label_for(cid, R)):
                d.text((pad + 4, ty + i * 22), line, fill=(20, 20, 20) if i else (10, 40, 90), font=font(20 if i == 0 else 17))
        y += h_row + text_h + pad
    out = os.path.join(HERE, "concepts_sheet.png")
    sheet.save(out)
    print("wrote", out, sheet.size)


if __name__ == "__main__":
    main()
