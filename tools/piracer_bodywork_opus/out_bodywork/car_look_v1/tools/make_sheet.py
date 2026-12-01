"""concepts_sheet.png + summary.json: every concept's front 3/4 and side renders (same cameras, same scale, same lighting) with the
numbers that matter. Plain python3 + PIL:  python3 tools/make_sheet.py   (from out_bodywork/car_look_v1)"""
import os, json
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.dirname(HERE)
FB = "/usr/share/fonts/noto/NotoSans-Bold.ttf"; FR = "/usr/share/fonts/noto/NotoSans-Regular.ttf"


def load(cid, v):
    p = os.path.join(OUT, cid, f"checks_{v}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def cam_txt(r):
    c = r["camera"]
    if r["family"] == "H":
        return f"hood band {c['hood_band_deg']:.1f} deg (limit 10), clear {c['margin_outside_band_deg']:.1f} deg above it"
    return f"view clear, margin {c['min_margin_deg_all']:.1f} deg (need 5)"


def summary_row(cid):
    a = load(cid, "astra")
    if a is None:
        return None
    row = dict(id=cid, name=a["name"], family=a["family"], mass_g=a["mass_common_basis_g"], plastic_g=a["plastic_g"],
               parts=len(a["parts"]), fits=all(p["fits_180"] for p in a["parts"].values()), camera=a.get("camera"), vents=a.get("vents"))
    for v in ("astra", "roll4", "fable"):
        r = load(cid, v)
        if r and "sweep_smoke" in r:
            row[f"sweep_{v}"] = f"{r['sweep_smoke']['cases'] - r['sweep_smoke']['failed']}/{r['sweep_smoke']['cases']}"
            row[f"arch_{v}"] = r["arches"]["strict_tyre_min_mm"]
            row[f"cam_{v}"] = r["camera"]
            row[f"worst_{v}"] = r["sweep_smoke"]["worst"]
    vi = a.get("vents") or {}
    row["intake_cm2"] = round(sum(v[0] for v in vi.values() if v[1] == "intake") / 100, 1)
    row["exhaust_cm2"] = round(sum(v[0] for v in vi.values() if v[1] == "exhaust") / 100, 1)
    return row


def main():
    ids = sorted(d for d in os.listdir(OUT) if os.path.isdir(os.path.join(OUT, d)) and d[:1] in "CH" and len(d) <= 3)
    order = json.load(open(os.path.join(OUT, "ranking.json")))["order"] if os.path.exists(os.path.join(OUT, "ranking.json")) else ids
    ids = [i for i in order if i in ids] + [i for i in ids if i not in order]
    rows = [r for r in (summary_row(i) for i in ids) if r]
    json.dump(rows, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    tw, th = 700, 500; cap = 160
    cols = 2
    n = len(rows); nr = (n + cols - 1) // cols
    W = cols * 2 * tw + (cols + 1) * 20; H = 110 + nr * (th + cap + 20) + 60
    sheet = Image.new("RGB", (W, H), (238, 239, 242))
    d = ImageDraw.Draw(sheet)
    f0 = ImageFont.truetype(FB, 44); f1 = ImageFont.truetype(FB, 30); f2 = ImageFont.truetype(FR, 23)
    d.text((24, 22), "PiRacer car-look concepts (Opus, round 3): same cameras, same scale, same light; rank order", fill=(20, 20, 26), font=f0)
    for k, r in enumerate(rows):
        cx = 20 + (k % cols) * (2 * tw + 20); cy = 110 + (k // cols) * (th + cap + 20)
        for j, v in enumerate(("front34", "side")):
            p = os.path.join(OUT, r["id"], f"opus_{r['id']}_{v}.png")
            if os.path.exists(p):
                im = Image.open(p).convert("RGB").resize((tw, th), Image.LANCZOS)
                sheet.paste(im, (cx + j * tw, cy))
        d.rectangle([cx, cy + th, cx + 2 * tw, cy + th + cap], fill=(255, 255, 255))
        d.text((cx + 14, cy + th + 6), f"#{k + 1}  {r['id']}  {r['name']}   (Family {r['family']})", fill=(15, 15, 20), font=f1)
        l1 = f"mass {r['mass_g']:.0f} g common basis (soft limit 180) | {r['parts']} parts, all <= 180 mm: {'yes' if r['fits'] else 'NO'} | {cam_txt(load(r['id'], 'astra'))}"
        sw = " / ".join(f"{v} {r.get('sweep_' + v, '-')}" for v in ("astra", "roll4", "fable"))
        ar = " / ".join(f"{r.get('arch_' + v, '-')}" for v in ("astra", "roll4", "fable"))
        l2 = f"smoke sweep passed {sw}"
        l3 = f"tyre envelope clearance {ar} mm (need 5) | cut vents in {r['intake_cm2']} / out {r['exhaust_cm2']} cm2"
        d.text((cx + 14, cy + th + 50), l1, fill=(40, 40, 48), font=f2)
        d.text((cx + 14, cy + th + 84), l2, fill=(40, 40, 48), font=f2)
        d.text((cx + 14, cy + th + 118), l3, fill=(40, 40, 48), font=f2)
    d.text((24, H - 46), "Renders: Cycles CPU on the real car model (merged model v3, astra dimension set). Numbers: tools/checks.py (CAD screens, not tests). Sweeps: astra / roll4 / fable cars.",
           fill=(60, 60, 70), font=f2)
    sheet.save(os.path.join(OUT, "concepts_sheet.png"))
    print("SHEET", os.path.join(OUT, "concepts_sheet.png"), sheet.size, len(rows), "concepts")


if __name__ == "__main__":
    main()
