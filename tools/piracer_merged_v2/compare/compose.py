"""Three-panel composites (Fable | GPT-6-Astra | Merged) for every rig view, a contact sheet, and the labelled exploded view.

    python3 -I compare/compose.py
Reads: ../piracer_compare/renders/A/{fable,astra}_{iso,side,top,rear}.png (the matched renders already made with this rig),
       compare/renders/{fable,astra}_{closeup_L,closeup_R}.png and compare/renders/merged_*.png (rendered by render_rig.py),
       out/renders/stage_2_exploded_cabled.png + .labels.json (from build_merged.py --mode finish).
Writes: compare/composites/{view}.jpg, compare/composites/contact.jpg, compare/composites/exploded_labelled.png.
"""
import json
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CMP = os.path.join(os.path.dirname(ROOT), "piracer_compare", "renders", "A")
REN = os.path.join(HERE, "renders")
OUT = os.path.join(HERE, "composites")
os.makedirs(OUT, exist_ok=True)
FONT = "/usr/share/fonts/noto/NotoSans-Regular.ttf"
FONTB = "/usr/share/fonts/noto/NotoSans-SemiBold.ttf"
COL = {"fable": (240, 130, 30), "astra": (70, 140, 245), "merged": (40, 170, 90)}
CAPTION = {"fable": "Fable (Claude), 10-18", "astra": "GPT-6-Astra (Codex), 10-22", "merged": "Merged (Astra geometry + Fable cabling)"}
VIEWNAME = {"iso": "front-left 3/4, perspective 50 mm lens", "side": "side, orthographic, from the left", "top": "top, orthographic, from above (front to the left)",
            "rear": "low rear-right 3/4, perspective 50 mm lens", "closeup_L": "close-up from the left-rear: HAT, ESC lead, balance lead and VIN, tail LED",
            "closeup_R": "close-up from the right-rear: HAT, servo lead, USB end, CSI ribbon"}
VIEWS = ("iso", "side", "top", "rear", "closeup_L", "closeup_R")
GAP = 14
HEAD = 64
CAP = 44
FOOT = 36


def font(sz, bold=False):
    return ImageFont.truetype(FONTB if bold else FONT, sz)


def src(model, view):
    if model == "merged" or view.startswith("closeup"):
        return os.path.join(REN, f"{model}_{view}.png")
    return os.path.join(CMP, f"{model}_{view}.png")


def scale_bar(im, view, rig):
    r = rig[view]
    d = ImageDraw.Draw(im, "RGBA")
    W, H = im.size
    if r["type"] == "ORTHO":
        k = r["ppmm"]
        txt = "50 mm"
    else:
        # perspective: px per mm at the aim point depth
        import numpy as np
        R = np.array([r["right"], r["up"], r["forward"]])
        q = R @ (np.array(r["target_mm"]) - np.array(r["loc_mm"]))
        k = r["lens_mm"] / r["sensor_width_mm"] * W / q[2]
        txt = "50 mm at the aim point"
    L = 50 * k
    x0, y0 = 22, H - 30
    tw = d.textlength(txt, font=font(16, True))
    d.rectangle([x0 - 8, y0 - 30, x0 + max(L, tw) + 8, y0 + 14], fill=(255, 255, 255, 215))
    d.line([(x0, y0), (x0 + L, y0)], fill=(0, 0, 0), width=3)
    for i in range(6):
        xx = x0 + i * 10 * k
        d.line([(xx, y0 - (8 if i in (0, 5) else 5)), (xx, y0)], fill=(0, 0, 0), width=2)
    d.text((x0, y0 - 29), txt, fill=(0, 0, 0), font=font(16, True))


def triple(view, rig):
    ims = {}
    for m in ("fable", "astra", "merged"):
        im = Image.open(src(m, view)).convert("RGB")
        scale_bar(im, view, rig)
        ims[m] = im
    W, H = ims["merged"].size
    out = Image.new("RGB", (3 * W + 4 * GAP, HEAD + CAP + H + FOOT + GAP), (255, 255, 255))
    d = ImageDraw.Draw(out)
    d.text((GAP, 10), f"PiRacer models: {VIEWNAME[view]}", fill=(20, 20, 20), font=font(26, True))
    d.text((GAP, 40), "Same camera, lights, grid and scale for all three (piracer_compare rig). Fable's scene is mm, the other two metres; base_link frame.", fill=(70, 70, 70), font=font(18))
    for i, m in enumerate(("fable", "astra", "merged")):
        x = GAP + i * (W + GAP)
        d.text((x + 4, HEAD + 6), CAPTION[m], fill=tuple(int(0.8 * a) for a in COL[m]), font=font(26, True))
        out.paste(ims[m], (x, HEAD + CAP))
    foot = "Merged: Astra's geometry, materials and fitted dimensions (dispute_set astra); Pi transverse on the plate's three holes; cables through the plate slots to their connectors; tub wiring per photos #9 #14 #15 #16."
    d.text((GAP, HEAD + CAP + H + 6), foot, fill=(70, 70, 70), font=font(17))
    return out


def contact(pairs):
    w = 2400
    rows = [pairs[v].resize((w, int(pairs[v].height * w / pairs[v].width)), Image.LANCZOS) for v in VIEWS]
    H = sum(r.height for r in rows) + 70
    sheet = Image.new("RGB", (w, H), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    d.text((14, 12), "PiRacer: Fable | GPT-6-Astra | Merged, matched renders (2026-10-22)", fill=(10, 10, 10), font=font(30, True))
    y = 70
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    return sheet


def exploded():
    path = os.path.join(ROOT, "out", "renders", "stage_2_exploded_cabled.png")
    if not os.path.exists(path):
        print("no exploded render yet")
        return
    im = Image.open(path).convert("RGB")
    labels = json.load(open(path.replace(".png", ".labels.json")))
    W, H = im.size
    margin = 900
    out = Image.new("RGB", (W + 2 * margin, H + 80), (248, 248, 248))
    out.paste(im, (margin, 60))
    d = ImageDraw.Draw(out, "RGBA")
    d.text((margin, 14), "Merged model, exploded along z with every cable re-routed between the lifted parts (anchor-relative routing); cable ends ringed", fill=(20, 20, 20), font=font(24, True))
    f = font(19)
    labels = [l for l in labels if 0 <= l["x"] <= W and 0 <= l["y"] <= H]
    left = sorted([l for l in labels if l["x"] < W / 2], key=lambda l: l["y"])
    right = sorted([l for l in labels if l["x"] >= W / 2], key=lambda l: l["y"])

    import textwrap

    def place(group, side):
        n = len(group)
        if not n:
            return
        ys = [80 + i * (H - 60) / max(n - 1, 1) for i in range(n)] if n > 1 else [H / 2]
        for l, ty in zip(group, ys):
            px, py = margin + l["x"], 60 + l["y"]
            lines = textwrap.wrap(l["text"], 46)
            tw = max(d.textlength(t, font=f) for t in lines)
            tx = (margin - 16 - tw) if side == "L" else (margin + W + 16)
            d.line([(px, py), (tx + (tw if side == "L" else 0), ty + 12)], fill=(30, 30, 30, 200), width=1)
            d.ellipse([px - 5, py - 5, px + 5, py + 5], outline=(200, 30, 30), width=2)
            for k in ("end0", "end1"):
                if k in l:
                    ex, ey = margin + l[k][0], 60 + l[k][1]
                    d.ellipse([ex - 7, ey - 7, ex + 7, ey + 7], outline=(20, 90, 220), width=2)
            for k, t in enumerate(lines):
                d.text((tx, ty + k * 24), t, fill=(20, 20, 20), font=f)
    place(left, "L")
    place(right, "R")
    out.save(os.path.join(OUT, "exploded_labelled.png"))
    print("exploded_labelled.png")


def main():
    rig = json.load(open(os.path.join(REN, "rig_merged.json")))["rig"]
    pairs = {}
    for v in VIEWS:
        try:
            pairs[v] = triple(v, rig)
            pairs[v].save(os.path.join(OUT, f"{v}.jpg"), quality=90)
            print(v)
        except FileNotFoundError as e:
            print("skip", v, e)
    if len(pairs) == len(VIEWS):
        contact(pairs).save(os.path.join(OUT, "contact.jpg"), quality=86)
        print("contact.jpg")
    exploded()


if __name__ == "__main__":
    main()
