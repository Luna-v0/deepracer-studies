"""Two-panel composites (Fable | Astra) for every view and set, plus one contact sheet per set.

    python3 -I scripts/composites.py
Reads renders/{A,B}/{fable,astra}_{view}.png and renders/rig.json (the camera rig in base_link mm). Every number drawn
comes from the two piracer_params.yaml files through scripts/params.py. Scale bars: orthographic views use the shared
4 px/mm; perspective views show 50 mm at the depth of the aim point (perspective scale changes with depth).
Writes composites/{A,B}_{view}.jpg and composites/contact_{A,B}.jpg.
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from params import load_params          # noqa: E402

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "composites"); os.makedirs(OUT, exist_ok=True)
FONT = "/usr/share/fonts/noto/NotoSans-Regular.ttf"; FONTB = "/usr/share/fonts/noto/NotoSans-SemiBold.ttf"
COL = {"fable": (240, 130, 30), "astra": (70, 140, 245)}          # label colours on the renders (dark backgrounds)
CAPTION = {"fable": "Fable (Claude)", "astra": "GPT-6-Astra (Codex)"}
SETNAME = {"A": "A: complete, each model as delivered (assembly, electronics, cables)",
           "B": "B: geometry only (chassis, wheels, deck plates and upright, camera module)"}
VIEWNAME = {"iso": "front-left 3/4, perspective 50 mm lens", "side": "side, orthographic, from the left",
            "front": "front, orthographic, from ahead", "top": "top, orthographic, from above (front to the left)",
            "rear": "low rear-right 3/4, perspective 50 mm lens"}
VIEWS = ("iso", "side", "front", "top", "rear")
GAP = 14; HEAD = 64; CAP = 46; FOOT = 40


def font(sz, bold=False): return ImageFont.truetype(FONTB if bold else FONT, sz)


class Cam:
    def __init__(self, r):
        self.r = r; self.W, self.H = r["res"]
        self.R = np.array([r["right"], r["up"], r["forward"]]); self.loc = np.array(r["loc_mm"])

    def px(self, p):
        q = self.R @ (np.asarray(p, float) - self.loc)          # (right, up, forward) in mm
        if self.r["type"] == "ORTHO":
            c = self.R @ (np.array(self.r["centre_mm"]) - self.loc)
            return self.W / 2 + (q[0] - c[0]) * self.r["ppmm"], self.H / 2 - (q[1] - c[1]) * self.r["ppmm"]
        f = self.r["lens_mm"] / self.r["sensor_width_mm"] * self.W
        return self.W / 2 + f * q[0] / q[2], self.H / 2 - f * q[1] / q[2]

    def px_per_mm_at(self, p):
        if self.r["type"] == "ORTHO": return self.r["ppmm"]
        q = self.R @ (np.asarray(p, float) - self.loc); return self.r["lens_mm"] / self.r["sensor_width_mm"] * self.W / q[2]


def text_box(d, xy, txt, fill, f, bg=(20, 20, 20, 190), anchor="l"):
    x, y = xy; tw = d.textlength(txt, font=f); h = f.size + 6
    if anchor == "r": x -= tw
    if anchor == "c": x -= tw / 2
    d.rectangle([x - 4, y - 2, x + tw + 4, y + h - 2], fill=bg); d.text((x, y), txt, fill=fill, font=f)
    return x, x + tw


def dashed_h(d, x0, x1, y, fill, w=2, dash=10, gap=7):
    x = x0
    while x < x1:
        d.line([(x, y), (min(x + dash, x1), y)], fill=fill, width=w); x += dash + gap


def dim_line(d, a, b, fill, w=2, tick=7):
    """Dimension line a-b with end ticks perpendicular to it."""
    a, b = np.array(a, float), np.array(b, float); u = (b - a) / max(np.linalg.norm(b - a), 1e-6); n = np.array([-u[1], u[0]])
    d.line([tuple(a), tuple(b)], fill=fill, width=w)
    for p in (a, b): d.line([tuple(p - n * tick), tuple(p + n * tick)], fill=fill, width=w)


def annotate(im, model, view, cam, P):
    """Dimension ticks from the params files, drawn in the model's own render (orthographic views only)."""
    d = ImageDraw.Draw(im, "RGBA"); p = P[model]; c = COL[model] + (255,); f = font(19, True)
    W, H = im.size
    if view in ("side", "front"):
        for key, lab in (("plate_top_z", "plate top"), ("lens_z", "lens")):
            z = p[key]; _, y = cam.px((p["lens_x"], 0, z)) if view == "side" else cam.px((0, 0, z))
            dashed_h(d, 0, W, y, c, w=2)
            text_box(d, (W - 8, y - 29), f"{lab} z = {z:.1f} mm", c, f, anchor="r")
        lx, ly = cam.px((p["lens_x"], p["lens_y"], p["lens_z"]))
        d.ellipse([lx - 9, ly - 9, lx + 9, ly + 9], outline=c, width=3); d.line([(lx - 14, ly), (lx + 14, ly)], fill=c, width=2)
        d.line([(lx, ly - 14), (lx, ly + 14)], fill=c, width=2)
    if view == "side":
        x0, y0 = cam.px((0, 0, 0)); d.line([(x0, y0 - 10), (x0, y0 + 18)], fill=c, width=3)
        text_box(d, (x0, y0 + 22), "x = 0 (rear axle)", c, font(17, True), anchor="c")
        x1, _ = cam.px((p["wheelbase"], 0, 0)); d.line([(x1, y0 - 10), (x1, y0 + 18)], fill=c, width=3)
        text_box(d, (x1, y0 + 22), f"wheelbase {p['wheelbase']:.1f}", c, font(17, True), anchor="c")
    if view == "front":
        L = p["wheelbase"]; T = p["track_front"]; w = p["tyre_width"]
        for s in (1, -1):   # tyre width under each front tyre, from the yaml (tyre centre plane +- w/2)
            a = cam.px((L, s * T / 2 - w / 2, -5)); b = cam.px((L, s * T / 2 + w / 2, -5)); dim_line(d, a, b, c)
        text_box(d, cam.px((L, T / 2, -7.5)), f"tyre {w:.1f}", c, font(17, True), anchor="c")
        text_box(d, cam.px((L, -T / 2, -7.5)), f"tyre {w:.1f}", c, font(17, True), anchor="c")
        a = cam.px((L, -T / 2, -14)); b = cam.px((L, T / 2, -14)); dim_line(d, a, b, c)
        for s in (1, -1):
            xa, ya = cam.px((L, s * T / 2, -14)); xb, yb = cam.px((L, s * T / 2, 30)); d.line([(xa, ya), (xb, yb)], fill=c[:3] + (150,), width=1)
        text_box(d, cam.px((L, 0, -16.5)), f"front track {T:.1f} (tyre centres)", c, font(17, True), anchor="c")
    if view == "top":
        for x, key, lab, off in ((0.0, "track_rear", "rear track", -40.0), (p["wheelbase"], "track_front", "front track", 42.0)):
            T = p[key]; w = p["tyre_width"]; xo = x + off
            a = cam.px((xo, -T / 2, 0)); b = cam.px((xo, T / 2, 0)); dim_line(d, a, b, c)
            for s in (1, -1):
                d.line([cam.px((x, s * T / 2, 0)), cam.px((xo, s * T / 2, 0))], fill=c[:3] + (150,), width=1)
            # label above the car (image top, beyond the car's right-side tyres), with a leader down to the dimension line
            lab_txt = f"{lab} {T:.1f} (tyre centres)"; fl = font(17, True); tw = d.textlength(lab_txt, font=fl)
            ax, ay = a; tx = min(max(ax - tw / 2, 10), W - tw - 10)
            d.line([(ax, 40), (ax, ay)], fill=c[:3] + (150,), width=1)
            text_box(d, (tx, 14), lab_txt, c, fl)
            # tyre width on the car's left tyre of that axle (outer face to inner face)
            yi, yo = T / 2 - w / 2, T / 2 + w / 2; xw = x + (off * 0.55)
            dim_line(d, cam.px((xw, yi, 0)), cam.px((xw, yo, 0)), c)
            tx, ty = cam.px((xw, yo + 4, 0)); text_box(d, (tx, ty), f"tyre {w:.1f}", c, font(17, True), anchor="c")
    return im


def scale_bar(im, cam, view):
    d = ImageDraw.Draw(im, "RGBA"); W, H = im.size
    target = (100.0, 0.0, 62.0)
    k = cam.px_per_mm_at(target); L = 50 * k; x0 = 22; y0 = H - 30
    txt = "50 mm" if cam.r["type"] == "ORTHO" else "50 mm at the aim point"
    tw = d.textlength(txt, font=font(16, True))
    d.rectangle([x0 - 8, y0 - 30, x0 + max(L, tw) + 8, y0 + 14], fill=(255, 255, 255, 215))
    d.line([(x0, y0), (x0 + L, y0)], fill=(0, 0, 0), width=3)
    for i in range(6):
        xx = x0 + i * 10 * k; d.line([(xx, y0 - (8 if i in (0, 5) else 5)), (xx, y0)], fill=(0, 0, 0), width=2)
    d.text((x0, y0 - 29), txt, fill=(0, 0, 0), font=font(16, True))


def pair(SET, view, rig, P):
    cam = Cam(rig[view]); ims = {}
    for m in ("fable", "astra"):
        im = Image.open(os.path.join(ROOT, "renders", SET, f"{m}_{view}.png")).convert("RGB")
        if view in ("side", "front", "top"): im = annotate(im, m, view, cam, P)
        scale_bar(im, cam, view); ims[m] = im
    W, H = ims["fable"].size
    out = Image.new("RGB", (2 * W + 3 * GAP, HEAD + CAP + H + FOOT + GAP), (255, 255, 255)); d = ImageDraw.Draw(out)
    d.text((GAP, 10), f"Set {SETNAME[SET]}", fill=(20, 20, 20), font=font(26, True))
    d.text((GAP, 40), f"{VIEWNAME[view]}. Same camera, lights and scale for both; ground grid 10 mm / 50 mm.", fill=(70, 70, 70), font=font(18))
    for i, m in enumerate(("fable", "astra")):
        x = GAP + i * (W + GAP)
        d.text((x + 4, HEAD + 6), CAPTION[m], fill=tuple(int(0.8 * a) for a in COL[m]), font=font(30, True))
        out.paste(ims[m], (x, HEAD + CAP))
    foot = ("Ticks and labels: values from each model's piracer_params.yaml (Fable's plate top and lens via its build formulas)."
            if view in ("side", "front", "top") else "Scale bar is exact only at the depth of the aim point (x 100, y 0, z 62 mm).")
    d.text((GAP, HEAD + CAP + H + 8), foot, fill=(70, 70, 70), font=font(18))
    return out


def contact(SET, pairs):
    w = 2000; rows = []
    for v in VIEWS:
        im = pairs[v]; rows.append(im.resize((w, int(im.height * w / im.width)), Image.LANCZOS))
    H = sum(r.height for r in rows) + 70
    sheet = Image.new("RGB", (w, H), (255, 255, 255)); d = ImageDraw.Draw(sheet)
    d.text((14, 12), f"PiRacer models side by side, set {SETNAME[SET]}", fill=(10, 10, 10), font=font(30, True))
    y = 70
    for r in rows: sheet.paste(r, (0, y)); y += r.height
    return sheet


def main():
    rig = json.load(open(os.path.join(ROOT, "renders", "rig.json")))["rig"]
    P = {m: load_params(m) for m in ("fable", "astra")}
    for SET in ("A", "B"):
        pairs = {}
        for v in VIEWS:
            pairs[v] = pair(SET, v, rig, P); pairs[v].save(os.path.join(OUT, f"{SET}_{v}.jpg"), quality=90)
        contact(SET, pairs).save(os.path.join(OUT, f"contact_{SET}.jpg"), quality=86)
        print("set", SET, "done")


if __name__ == "__main__":
    main()
