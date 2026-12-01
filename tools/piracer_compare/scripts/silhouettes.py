"""Silhouette overlay of the two collision STLs (metres -> mm), orthographic side / front / top, on a 10 mm grid.

    python3 -I scripts/silhouettes.py
Fable orange, Astra blue, each filled at 50 % with a solid outline; ground line, base_link origin (rear-axle centre on the
ground) and both camera lens points (from the params files) marked. View directions match the renders: side from the
left (front of the car to the left), front from ahead (car's left on the image right), top from above with the front to
the left like the side view. Writes silhouettes/overlay_{side,front,top}.png and silhouettes/overlay_all.png.
"""
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from params import load_params          # noqa: E402
from stl_io import read_stl, shells     # noqa: E402

ROOT = os.path.dirname(HERE); TOOLS = os.path.dirname(ROOT)
OUT = os.path.join(ROOT, "silhouettes"); os.makedirs(OUT, exist_ok=True)
STL = {"fable": os.path.join(TOOLS, "piracer_model", "out", "piracer_collision.stl"),
       "astra": os.path.join(TOOLS, "piracer_model_astra", "out", "piracer_collision.stl")}
COL = {"fable": (232, 118, 18), "astra": (31, 104, 214)}
NAME = {"fable": "Fable (Claude)", "astra": "GPT-6-Astra (Codex)"}
PPMM = 5.0; MARGIN_L, MARGIN_B, MARGIN_T, MARGIN_R = 70, 56, 16, 16
FONT = "/usr/share/fonts/noto/NotoSans-Regular.ttf"; FONTB = "/usr/share/fonts/noto/NotoSans-SemiBold.ttf"


def font(sz, bold=False): return ImageFont.truetype(FONTB if bold else FONT, sz)


# view: (horizontal axis expression, vertical axis expression, field ranges in the plotted coordinates)
# plotted h increases to the image right, v increases upwards. side: h = -x (front left), v = z.  front: h = y, v = z.
# top: h = -x, v = -y (looking down, front to the left, car's right side at the top).
VIEWS = {
    "side": {"h": lambda p: -p[..., 0], "v": lambda p: p[..., 2], "hr": (-275, 50), "vr": (-12, 172), "hl": "x (mm, forward to the left)", "vl": "z (mm)", "hsign": -1, "vsign": 1},
    "front": {"h": lambda p: p[..., 1], "v": lambda p: p[..., 2], "hr": (-125, 125), "vr": (-12, 172), "hl": "y (mm, car's left to the right)", "vl": "z (mm)", "hsign": 1, "vsign": 1},
    "top": {"h": lambda p: -p[..., 0], "v": lambda p: -p[..., 1], "hr": (-275, 50), "vr": (-105, 105), "hl": "x (mm, forward to the left)", "vl": "y (mm, car's left down)", "hsign": -1, "vsign": -1},
}


def to_px(view, h, v):
    V = VIEWS[view]
    return MARGIN_L + (h - V["hr"][0]) * PPMM, MARGIN_T + (V["vr"][1] - v) * PPMM


def canvas_size(view):
    V = VIEWS[view]
    return int(MARGIN_L + (V["hr"][1] - V["hr"][0]) * PPMM + MARGIN_R), int(MARGIN_T + (V["vr"][1] - V["vr"][0]) * PPMM + MARGIN_B)


def mask_for(tris_mm, view):
    W, H = canvas_size(view); V = VIEWS[view]
    m = Image.new("L", (W, H), 0); d = ImageDraw.Draw(m)
    hs, vs = V["h"](tris_mm), V["v"](tris_mm)
    for th, tv in zip(hs, vs):
        pts = [to_px(view, a, b) for a, b in zip(th, tv)]
        d.polygon(pts, fill=255, outline=255)
    return m


def outline(mask, width=3):
    er = mask.filter(ImageFilter.MinFilter(width))
    return Image.fromarray(((np.array(mask) > 0) & (np.array(er) == 0)).astype(np.uint8) * 255)


def grid(view):
    W, H = canvas_size(view); V = VIEWS[view]
    im = Image.new("RGB", (W, H), (255, 255, 255)); d = ImageDraw.Draw(im)
    x0, y0 = to_px(view, V["hr"][0], V["vr"][1]); x1, y1 = to_px(view, V["hr"][1], V["vr"][0])
    for k in range(int(math.ceil(V["hr"][0] / 10)) * 10, int(V["hr"][1]) + 1, 10):
        x, _ = to_px(view, k, 0); major = k % 50 == 0
        d.line([(x, y0), (x, y1)], fill=(190, 190, 190) if major else (228, 228, 228), width=1)
        if major:
            lab = str(int(V["hsign"] * k)); tw = d.textlength(lab, font=font(15))
            d.text((x - tw / 2, y1 + 4), lab, fill=(90, 90, 90), font=font(15))
    for k in range(int(math.ceil(V["vr"][0] / 10)) * 10, int(V["vr"][1]) + 1, 10):
        _, y = to_px(view, 0, k); major = k % 50 == 0
        d.line([(x0, y), (x1, y)], fill=(190, 190, 190) if major else (228, 228, 228), width=1)
        if major:
            lab = str(int(V["vsign"] * k)); tw = d.textlength(lab, font=font(15))
            d.text((x0 - tw - 6, y - 10), lab, fill=(90, 90, 90), font=font(15))
    d.rectangle([x0, y0, x1, y1], outline=(150, 150, 150))
    d.text(((x0 + x1) / 2 - d.textlength(V["hl"], font=font(16)) / 2, y1 + 26), V["hl"], fill=(60, 60, 60), font=font(16))
    return im


def render_view(view, tris, P):
    im = grid(view).convert("RGBA"); W, H = im.size; V = VIEWS[view]
    for m in ("fable", "astra"):
        mk = mask_for(tris[m], view)
        fill = Image.new("RGBA", (W, H), COL[m] + (0,)); fill.putalpha(mk.point(lambda a: 128 if a else 0))
        im = Image.alpha_composite(im, fill)
        ol = outline(mk); line = Image.new("RGBA", (W, H), COL[m] + (0,)); line.putalpha(ol)
        im = Image.alpha_composite(im, line)
    d = ImageDraw.Draw(im)
    # ground line (z = 0) and base_link origin
    if view in ("side", "front"):
        xa, yg = to_px(view, V["hr"][0], 0); xb, _ = to_px(view, V["hr"][1], 0)
        d.line([(xa, yg), (xb, yg)], fill=(20, 20, 20), width=3)
        d.text((xa + 6, yg + 2), "ground z = 0", fill=(20, 20, 20), font=font(15))
    ox, oy = to_px(view, 0, 0)
    d.ellipse([ox - 7, oy - 7, ox + 7, oy + 7], outline=(0, 0, 0), width=2); d.line([(ox - 12, oy), (ox + 12, oy)], fill=(0, 0, 0), width=2)
    d.line([(ox, oy - 12), (ox, oy + 12)], fill=(0, 0, 0), width=2)
    d.text((ox + 10, oy - 30 if view != "top" else oy + 8), "base_link (rear axle, ground)", fill=(0, 0, 0), font=font(15))
    # lens points (and, in the side view, a 40 mm stub along each optical axis)
    for k, m in enumerate(("fable", "astra")):
        p = P[m]; lp = np.array([p["lens_x"], p["lens_y"], p["lens_z"]])
        h, v = float(V["h"](lp)), float(V["v"](lp)); x, y = to_px(view, h, v)
        c = tuple(int(0.75 * a) for a in COL[m])
        if view == "side":
            a = math.radians(p["camera_pitch_deg"]); q = lp + 30 * np.array([math.cos(a), 0, -math.sin(a)])
            x2, y2 = to_px(view, float(V["h"](q)), float(V["v"](q))); d.line([(x, y), (x2, y2)], fill=c, width=2)
        d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=(255, 255, 255), outline=c, width=3)
        d.line([(x - 9, y), (x + 9, y)], fill=c, width=1); d.line([(x, y - 9), (x, y + 9)], fill=c, width=1)
        if view == "side": txt = f"lens x {p['lens_x']:.1f}, z {p['lens_z']:.1f}"
        elif view == "front": txt = f"lens y {p['lens_y']:.1f}, z {p['lens_z']:.1f}"
        else: txt = f"lens x {p['lens_x']:.1f}, y {p['lens_y']:.1f}"
        tw = d.textlength(txt, font=font(16, True))
        tx = x + 14 if view == "front" and m == "astra" else x - tw - 14
        ty = y - 26 if (m == "astra" or view == "side") else y + 6
        if view == "top": tx, ty = x + 14, (y - 26 if m == "fable" else y + 6)
        d.rectangle([tx - 3, ty + 1, tx + tw + 3, ty + 22], fill=(255, 255, 255, 215))
        d.text((tx, ty), txt, fill=c, font=font(16, True))
    # plate tops from the params (side and front views): dashed line at the yaml value, labelled at the right edge
    if view in ("side", "front"):
        for m in ("fable", "astra"):
            z = P[m]["plate_top_z"]; xa, y = to_px(view, V["hr"][0], z); xb, _ = to_px(view, V["hr"][1], z)
            c = tuple(int(0.75 * a) for a in COL[m]); xx = xa
            while xx < xb:
                d.line([(xx, y), (min(xx + 8, xb), y)], fill=c, width=1); xx += 14
            txt = f"plate top {z:.1f}"; tw = d.textlength(txt, font=font(15))
            ty = y - 20 if m == "astra" else y + 1
            d.rectangle([xb - tw - 8, ty + 1, xb - 2, ty + 19], fill=(255, 255, 255, 215)); d.text((xb - tw - 5, ty), txt, fill=c, font=font(15))
    return im.convert("RGB")


def main():
    P = {m: load_params(m) for m in ("fable", "astra")}
    tris = {}
    for m in ("fable", "astra"):
        T = read_stl(STL[m]) * 1000.0      # metres -> mm
        tris[m] = T
        print(m, "triangles", len(T), "shells", len(shells(T)), "bbox mm", T.reshape(-1, 3).min(0).round(1), T.reshape(-1, 3).max(0).round(1))
    panels = {v: render_view(v, tris, P) for v in VIEWS}
    for v, im in panels.items(): im.save(os.path.join(OUT, f"overlay_{v}.png"))
    # combined sheet: side | front on the first row, top | legend on the second
    s, f, t = panels["side"], panels["front"], panels["top"]
    gap = 24; head = 64
    W = s.width + gap + f.width + 2 * gap; H = head + s.height + gap + t.height + gap
    sheet = Image.new("RGB", (W, H), (255, 255, 255)); d = ImageDraw.Draw(sheet)
    d.text((gap, 14), "PiRacer collision STLs overlaid (orthographic, mm, base_link frame, 10 mm grid)", fill=(20, 20, 20), font=font(30, True))
    titles = {"side": "side, from the left", "front": "front, from ahead", "top": "top, from above (front to the left)"}
    pos = {"side": (gap, head), "front": (gap + s.width + gap, head), "top": (gap, head + s.height + gap)}
    for v, (x, y) in pos.items():
        sheet.paste(panels[v], (x, y)); d.text((x + MARGIN_L + 8, y + MARGIN_T + 4), titles[v], fill=(20, 20, 20), font=font(20, True))
    lx, ly = gap + s.width + gap + 10, head + s.height + gap + 10
    def over(base, c): return tuple(int(round(0.5 * a + 0.5 * b)) for a, b in zip(base, c))   # 50 % alpha, as in the panels
    for m in ("fable", "astra"):
        d.rectangle([lx, ly + 4, lx + 34, ly + 26], fill=over((255, 255, 255), COL[m]), outline=COL[m], width=3)
        d.text((lx + 46, ly), f"{NAME[m]}", fill=tuple(int(0.75 * a) for a in COL[m]), font=font(22, True)); ly += 36
    d.rectangle([lx, ly + 4, lx + 34, ly + 26], fill=over(over((255, 255, 255), COL["fable"]), COL["astra"]))
    d.text((lx + 46, ly), "overlap (both models)", fill=(60, 60, 60), font=font(20)); ly += 46
    notes = [
        "Each model's own piracer_collision.stl, read as metres, x1000.",
        f"Fable: {len(shells(tris['fable']))} shells: 4 tyres, tub box, adapter bar,",
        "  plate, back bracket, camera upright (exact CAD meshes).",
        f"Astra: {len(shells(tris['astra']))} shells: 4 tyres, tub hull, adapter, plate,",
        "  upright and back bracket as straight beam segments.",
        "Neither STL contains the towers, shocks, pins, electronics.",
        "Lens points and plate-top lines: from each piracer_params.yaml",
        "  (Fable via its build formulas: deck_dz + 8; bar_to_car(lens)).",
        "Side view stubs: 30 mm along each optical axis (pitch from yaml).",
        "Circle-cross: base_link = rear-axle centre on the ground.",
        "",
        "What it shows: the outer tyre faces almost coincide (front exactly);",
        "  Fable's wider tyres reach further inboard (narrower tracks).",
        "  Astra's whole deck (adapter, plate, upright, lens) sits higher",
        "  and a few mm further forward; the CAD shapes are the same.",
        "  Tub: Fable a tall box from rear tower to front skid plate,",
        "  Astra a low hull between the axles only.",
    ]
    for t_ in notes:
        d.text((lx, ly), t_, fill=(50, 50, 50), font=font(17)); ly += 25
    nums = []
    for k, lab in (("tyre_width", "tyre width"), ("track_front", "front track"), ("track_rear", "rear track"), ("plate_top_z", "plate top z"),
                   ("lens_x", "lens x"), ("lens_z", "lens z"), ("camera_pitch_deg", "camera pitch (deg)")):
        nums.append(f"{lab:18s} {P['fable'][k]:7.1f}  {P['astra'][k]:7.1f}  {P['astra'][k] - P['fable'][k]:+6.1f}")
    ly += 8; d.text((lx, ly), f"{'(yaml, mm)':18s} {'Fable':>7s}  {'Astra':>7s}  {'A-F':>6s}", fill=(20, 20, 20), font=ImageFont.truetype("/usr/share/fonts/TTF/CaskaydiaMonoNerdFontMono-Bold.ttf", 17)); ly += 24
    for t_ in nums:
        d.text((lx, ly), t_, fill=(40, 40, 40), font=ImageFont.truetype("/usr/share/fonts/TTF/CaskaydiaMonoNerdFontMono-Regular.ttf", 17)); ly += 23
    sheet.save(os.path.join(OUT, "overlay_all.png"))
    print("wrote", OUT, sheet.size)


if __name__ == "__main__":
    main()
