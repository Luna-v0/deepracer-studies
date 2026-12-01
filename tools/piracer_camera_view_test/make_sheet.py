#!/usr/bin/env python
"""Contact sheets + markdown tables from metrics_<variant>.json and the renders (run after run_camera_test.py).

    PYTHONDONTWRITEBYTECODE=1 /home/lunav0/.SecretProjects/deepracer-genesis/.venv/bin/python make_sheet.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lens as L  # noqa: E402

NAMES = {
    "bare": "bare car (no body)", "styled_v1": "clean shell styled_v1 (Fable)",
    "opus_C1": "Opus C1 van", "opus_C2": "Opus C2 rally-raid buggy", "opus_C3": "Opus C3 compact hatch",
    "opus_H1": "Opus H1 crew-cab pickup", "opus_H2": "Opus H2 hot-rod gasser", "opus_H3": "Opus H3 coupe-SUV",
    "fable_C1": "Fable C1 kei microbus", "fable_C2": "Fable C2 retro bubble",
    "fable_H1": "Fable H1 rally hot hatch", "fable_H2": "Fable H2 boxy off-roader",
    "astra_C3": "Astra C3 forward utility coupe", "astra_C4": "Astra C4 vector supercar wedge",
    "astra_H3": "Astra H3 classic retro coupe", "astra_H4": "Astra H4 grand long-hood GT",
}
ORDER = list(NAMES)

import matplotlib  # noqa: E402
FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"


def font(size, bold=False):
    return ImageFont.truetype(str(FONT_DIR / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def verdict(m: dict) -> tuple[str, str]:
    """(text, colour) one-line verdict from the metrics of one concept under one lens."""
    b = m["body_pct"]
    if b > 90:
        return "camera enclosed: no mouth in the STL", "red"
    if b < 0.05:
        return "clean (no body pixel)", "green"
    parts = []
    band = m["hood_band_deg_centre"]
    up = m.get("upper_half_pct", 0.0)
    if band >= 0.5:
        parts.append(f"hood band {band:.1f} deg")
        if up >= 0.05:
            parts.append("upper corners clipped")
    else:
        parts.append("four corners clipped" if up >= 0.05 and (2 * b - up) >= 0.05 else "image corners/edges clipped")
    return ", ".join(parts) + f" ({b:.1f}% of image)", ("amber" if band >= 0.5 else "orange")


COL = {"green": (30, 130, 60), "amber": (190, 110, 0), "orange": (200, 70, 20), "red": (180, 20, 20)}


def thumb(path, size, nearest=False):
    im = cv2.imread(str(path))
    if im is None:
        return Image.new("RGB", size, (60, 60, 60))
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    im = cv2.resize(im, size, interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)
    return Image.fromarray(im)


def sheet(variant: str, lens_name: str, out: Path, metrics: dict, renders: Path, tw=256, th=192):
    lens = L.LENSES[lens_name]
    cons = [c for c in ORDER if c in metrics["concepts"]]
    labw, pad, hdr = 520, 6, 112
    ncol = 4
    W = labw + ncol * (tw + pad) + pad
    rh = th + pad
    Himg = hdr + len(cons) * rh + pad
    img = Image.new("RGB", (W, Himg), (245, 245, 245))
    d = ImageDraw.Draw(img)
    fh, fb, fs = font(17, True), font(14), font(13)
    fov = lens.fov_deg()
    cam = metrics["camera_mm"]
    d.text((10, 6), f"Camera view with each body: {lens.label}, edge-midpoint FOV {fov[0]:.0f} x {fov[1]:.0f} deg", font=fh, fill=(0, 0, 0))
    d.text((10, 30), f"Genesis rasterizer, user's stadium track; lens at x {cam[0]:.0f} y {cam[1]:.0f} z {cam[2]:.0f} mm, pitch {metrics['pitch_deg']:.1f} deg down "
                     f"(car set '{variant}'); images 640x480 shown at {tw}x{th}", font=fs, fill=(40, 40, 40))
    d.text((10, 50), "Columns: straight with body | corner entry with body | body mask (white = body is the nearest surface) | what the policy gets "
                     "(160x120, corner, shown 1.6x)", font=fs, fill=(40, 40, 40))
    d.text((10, 70), "Percentages are of the 640x480 image unless marked 160. Same body mask on both poses (static body).", font=fs, fill=(40, 40, 40))
    titles = ["straight", "corner entry", "body mask", "policy 160x120 (1.6x)"]
    for j, t in enumerate(titles):
        d.text((labw + j * (tw + pad) + pad + 2, hdr - 18), t, font=fs, fill=(0, 0, 0))
    sub = renders / lens_name
    for i, cid in enumerate(cons):
        y = hdr + i * rh
        m = metrics["concepts"][cid]["lens"][lens_name]
        txt, col = verdict(m) if cid != "bare" else ("reference: nothing in front of the lens", "green")
        d.rectangle([0, y, labw - 4, y + th], fill=(255, 255, 255), outline=(200, 200, 200))
        d.text((8, y + 4), NAMES[cid], font=fh, fill=(0, 0, 0))
        d.text((8, y + 28), txt, font=fb, fill=COL[col])
        if cid != "bare":
            p = metrics["concepts"][cid]["lens"][lens_name]["poses"]
            lines = [
                f"body {m['body_pct']:.1f}%   lower third {m['lower_third_pct']:.0f}%   bottom 10 rows {m['bottom10_pct_640']:.0f}%",
                f"at 160x120: body {m['policy160_body_pct']:.1f}%   bottom 10 rows {m['policy160_bottom10_pct']:.0f}%",
                (f"rows {m['row_top']}..{m['row_bottom']}; centre column from {m['centre_top_below_axis_deg']:.1f} deg below axis "
                 f"({m['centre_top_elevation_deg']:.0f} deg elev.)") if m["centre_top_row"] is not None else
                (f"rows {m['row_top']}..{m['row_bottom']}; centre column clear" if m["row_top"] is not None else "rows: none (no body pixel)"),
                f"touches edges: left {'yes' if m['touch_left'] else 'no'}, right {'yes' if m['touch_right'] else 'no'}, "
                f"top {'yes' if m['touch_top'] else 'no'}",
                f"lane-line pixels hidden: straight {p['straight']['line_pixels_hidden_pct_image']:.0f}%, corner {p['corner']['line_pixels_hidden_pct_image']:.0f}%",
                f"nearest ground in view (centre): {p['straight']['nearest_visible_ground_centre_mm_nobody']:.0f} -> "
                + (f"{p['straight']['nearest_visible_ground_centre_mm_with']:.0f} mm" if p['straight']['nearest_visible_ground_centre_mm_with'] is not None else "none"),
            ]
            for k, ln in enumerate(lines):
                d.text((8, y + 52 + k * 17), ln, font=fs, fill=(30, 30, 30))
        for j, name in enumerate([f"{cid}_straight_view.png", f"{cid}_corner_view.png", f"{cid}_straight_mask.png", None]):
            x = labw + j * (tw + pad) + pad
            if j < 3:
                t = thumb(sub / name, (tw, th))
            else:
                t160 = thumb(sub / "policy160" / f"{cid}_corner_view160.png", (160, 120), nearest=True)
                t = Image.new("RGB", (tw, th), (245, 245, 245))
                t.paste(t160.resize((tw, th), Image.NEAREST) if False else t160.resize((tw, th), Image.NEAREST), (0, 0))
            img.paste(t, (x, y))
    img.save(out)
    return out


def table_rows(metrics: dict, lens_name: str):
    rows = []
    for cid in ORDER:
        if cid not in metrics["concepts"]:
            continue
        m = metrics["concepts"][cid]["lens"][lens_name]
        rows.append((cid, m))
    return rows


def md_table(metrics: dict, lens_name: str) -> str:
    h = ("| concept | body % | lower third % | bottom 10 rows % (640 / 160) | 160x120 body % | rows (top..bottom) | centre column from (deg below axis / elevation) | "
         "hood band centre / max (deg) | touches L / R / top | lane-line px hidden % (straight / corner) | verdict |\n|---|---|---|---|---|---|---|---|---|---|---|\n")
    out = h
    for cid, m in table_rows(metrics, lens_name):
        if cid == "bare":
            out += f"| {NAMES[cid]} | 0 | 0 | 0 / 0 | 0 | - | - | - | - | 0 / 0 | reference |\n"
            continue
        if m["body_pct"] > 90:
            out += f"| {NAMES[cid]} | {m['body_pct']:.1f} | 100 | 100 / 100 | 100 | 0..479 | - | - | Y / Y / Y | - | camera enclosed: no mouth in the STL (nothing else to measure) |\n"
            continue
        p = m["poses"]
        rows = f"{m['row_top']}..{m['row_bottom']}" if m["row_top"] is not None else "-"
        cen = (f"{m['centre_top_below_axis_deg']:.1f} / {m['centre_top_elevation_deg']:.0f}" if m["centre_top_row"] is not None else "-")
        v = verdict(m)[0]
        out += (f"| {NAMES[cid]} | {m['body_pct']:.2f} | {m['lower_third_pct']:.1f} | {m['bottom10_pct_640']:.0f} / {m['policy160_bottom10_pct']:.0f} | "
                f"{m['policy160_body_pct']:.2f} | {rows} | {cen} | {m['hood_band_deg_centre']:.1f} / {m['hood_band_deg_max']:.1f} | "
                f"{'Y' if m['touch_left'] else 'n'} / {'Y' if m['touch_right'] else 'n'} / {'Y' if m['touch_top'] else 'n'} | "
                f"{p['straight']['line_pixels_hidden_pct_image']:.0f} / {p['corner']['line_pixels_hidden_pct_image']:.0f} | {v} |\n")
    return out


def md_ground(metrics: dict, lens_name: str) -> str:
    out = ("| concept | nearest ground visible on the centre line, mm ahead of the lens (no body -> with body) | ground hidden by the body in the 0-60 cm x +-40 cm zone, cm2 (% of visible) | "
           "lane lines hidden in that zone, % (straight) |\n|---|---|---|---|\n")
    for cid, m in table_rows(metrics, lens_name):
        if m["body_pct"] > 90:
            out += f"| {NAMES[cid]} | enclosed: no floor visible | all hidden | all hidden |\n"
            continue
        p = m["poses"]["straight"]
        a = p["nearest_visible_ground_centre_mm_nobody"]; b = p["nearest_visible_ground_centre_mm_with"]
        out += (f"| {NAMES[cid]} | {a:.0f} -> " + (f"{b:.0f}" if b is not None else "none") +
                f" | {p['hidden_cm2']:.0f} ({p['hidden_pct_of_visible']:.1f}%) | {p['lines_hidden_pct']:.1f} |\n")
    return out


def md_clear(metrics: dict) -> str:
    out = ("| concept | body-free cone half-angle (deg, any direction) | first body below the axis (deg) | first body above the axis (deg) | first body to the side (L / R, deg) | file time |\n|---|---|---|---|---|---|\n")
    f = lambda x: "-" if x is None else f"{x:.1f}"
    for cid in ORDER:
        c = metrics["concepts"].get(cid)
        if not c or "clearance" not in c:
            continue
        k = c["clearance"]
        out += f"| {NAMES[cid]} | {f(k['cone_clear_deg'])} | {f(k['down_deg'])} | {f(k['up_deg'])} | {f(k['left_deg'])} / {f(k['right_deg'])} | {c['stl_mtime']} |\n"
    return out


def md_pitch() -> str:
    """Sensitivity of the body % to a wrong camera pitch (the model's pitch is the CAD value, sd 8 deg, never measured)."""
    base = HERE / "metrics_astra.json"
    deltas = [-8, -5, 0, 5, 8]
    data = {}
    for d in deltas:
        fp = base if d == 0 else HERE / f"metrics_astra_pitch{d:+g}.json"
        if fp.exists():
            data[d] = json.loads(fp.read_text())
    if len(data) < 2:
        return ""
    out = ""
    for lens_name in ("pin120x80", "cm2_62x49"):
        out += f"\n#### {L.LENSES[lens_name].label}: body % of the 640x480 image (centre hood band in deg) when the real camera pitch differs from the model's 15.97 deg\n\n"
        out += "| concept | " + " | ".join(f"{d:+d} deg" + (" (model)" if d == 0 else "") for d in data) + " |\n|---|" + "---|" * len(data) + "\n"
        for cid in ORDER:
            if cid == "bare" or cid not in data[0]["concepts"]:
                continue
            cells = []
            for d, m in data.items():
                lm = m["concepts"].get(cid, {}).get("lens", {}).get(lens_name)
                cells.append("-" if lm is None else f"{lm['body_pct']:.1f}" + (f" ({lm['hood_band_deg_centre']:.1f})" if lm["hood_band_deg_centre"] >= 0.5 else ""))
            out += f"| {NAMES[cid]} | " + " | ".join(cells) + " |\n"
    return out


def write_csv(metrics: dict, variant: str):
    import csv
    keys = ["body_pct", "lower_third_pct", "bottom10_pct_640", "policy160_body_pct", "policy160_lower_third_pct", "policy160_bottom10_pct",
            "row_top", "row_bottom", "centre_top_row", "centre_top_below_axis_deg", "centre_top_elevation_deg", "elev_top_deg", "elev_bottom_deg",
            "hood_band_deg_centre", "hood_band_deg_max", "touch_left", "touch_right", "touch_top", "left_edge_cover_pct", "right_edge_cover_pct",
            "top_edge_cover_pct", "upper_half_pct", "regions_ge_20px", "car_self_pct"]
    gk = ["hidden_cm2", "hidden_pct_of_visible", "lines_hidden_pct", "line_pixels_hidden_pct_image", "nearest_visible_ground_centre_mm_nobody",
          "nearest_visible_ground_centre_mm_with", "nearest_visible_border_line_mm_nobody", "nearest_visible_border_line_mm_with"]
    with open(HERE / f"metrics_{variant}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["concept", "lens"] + keys + [f"{pose}_{k}" for pose in ("straight", "corner") for k in gk])
        for cid in ORDER:
            c = metrics["concepts"].get(cid)
            if not c:
                continue
            for ln, m in c["lens"].items():
                row = [cid, ln] + [m.get(k) for k in keys]
                for pose in ("straight", "corner"):
                    row += [m["poses"][pose].get(k) for k in gk]
                w.writerow(row)


def main():
    produced = []
    for variant, suffix in (("astra", ""), ("fable", "_fableCar")):
        mp = HERE / f"metrics_{variant}.json"
        if not mp.exists():
            continue
        metrics = json.loads(mp.read_text())
        renders = HERE / f"renders{suffix}"
        for lens_name, fname in (("pin120x80", "camera_view_sheet"), ("fish120x80", "camera_view_sheet_fisheye"), ("cm2_62x49", "camera_view_sheet_cm2")):
            out = HERE / (fname + (".png" if variant == "astra" else "_lens119mm.png"))
            produced.append(sheet(variant, lens_name, out, metrics, renders))
        md = []
        for lens_name in L.LENSES:
            md.append(f"### {variant} car, {L.LENSES[lens_name].label}\n\n" + md_table(metrics, lens_name) + "\n" + md_ground(metrics, lens_name))
        md.append("### body-free cone (lens independent)\n\n" + md_clear(metrics))
        if variant == "astra":
            md.append("### camera pitch sensitivity\n" + md_pitch())
        write_csv(metrics, variant)
        (HERE / f"tables_{variant}.md").write_text("\n\n".join(md))
    print("\n".join(str(p) for p in produced))


if __name__ == "__main__":
    main()
