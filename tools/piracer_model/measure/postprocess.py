"""Post-process the Blender outputs: composite the overlay renders on the photos, draw labels on the exploded/wiring renders.

Usage: uv run python measure/postprocess.py [--out DIR]
"""
from __future__ import annotations

import glob
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import load_photo

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "out")
if "--out" in sys.argv: OUT = sys.argv[sys.argv.index("--out") + 1]
FONT = next((f for f in ["/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                        "/usr/share/fonts/liberation/LiberationSans-Regular.ttf", "/usr/share/fonts/TTF/LiberationSans-Regular.ttf"] if os.path.exists(f)), None)


def composite_overlays():
    for f in sorted(glob.glob(os.path.join(OUT, "overlay_model_*.png"))):
        stem = os.path.basename(f)[len("overlay_model_"):-4]
        rgba = cv2.imread(f, cv2.IMREAD_UNCHANGED)
        photo = load_photo(stem, 4)
        if rgba.shape[:2] != photo.shape[:2]:
            rgba = cv2.resize(rgba, (photo.shape[1], photo.shape[0]))
        a = (rgba[:, :, 3:4] / 255.0) * 0.5
        comp = (photo * (1 - a) + rgba[:, :, :3] * a).astype(np.uint8)
        # outline of the model silhouette in green for the eye
        edge = cv2.morphologyEx((rgba[:, :, 3] > 40).astype(np.uint8) * 255, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        comp[edge] = (0, 255, 0)
        cv2.putText(comp, f"{stem}: model at 50% over the photo", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.imwrite(os.path.join(OUT, f"overlay_{stem}.jpg"), comp, [cv2.IMWRITE_JPEG_QUALITY, 88]); print("overlay", stem)


def draw_labels(name):
    jf = os.path.join(OUT, name + ".labels.json"); img_f = os.path.join(OUT, name)
    if not (os.path.exists(jf) and os.path.exists(img_f)): return
    labels = json.load(open(jf)); im = Image.open(img_f).convert("RGB"); W, H = im.size
    pad = 640; canvas = Image.new("RGB", (W + 2 * pad, H), (245, 245, 247)); canvas.paste(im, (pad, 0))
    d = ImageDraw.Draw(canvas); font = ImageFont.truetype(FONT, 24) if FONT else ImageFont.load_default()
    left = sorted([l for l in labels if l["x"] < W / 2], key=lambda l: l["y"]); right = sorted([l for l in labels if l["x"] >= W / 2], key=lambda l: l["y"])
    def column(items, x_text, side):
        n = len(items); ys = np.linspace(60, H - 60, n) if n > 1 else [H / 2]
        # keep the label order but spread evenly so nothing overlaps
        for l, y in zip(items, ys):
            ax, ay = l["x"] + pad, l["y"]
            tx = x_text; ty = y
            d.line([(ax, ay), (tx + (pad - 30 if side == "L" else 0), ty)], fill=(40, 40, 40), width=2)
            d.ellipse([ax - 5, ay - 5, ax + 5, ay + 5], fill=(220, 40, 40))
            for k in ("end0", "end1"):
                if k in l:
                    ex, ey = l[k][0] + pad, l[k][1]; d.ellipse([ex - 7, ey - 7, ex + 7, ey + 7], outline=(0, 120, 255), width=3)
            bbox = d.textbbox((0, 0), l["text"], font=font); tw = bbox[2] - bbox[0]
            d.text((tx + (pad - 30 - tw if side == "L" else 8), ty - 12), l["text"], fill=(20, 20, 20), font=font)
    column(left, 10, "L"); column(right, W + pad + 20, "R")
    canvas.save(os.path.join(OUT, name.replace(".jpg", "_labeled.jpg")), quality=90); print("labels", name, len(labels))


if __name__ == "__main__":
    composite_overlays()
    for n in ("assembly_exploded.jpg", "assembly_wiring.jpg"): draw_labels(n)
