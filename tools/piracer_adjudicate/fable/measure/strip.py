"""Side-by-side strip of the three stage renders with captions -> out/stages_strip.png."""
from __future__ import annotations

import os
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "out")
if "--out" in sys.argv: OUT = sys.argv[sys.argv.index("--out") + 1]
FONT = next((f for f in ["/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/liberation/LiberationSans-Regular.ttf"] if os.path.exists(f)), None)
STAGES = [("stage_1_normal.png", "Normal"), ("stage_2_exploded.png", "Exploded"), ("stage_3_complete.png", "Complete")]

ims = [Image.open(os.path.join(OUT, f)).convert("RGB") for f, _ in STAGES]
w = 1200; ims = [im.resize((w, int(im.height * w / im.width)), Image.LANCZOS) for im in ims]
h = ims[0].height; cap = 70; gap = 16
strip = Image.new("RGB", (3 * w + 2 * gap, h + cap), (245, 245, 247)); d = ImageDraw.Draw(strip)
font = ImageFont.truetype(FONT, 40) if FONT else ImageFont.load_default()
for i, (im, (_, label)) in enumerate(zip(ims, STAGES)):
    x = i * (w + gap); strip.paste(im, (x, 0))
    bb = d.textbbox((0, 0), label, font=font); d.text((x + (w - (bb[2] - bb[0])) / 2, h + 14), label, fill=(25, 25, 25), font=font)
strip.save(os.path.join(OUT, "stages_strip.png")); print("wrote", os.path.join(OUT, "stages_strip.png"), strip.size)
