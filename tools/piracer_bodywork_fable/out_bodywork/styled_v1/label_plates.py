"""Label the print-plates render (PIL): plate numbers, parts, sizes. python3 label_plates.py"""
import json, os
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "checks.json")))
im = Image.open(os.path.join(HERE, "renders", "print_plates.png")).convert("RGB")
d = ImageDraw.Draw(im)
try:
    F = ImageFont.truetype("/usr/share/fonts/TTF/DejaVuSans.ttf", 22); Fs = ImageFont.truetype("/usr/share/fonts/TTF/DejaVuSans.ttf", 17)
except Exception:
    F = ImageFont.load_default(); Fs = F
P = R["parts"]
def sz(n): return " x ".join(str(round(v)) for v in P[n]["size_mm"])
d.rectangle((0, 0, im.width, 44), fill=(245, 245, 247))
d.text((16, 10), "Print plates, 180 x 180 mm each (parts in print orientation, STLs as exported; grid = 1 plate)", fill=(20, 20, 20), font=F)
d.text((90, im.height - 70), f"PLATE 1: CAGE {sz('CAGE')} (roof/honeycomb on the bed) + KEEPER_L {sz('KEEPER_L')} (lip up) + KEEPER_R {sz('KEEPER_R')}", fill=(20, 20, 20), font=Fs)
d.text((90, im.height - 44), f"PLATE 2: NOSE {sz('NOSE')} (tongue end down, brim) + FACE {sz('FACE')} (front face down) + BUMPER_UPPER {sz('BUMPER_UPPER')} + BUMPER_LOWER {sz('BUMPER_LOWER')} (mounting face down)", fill=(20, 20, 20), font=Fs)
im.save(os.path.join(HERE, "renders", "print_plates.png")); print("labelled")
