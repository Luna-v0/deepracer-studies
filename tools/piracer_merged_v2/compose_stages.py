"""2D composition for the v2 stage set (system python3 + Pillow, no Blender): labels and leader lines on the exploded view
(anchors projected by build_merged.py into stage_2_exploded.labels.json), the captioned three-stage strip, and copies into the
maintenance report folder.

    python3 -I compose_stages.py [--out out] [--report DIR]
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('--out', default='out')
ap.add_argument('--report', default=None, help='copy the five images into this folder as well')
opts = ap.parse_args()
R = (ROOT / opts.out / 'renders').resolve()

FONTS = ['/usr/share/fonts/TTF/DejaVuSansCondensed.ttf', '/usr/share/fonts/TTF/DejaVuSans.ttf', '/usr/share/fonts/liberation/LiberationSans-Regular.ttf']


def font(size):
    for f in FONTS:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


INK = (28, 32, 36)
LEADER = (70, 78, 86)


def label_exploded():
    meta = json.loads((R / 'stage_2_exploded.labels.json').read_text())
    im = Image.open(R / 'stage_2_exploded.png').convert('RGB')
    W, H = im.size
    margin = 560                                   # label columns added left and right
    canvas = Image.new('RGB', (W + 2 * margin, H), (247, 247, 245))
    canvas.paste(im, (margin, 0))
    d = ImageDraw.Draw(canvas)
    f = font(26)
    fs = font(22)
    labels = sorted(meta['labels'], key=lambda l: l['y'])
    left = [l for l in labels if l['x'] < W / 2]
    right = [l for l in labels if l['x'] >= W / 2]

    def place(col, side):
        col = sorted(col, key=lambda l: l['y'])
        n = len(col)
        if not n:
            return
        step = max(66, min(110, (H - 160) / max(n, 1)))
        ys = [l['y'] for l in col]
        # keep label rows near their anchors but at least `step` apart
        rows = []
        for i, y in enumerate(ys):
            y = max(80 + i * step, y)
            if rows and y - rows[-1] < step:
                y = rows[-1] + step
            rows.append(y)
        overflow = rows[-1] - (H - 60)
        if overflow > 0:
            rows = [r - overflow for r in rows]
        for l, y in zip(col, rows):
            ax, ay = l['x'] + margin, l['y']
            tx = margin - 24 if side == 'L' else margin + W + 24
            text = l['text']
            lines = wrap(text, f, margin - 48, d)
            th = len(lines) * 30
            ty = y - th / 2
            if side == 'L':
                for k, line in enumerate(lines):
                    w = d.textlength(line, font=f)
                    d.text((tx - w, ty + k * 30), line, fill=INK, font=f)
                ex = tx + 6
            else:
                for k, line in enumerate(lines):
                    d.text((tx, ty + k * 30), line, fill=INK, font=f)
                ex = tx - 6
            d.line([(ex, y), (ax, ay)], fill=LEADER, width=2)
            d.ellipse([ax - 5, ay - 5, ax + 5, ay + 5], outline=LEADER, width=2, fill=(255, 255, 255))
    place(left, 'L')
    place(right, 'R')
    d.text((margin + 20, H - 48), 'exploded along the assembly axis (+z); dashed guides at the main mounting points only; '
           'every part lifted by its assembly_lift_mm x %.2f' % meta.get('lift_scale', 0.55) if 'lift_scale' in meta else
           'exploded along the assembly axis (+z); dashed guides at the main mounting points only', fill=INK, font=fs)
    canvas.save(R / 'stage_2_exploded_labelled.png')
    return canvas


def wrap(text, f, width, d):
    words = text.split()
    lines, cur = [], ''
    for w in words:
        t = (cur + ' ' + w).strip()
        if d.textlength(t, font=f) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def strip():
    caps = [('stage_1_normal.png', '1  chassis, wheels, deck and the parts in the tub (no Pi, HAT, camera, LED or cables)'),
            ('stage_2_exploded.png', '2  exploded along the assembly axis; dashed guides at the main mounting points'),
            ('stage_3_complete.png', '3  complete: stack, camera, tail LED and every documented net cabled')]
    ims = [Image.open(R / n).convert('RGB') for n, _ in caps]
    scale = 1200 / ims[0].width
    ims = [im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS) for im in ims]
    gap, capH = 24, 96
    W = sum(im.width for im in ims) + gap * (len(ims) + 1)
    H = ims[0].height + capH + gap * 2
    canvas = Image.new('RGB', (W, H), (247, 247, 245))
    d = ImageDraw.Draw(canvas)
    f = font(28)
    x = gap
    for im, (_, cap) in zip(ims, caps):
        canvas.paste(im, (x, gap))
        for k, line in enumerate(wrap(cap, f, im.width - 20, d)):
            d.text((x + 10, gap + im.height + 14 + k * 34), line, fill=INK, font=f)
        x += im.width + gap
    canvas.save(R / 'stages_strip.png')
    return canvas


label_exploded()
strip()
print('wrote', R / 'stage_2_exploded_labelled.png', R / 'stages_strip.png')
if opts.report:
    rep = Path(opts.report)
    rep.mkdir(parents=True, exist_ok=True)
    for n in ['stage_1_normal.png', 'stage_2_exploded.png', 'stage_2_exploded_labelled.png', 'stage_3_complete.png', 'stages_strip.png', 'hero_complete.png']:
        if (R / n).exists():
            (rep / n).write_bytes((R / n).read_bytes())
    print('copied to', rep)
