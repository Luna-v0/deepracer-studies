"""Find the tape measure's centimetre tick marks in a photo from two rough picks on the cm edge.

Returns the full-resolution pixel position of every detected cm tick with its value in cm.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from common import SCRATCH, load_photo


def yellow_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return ((hsv[:, :, 0] > 15) & (hsv[:, :, 0] < 45) & (hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 90)).astype(np.uint8)


def find_ticks(stem: str, p0, p1, anchor_px: float, anchor_cm: int, px_per_cm: float = 180.0, half: int = 160, debug: bool = True):
    """p0, p1: rough picks on the cm edge (full-res px). anchor: a tick at roughly `anchor_px` along p0->p1 is `anchor_cm`.

    Returns (ticks_xy (n,2) full-res, values_cm (n,), spacing_px).
    """
    img = load_photo(stem)
    p0 = np.array(p0, float); p1 = np.array(p1, float)
    d = p1 - p0; L = np.linalg.norm(d); u = d / L; n = np.array([-u[1], u[0]])   # n = +90 deg from u
    # rectify a strip: x along u (0..L), y along n (-half..half); strip row = half + y
    M = np.array([[u[0], u[1], -(p0 @ u)], [n[0], n[1], -(p0 @ n) + half]])
    strip = cv2.warpAffine(img, M, (int(L), 2 * half), flags=cv2.INTER_LINEAR)
    ym = yellow_mask(strip)
    # which side holds the tape body?
    side = 1 if ym[half:, :].mean() > ym[:half, :].mean() else -1
    # per column, the tape edge = first yellow row going from the outside toward the body, near the picked edge
    cols = np.arange(ym.shape[1]); edge = np.full(len(cols), np.nan)
    for c in cols:
        col = ym[:, c] if side == 1 else ym[::-1, c]
        runs = np.flatnonzero(col[half - 60: half + 60])   # search +-60 px around the pick
        if len(runs) > 20:
            edge[c] = runs[0] + half - 60
    ok = ~np.isnan(edge)
    med = np.nanmedian(edge); ok &= np.abs(edge - med) < 15           # robust: drop occlusions / the hook
    a, b = np.polyfit(cols[ok], edge[ok], 1)
    ok = ~np.isnan(edge); ok &= np.abs(edge - (a * cols + b)) < 6
    a, b = np.polyfit(cols[ok], edge[ok], 1)   # edge row = a*c + b in (side-oriented) strip coords
    # tick length profile: dark pixels inside the tape starting at the edge, over a 55 px band
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype(float)
    g = gray if side == 1 else gray[::-1]
    band = int(0.9 * px_per_cm); prof = np.zeros(len(cols))   # on this tape mm ticks are ~0.5 cm long, cm ticks ~0.9 cm
    for c in cols:
        r0 = int(round(a * c + b)) + 4
        seg = g[r0:r0 + band, c]
        if len(seg) < band: continue
        ref = np.percentile(g[r0:r0 + band, max(c - 60, 0):c + 60], 80)   # yellow background level
        prof[c] = np.count_nonzero(seg < 0.78 * ref)
    # cm ticks: the long ones (>= 70% of the local max), as local maxima separated by > 0.6 * spacing
    sm = np.convolve(prof, np.ones(3) / 3, mode="same")
    thr = 0.9 * np.percentile(sm, 99)
    # local maxima over a +-25 px window (a cm tick is ~4 px wide, neighbours are >= 1 mm away)
    from scipy.ndimage import maximum_filter1d
    cand = np.flatnonzero((sm >= thr) & (sm >= maximum_filter1d(sm, int(0.5 * px_per_cm) | 1)))
    # merge candidates closer than 40 px (same tick), keep the centre of the dark run
    ticks = []
    for c in cand:
        if ticks and c - ticks[-1][-1] < 0.3 * px_per_cm: ticks[-1].append(c)
        else: ticks.append([c])
    tick_c = np.array([np.mean(t) for t in ticks])
    # refine each tick centre: weighted centroid of darkness across +-12 px at mid-band
    ref = []
    for c in tick_c:
        c = int(round(c)); r0 = int(round(a * c + b)) + 8
        w = 255 - g[r0:r0 + band - 8, max(c - 12, 0):c + 13].mean(0)
        w = np.clip(w - w.min(), 0, None); xs = np.arange(max(c - 12, 0), min(c + 13, len(cols)))
        ref.append((w * xs).sum() / max(w.sum(), 1e-6))
    tick_c = np.array(ref)
    # spacing & labelling
    dif = np.diff(tick_c); spacing = np.median(dif)
    # drop ticks whose spacing to both neighbours is off by > 25% (numbers, dirt)
    keep = np.ones(len(tick_c), bool)
    for i in range(len(tick_c)):
        dl = tick_c[i] - tick_c[i - 1] if i > 0 else None; dr = tick_c[i + 1] - tick_c[i] if i < len(tick_c) - 1 else None
        okl = dl is not None and abs(dl / spacing - round(dl / spacing)) < 0.25 and round(dl / spacing) >= 1
        okr = dr is not None and abs(dr / spacing - round(dr / spacing)) < 0.25 and round(dr / spacing) >= 1
        keep[i] = okl or okr
    tick_c = tick_c[keep]
    # anchor: the tick nearest to anchor_px (projected onto u)
    ap = (np.array(anchor_px, float) - p0) @ u if np.ndim(anchor_px) else float(anchor_px)
    i0 = int(np.argmin(np.abs(tick_c - ap)))
    vals = anchor_cm + np.round((tick_c - tick_c[i0]) / spacing).astype(int) * np.sign(1)
    # direction of increasing cm along u: decided by the caller through anchor + a second check? Assume increasing along u
    # unless `anchor_cm` is given negative -> we flip (documented in picks).
    xy = np.stack([p0 + u * c + n * (a * c + b - half) * side for c in tick_c])
    if debug:
        dbg = strip.copy()
        for c, v in zip(tick_c, vals):
            r = int(round(a * c + b)); r = r if side == 1 else 2 * half - 1 - r
            cv2.circle(dbg, (int(c), r), 6, (0, 0, 255), 2)
            cv2.putText(dbg, str(v), (int(c) - 8, r - 10 if side == 1 else r + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        cv2.imwrite(os.path.join(SCRATCH, f"tape_{stem}.jpg"), dbg, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return xy, vals, spacing


if __name__ == "__main__":
    import sys, yaml
    cfg = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "tape_picks.yaml")))
    for stem in sys.argv[1:] or cfg:
        c = cfg[stem]
        xy, vals, sp = find_ticks(stem, c["p0"], c["p1"], c["anchor_px"], c["anchor_cm"], c.get("px_per_cm", 180.0))
        print(stem, "ticks:", len(vals), "spacing px/cm:", round(sp, 1), "values:", vals.tolist())


def find_mm_ticks(stem: str, p0, p1, px_per_cm: float, half: int = 160, min_run: int = 12, debug: bool = True):
    """All millimetre ticks along the cm edge, grouped into contiguous runs (an occlusion breaks a run).

    Scale and the ground plane only need relative 1 mm increments, so no cm labelling is required.
    Returns a list of runs; each run is (xy (n,2) full-res, index (n,) integer mm within the run).
    """
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    img = load_photo(stem)
    p0 = np.array(p0, float); p1 = np.array(p1, float)
    d = p1 - p0; L = np.linalg.norm(d); u = d / L; n = np.array([-u[1], u[0]])
    M = np.array([[u[0], u[1], -(p0 @ u)], [n[0], n[1], -(p0 @ n) + half]])
    strip = cv2.warpAffine(img, M, (int(L), 2 * half), flags=cv2.INTER_LINEAR)
    ym = yellow_mask(strip)
    side = 1 if ym[half:, :].mean() > ym[:half, :].mean() else -1
    cols = np.arange(ym.shape[1]); edge = np.full(len(cols), np.nan)
    for c in cols:
        col = ym[:, c] if side == 1 else ym[::-1, c]
        runs = np.flatnonzero(col[half - 60: half + 60])
        if len(runs) > 20:
            edge[c] = runs[0] + half - 60
    ok = ~np.isnan(edge); med = np.nanmedian(edge); ok &= np.abs(edge - med) < 15
    a, b = np.polyfit(cols[ok], edge[ok], 1)
    ok = ~np.isnan(edge); ok &= np.abs(edge - (a * cols + b)) < 6
    a, b = np.polyfit(cols[ok], edge[ok], 1)
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype(float)
    g = gray if side == 1 else gray[::-1]
    r_lo, r_hi = 0.08 * px_per_cm, 0.35 * px_per_cm     # inside the mm-tick zone, clear of the edge and the labels
    sig = np.full(len(cols), np.nan)
    for c in cols:
        r0 = int(round(a * c + b))
        seg = g[r0 + int(r_lo): r0 + int(r_hi), c]
        if len(seg) > 5 and ym[(r0 + int(r_lo)) if side == 1 else (2 * half - 1 - r0 - int(r_hi)): (r0 + int(r_hi)) if side == 1 else (2 * half - 1 - r0 - int(r_lo)), c].mean() > 0.3:
            sig[c] = seg.mean()
    # dark local minima with a period of ~1 mm
    pitch = px_per_cm / 10.0
    s = np.where(np.isnan(sig), np.nanmax(sig), sig)
    s = uniform_filter1d(s, 3)
    bg = uniform_filter1d(s, int(3 * pitch) | 1)
    depth = bg - s
    cand = np.flatnonzero((s <= minimum_filter1d(s, int(0.6 * pitch) | 1)) & (depth > 0.35 * np.nanpercentile(depth, 95)) & ~np.isnan(sig))
    # sub-pixel refine each minimum by parabola
    pos = []
    for c in cand:
        if 1 <= c < len(s) - 1:
            y0, y1, y2 = s[c - 1], s[c], s[c + 1]
            den = (y0 - 2 * y1 + y2)
            pos.append(c + (0.5 * (y0 - y2) / den if abs(den) > 1e-9 else 0.0))
    pos = np.array(sorted(pos))
    # chain into runs with ~1 mm spacing (allow 2 mm skips of one tick)
    runs = []; cur = [pos[0]]; idx = [0]
    for p_ in pos[1:]:
        gap = p_ - cur[-1]; k = gap / pitch
        if 0.7 < k < 1.3: cur.append(p_); idx.append(idx[-1] + 1)
        elif 1.7 < k < 2.3: cur.append(p_); idx.append(idx[-1] + 2)
        else:
            if len(cur) >= min_run: runs.append((np.array(cur), np.array(idx)))
            cur = [p_]; idx = [0]
    if len(cur) >= min_run: runs.append((np.array(cur), np.array(idx)))
    out = []
    for cur, idx in runs:
        xy = np.stack([p0 + u * c + n * (a * c + b - half) * side for c in cur])
        out.append((xy, idx))
    if debug:
        dbg = strip.copy()
        for cur, idx in runs:
            for c, i in zip(cur, idx):
                r = int(round(a * c + b)) + int(r_lo); r = r if side == 1 else 2 * half - 1 - r
                cv2.circle(dbg, (int(round(c)), r), 4, (0, 0, 255) if i % 10 else (255, 0, 0), 1)
        cv2.imwrite(os.path.join(SCRATCH, f"tapemm_{stem}.jpg"), dbg, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out
