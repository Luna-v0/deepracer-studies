"""Per-frame blue-LED tracking (ported from the 2026-10-17 tracker, verified there on 14 videos)
with three changes: every frame is processed (system identification needs the full rate), the
LED centroid is refined on the full-resolution frame, and the search region is the calibrated
floor area around the track (|d| <= 0.8 m), so excursions OFF the track are still tracked
(the old tracker dropped them as "not on the road mask").

Per frame the pass also records how much of disks of 0.5, 1 and 2 car lengths around the LED
differs from the car-free background (fg_r05/r10/r20); `pipeline.analyse` turns them into the
hand-on-the-car flag. Candidates must contain a saturated blue core and must not sit
on LED-coloured pixels of the background (a lamp, a screen).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .geometry import H_LED_M, Camera
from .trackmodel import quarter_point

DET_W = 960  # detection width (px) of a landscape clip; the LED centroid is then refined at full resolution


def det_width(w: int, h: int) -> int:
    """Detection width for a (w, h) video: the long side is DET_W (portrait clips keep the scale)."""
    return DET_W if w >= h else int(round(DET_W * w / h))
LED_HSV_LO = (85, 40, 200)
LED_HSV_HI = (140, 255, 255)
# A real LED blob has a strongly saturated blue part (S ~ 200-250, B - (R+G)/2 ~ 190 on the 10-17
# videos); white lines under the 10-16 evening light pass the loose range above with S ~ 45 and
# were tracked as a "car" for whole videos. A candidate must contain this many core pixels.
LED_CORE_LO = (88, 110, 150)
LED_CORE_HI = (135, 255, 255)
LED_CORE_MIN_PX = 4


def search_mask(cam_det: Camera, R: float, shape: tuple, s_range: tuple, d_max: float = 0.8,
                h_led: float = H_LED_M, dilate_px: int = 25) -> np.ndarray:
    """Image mask (detection resolution) of the floor band |d| <= d_max around the track, seen at
    the floor and at the LED height (the LED appears displaced toward the image top)."""
    h, w = shape
    m = np.zeros((h, w), np.uint8)
    s = np.linspace(s_range[0], s_range[1], 400)
    for z in (0.0, h_led):
        left = quarter_point(s, R, d_max)
        right = quarter_point(s, R, -d_max)
        P = np.vstack([left, right[::-1]])
        P3 = np.column_stack([P, np.full(len(P), z)])
        px = cam_det.project(P3)
        ok = np.all(np.isfinite(px), axis=1)
        if ok.sum() < 3:
            continue
        px = np.clip(px[ok], -4 * w, 5 * w).astype(np.int32)
        cv2.fillPoly(m, [px], 255)
    if dilate_px:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px)))
    return m


def static_blue(bg_small: np.ndarray) -> np.ndarray:
    """LED-coloured pixels of the car-free background (a lamp, a screen, a blue cable...): a blob
    there is not the car. Without this, R24 (2026-10-17 11:41) locked onto a static blue light by the
    desk for the whole video."""
    hsv = cv2.cvtColor(bg_small, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, LED_HSV_LO, LED_HSV_HI)
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))


def led_candidates(frame_small: np.ndarray, mask: np.ndarray | None, min_area: int = 15,
                   exclude: np.ndarray | None = None):
    hsv = cv2.cvtColor(frame_small, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, LED_HSV_LO, LED_HSV_HI)
    if mask is not None:
        m = cv2.bitwise_and(m, mask)
    if exclude is not None:
        m[exclude > 0] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    core = cv2.inRange(hsv, LED_CORE_LO, LED_CORE_HI) > 0
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a < min_area:
            continue
        x, y, w, h = stats[i, :4]
        if int(np.count_nonzero(core[y:y + h, x:x + w] & (lab[y:y + h, x:x + w] == i))) < LED_CORE_MIN_PX:
            continue
        out.append((float(cent[i][0]), float(cent[i][1]), a))
    return out


def refine_led(frame_full: np.ndarray, x_small: float, y_small: float, scale: float, half: int = 24):
    """Intensity-weighted centroid of the blue LED blob in a full-resolution crop."""
    H, W = frame_full.shape[:2]
    cx, cy = x_small * scale, y_small * scale
    r = int(half * scale)
    x0, x1 = max(0, int(cx) - r), min(W, int(cx) + r)
    y0, y1 = max(0, int(cy) - r), min(H, int(cy) + r)
    crop = frame_full[y0:y1, x0:x1]
    if crop.size == 0:
        return cx, cy
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, LED_HSV_LO, LED_HSV_HI)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return cx, cy
    # the component nearest the coarse position, weighted by brightness
    best, bd = None, None
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        dd = math.hypot(xs.mean() + x0 - cx, ys.mean() + y0 - cy) - 0.05 * stats[i, cv2.CC_STAT_AREA] ** 0.5
        if bd is None or dd < bd:
            best, bd = i, dd
    ys, xs = np.nonzero(lab == best)
    wv = hsv[ys, xs, 2].astype(float)
    return float((xs * wv).sum() / wv.sum() + x0), float((ys * wv).sum() / wv.sum() + y0)


def foreground(frame_small: np.ndarray, bg_small: np.ndarray, thresh: int = 28) -> np.ndarray:
    diff = cv2.cvtColor(cv2.absdiff(frame_small, bg_small), cv2.COLOR_BGR2GRAY)
    _, fg = cv2.threshold(diff, thresh, 255, cv2.THRESH_BINARY)
    return cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))


def blob_near(stats: np.ndarray, x: float, y: float, radius: float = 45) -> int:
    best = 0
    for bx, by, bw, bh, ba in stats[1:]:
        dx = max(bx - x, 0, x - (bx + bw))
        dy = max(by - y, 0, y - (by + bh))
        if math.hypot(dx, dy) <= radius and ba > best:
            best = int(ba)
    return best


def skin_mask(img_small: np.ndarray) -> np.ndarray:
    """Skin-coloured pixels (hands, arms). The orange dashes share the hue but are far more
    saturated and brighter; static skin-coloured things (the wooden desk) are removed by masking
    the same test on the car-free background."""
    hsv = cv2.cvtColor(img_small, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = ((H <= 20) | (H >= 170)) & (S >= 40) & (S <= 165) & (V >= 70) & (V <= 235)
    return m.astype(np.uint8)


def fg_in_disk(fg: np.ndarray, x: float, y: float, r: float) -> int:
    """Foreground pixels within radius r of (x, y): the car alone is a small blob (a black car on
    dark asphalt barely differs from the background); a hand, arm or body next to it adds a lot."""
    h, w = fg.shape
    r = int(max(4, r))
    x0, x1, y0, y1 = max(0, int(x) - r), min(w, int(x) + r + 1), max(0, int(y) - r), min(h, int(y) + r + 1)
    if x1 <= x0 or y1 <= y0:
        return 0
    yy, xx = np.ogrid[y0:y1, x0:x1]
    disk = (xx - x) ** 2 + (yy - y) ** 2 <= r * r
    return int(np.count_nonzero(fg[y0:y1, x0:x1][disk]))


def track_pass(frames, bg_small: np.ndarray, mask: np.ndarray, gate_px_per_s: float, scale_full: float,
               progress=None, exclude: np.ndarray | None = None, radius_fn=None) -> list[dict]:
    bg_skin = cv2.dilate(skin_mask(bg_small), np.ones((5, 5), np.uint8))
    """One decode pass. `frames` yields (index, t, full_frame). Returns raw per-frame records with
    every candidate decision made except the occlusion threshold (set afterwards)."""
    recs = []
    last = None  # (t, x_small, y_small) of the last accepted detection
    h, w = bg_small.shape[:2]
    for idx, t, full in frames:
        small = cv2.resize(full, (w, h), interpolation=cv2.INTER_AREA)
        cands = led_candidates(small, mask, exclude=exclude)
        chosen = None
        gated_out = False
        if cands:
            if last is not None and (t - last[0]) < 1.0:
                dt = max(t - last[0], 1 / 60)
                gate = gate_px_per_s * dt + 15
                best, bd = None, None
                for c in cands:
                    dd = math.hypot(c[0] - last[1], c[1] - last[2])
                    if dd <= gate and (bd is None or dd < bd):
                        best, bd = c, dd
                chosen = best
                gated_out = best is None
            if chosen is None and not gated_out:
                chosen = max(cands, key=lambda c: c[2])
            if chosen is None and gated_out:
                # a jump larger than any plausible drive: take the largest blob but flag it
                chosen = max(cands, key=lambda c: c[2])
        rec = dict(frame=idx, t=t, n_cand=len(cands), det=chosen is not None, jump=bool(gated_out))
        if chosen is not None:
            fg = foreground(small, bg_small)
            n, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
            rec["fg_near"] = blob_near(stats, chosen[0], chosen[1]) if n > 1 else 0
            r_car = radius_fn(chosen[0], chosen[1]) if radius_fn else 45.0  # one car length (0.30 m) in px
            rec["r_car"] = float(r_car)
            for k, f in (("fg_r05", 0.5), ("fg_r10", 1.0), ("fg_r20", 2.0)):
                rec[k] = fg_in_disk(fg, chosen[0], chosen[1], f * r_car)
            sk = skin_mask(small) & (1 - bg_skin) & (fg > 0)
            rec["skin_r10"] = fg_in_disk(sk, chosen[0], chosen[1], 1.0 * r_car)
            xf, yf = refine_led(full, chosen[0], chosen[1], scale_full)
            rec.update(u=xf, v=yf, area=chosen[2])
            last = (t, chosen[0], chosen[1])
        recs.append(rec)
        if progress and idx % 300 == 0:
            progress(idx)
    return recs


def occlusion_threshold(recs: list[dict]) -> tuple[float, dict]:
    """Per-video person-blob threshold: 3.5 x the car-alone footprint (25th percentile of the
    foreground blob next to the LED), clamped like the 2026-10-17 tracker (at 960 px width)."""
    areas = [r["fg_near"] for r in recs if r.get("det")]
    if len(areas) < 5:
        return 1500.0, dict(method="fallback-default", n=len(areas))
    base = float(np.percentile(areas, 25))
    thr = min(max(base * 3.5, base + 1200), 8000)
    return thr, dict(method="calibrated", n=len(areas), car_footprint_p25_px=base, threshold_px=thr)
