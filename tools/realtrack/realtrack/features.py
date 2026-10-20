"""Track features in a background (car-free) image: road mask, white border-line pixels,
yellow centre-dash blobs. Thresholds are relative (k-means seed, top-hat ridges), not tuned to
one camera placement; kernel sizes scale with the image width (reference 1920 px)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


def _k(width: int, px_at_1920: int) -> int:
    k = max(3, int(round(px_at_1920 * width / 1920)))
    return k + (k % 2 == 0)


def _dash_seeds(small: np.ndarray, hsv: np.ndarray, v_max: int = 110, min_elong: float = 0.0,
                min_area: int = 12) -> list[tuple[int, int]]:
    """Dark pixels right next to dash-like yellow blobs (small, elongated, ringed by dark asphalt).
    The wood desk is the same hue as the dashes but is neither small nor ringed by dark (nor by
    unsaturated pixels). `v_max`: the ring's brightness limit (asphalt); `min_elong` / `min_area`:
    the blob's long/short axis ratio (a dash reads ~4) and area, for the relaxed pass."""
    H, S, V = (hsv[..., i].astype(int) for i in range(3))
    yel = (((H >= 8) & (H <= 32) & (S > 80) & (V > 120)).astype(np.uint8)) * 255
    n, lab, stats, cent = cv2.connectedComponentsWithStats(yel, connectivity=8)
    img_area = small.shape[0] * small.shape[1]
    seeds = []
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if not (max(12, min_area) <= a <= 0.004 * img_area):
            continue
        if min_elong > 0:
            yy, xx = np.nonzero(lab[y:y + h, x:x + w] == i)
            ev = np.linalg.eigvalsh(np.cov(np.vstack([xx, yy]).astype(float)))
            if math.sqrt(max(ev) / max(min(ev), 1e-6)) < min_elong:
                continue
        blob = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
        pad = 6
        y0, y1, x0, x1 = max(0, y - pad), min(small.shape[0], y + h + pad), max(0, x - pad), min(small.shape[1], x + w + pad)
        sub = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
        ring = cv2.dilate(sub, k) & (1 - cv2.dilate(sub, np.ones((3, 3), np.uint8)))
        if ring.sum() < 10:
            continue
        rv = V[y0:y1, x0:x1][ring > 0]
        rs = S[y0:y1, x0:x1][ring > 0]
        if np.median(rv) < v_max and np.median(rs) < 90:
            ys, xs = np.nonzero(ring)
            j = int(np.argmin(V[y0:y1, x0:x1][ys, xs]))
            seeds.append((int(xs[j] + x0), int(ys[j] + y0)))
        del blob
    return seeds


def road_mask(bg: np.ndarray) -> np.ndarray:
    """Dark, low-saturation asphalt region. Seeds: the dark ring around the yellow dashes (robust
    to other dark objects such as a wall-mounted TV); fallback: the 2026-10-17 tracker's k-means
    darkest cluster. Colour-barriered flood fill, close the dash holes, keep the largest piece."""
    h, w = bg.shape[:2]
    small = cv2.resize(bg, (960, int(round(960 * h / w))), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    seeds = _dash_seeds(small, hsv)
    if len(seeds) < 3:
        # brighter asphalt (the 2026-10-17 15:00 portrait clips: the ring reads V 116-160): the
        # unsaturated ring alone, as extra seeds; the largest flood-filled piece is kept below
        seeds += [sp for sp in _dash_seeds(small, hsv, v_max=170, min_elong=3.0, min_area=60) if sp not in seeds]
    if not seeds:
        Z = hsv.reshape(-1, 3).astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
        cv2.setRNGSeed(0)
        _, labels, centers = cv2.kmeans(Z, 6, None, crit, 5, cv2.KMEANS_PP_CENTERS)
        labels = labels.reshape(hsv.shape[:2])
        seed = (labels == int(np.argmin(centers[:, 1] + centers[:, 2]))).astype(np.uint8) * 255
        seed = cv2.morphologyEx(seed, cv2.MORPH_OPEN, k5)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(seed, connectivity=8)
        if n <= 1:
            raise RuntimeError("road mask: no dark seed region")
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        dist = cv2.distanceTransform((lab == best).astype(np.uint8) * 255, cv2.DIST_L2, 5)
        _, _, _, sp = cv2.minMaxLoc(dist)
        seeds = [sp]
    H, S, V = (hsv[..., i].astype(int) for i in range(3))
    exclude = ((H >= 35) & (H <= 95) & (S > 40)) | (V > 200) | ((H < 25) & (S > 110) & (V > 140))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    filled = np.zeros(gray.shape, np.uint8)
    for sp in seeds:
        if filled[sp[1], sp[0]]:
            continue
        fm = np.zeros((gray.shape[0] + 2, gray.shape[1] + 2), np.uint8)
        fm[1:-1, 1:-1][exclude] = 1
        img = gray.copy()
        cv2.floodFill(img, fm, sp, 255, loDiff=12, upDiff=12, flags=4 | cv2.FLOODFILL_FIXED_RANGE * 0)
        filled |= (((img == 255) & ~exclude).astype(np.uint8) * 255)
    filled = cv2.morphologyEx(filled, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    filled = cv2.morphologyEx(filled, cv2.MORPH_OPEN, k5)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(filled, connectivity=8)
    if n <= 1:
        raise RuntimeError("road mask: flood fill produced nothing")
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (lab == best).astype(np.uint8) * 255
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)


def white_ridges(bg: np.ndarray) -> np.ndarray:
    """Thin bright, unsaturated structures (the painted border lines). A top-hat removes large
    bright areas such as floor glare, the desk or a white wall."""
    w = bg.shape[1]
    hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)
    S, V = hsv[..., 1], hsv[..., 2]
    th = cv2.morphologyEx(V, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_k(w, 41),) * 2))
    m = (th > 30) & (S < 75) & (V > 110)
    m = m.astype(np.uint8) * 255
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))


def yellow_mask(bg: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)
    H, S, V = (hsv[..., i].astype(int) for i in range(3))
    return (((H >= 8) & (H <= 32) & (S > 80) & (V > 120)).astype(np.uint8)) * 255


@dataclass
class TrackFeatures:
    road: np.ndarray            # uint8 mask
    border_px: np.ndarray       # (N,2) white border-line pixels near the road
    border_mask: np.ndarray     # uint8 mask of the (thick) border lines; border_px is its skeleton
    dash_centroids: np.ndarray  # (M,2)
    dash_axes: np.ndarray       # (M,2) unit long-axis direction of each dash in the image
    dash_px: list               # list of (k,2) pixel arrays, one per dash
    shape: tuple


def extract(bg: np.ndarray) -> TrackFeatures:
    h, w = bg.shape[:2]
    road = road_mask(bg)
    # fill the dash holes inside the road so the dashes count as "in the road"
    road_filled = road.copy()
    cnts, _ = cv2.findContours(road, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(road_filled, cnts, -1, 255, -1)
    near = cv2.dilate(road_filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_k(w, 41),) * 2))
    # only drop ridges DEEP inside the road (mat wrinkles glinting): a dim border line can end up
    # inside the flood-filled road mask, and it must survive (seen on 2026-10-17 12:13)
    deep = cv2.erode(road_filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_k(w, 61),) * 2))
    ridges = white_ridges(bg)
    border = cv2.bitwise_and(ridges, near)
    border[deep > 0] = 0
    # drop specks: keep components that are elongated / reasonably large
    n, lab, stats, _ = cv2.connectedComponentsWithStats(border, connectivity=8)
    keep = np.zeros(n, bool)
    min_area = (w / 1920) ** 2 * 120
    for i in range(1, n):
        x, y, bw, bh, a = stats[i]
        if a >= min_area and max(bw, bh) >= _k(w, 40):
            keep[i] = True
    border = (keep[lab]).astype(np.uint8) * 255
    # thin the (several px wide) lines to their 1-px centre: the model is fitted to line centres,
    # and RANSAC on thick lines finds both sides of a line and long chords of the arcs
    skel = cv2.ximgproc.thinning(border, thinningType=cv2.ximgproc.THINNING_GUOHALL)
    ys, xs = np.nonzero(skel)
    border_px = np.column_stack([xs, ys]).astype(float)

    yel = yellow_mask(bg)
    yel[road_filled == 0] = 0
    n, lab, stats, cent = cv2.connectedComponentsWithStats(yel, connectivity=8)
    cents, axes, pxs = [], [], []
    amin = (w / 1920) ** 2 * 40
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < amin:
            continue
        yy, xx = np.nonzero(lab == i)
        P = np.column_stack([xx, yy]).astype(float)
        c = P.mean(0)
        _, _, vt = np.linalg.svd(P - c, full_matrices=False)
        cents.append(c)
        axes.append(vt[0])
        pxs.append(P)
    return TrackFeatures(road, border_px, border, np.array(cents).reshape(-1, 2), np.array(axes).reshape(-1, 2),
                         pxs, (h, w))


def debug_image(bg: np.ndarray, F: TrackFeatures) -> np.ndarray:
    img = bg.copy()
    img[F.road > 0] = (0.6 * img[F.road > 0] + 0.4 * np.array([255, 0, 0])).astype(np.uint8)
    img[F.border_mask > 0] = (255, 0, 255)
    for c, a in zip(F.dash_centroids, F.dash_axes):
        p, q = (c - 15 * a).astype(int), (c + 15 * a).astype(int)
        cv2.line(img, tuple(int(v) for v in p), tuple(int(v) for v in q), (0, 0, 255), 3)
        cv2.circle(img, tuple(int(v) for v in c), 5, (0, 255, 255), -1)
    return img
