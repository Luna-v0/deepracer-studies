"""Read the side monitor's label (model short name + throttle) with tesseract (Apache-2.0,
system binary /usr/bin/tesseract; no Python binding needed).

The monitor is found in the car-free background as a large dark quadrilateral with bright
strokes inside, outside the road; its corners are stored per placement once found. The crop is
rectified to a fronto-parallel rectangle (the 14:01 placement sees it rotated ~70 deg), inverted
(dark text on white) and read in 4 orientations; the reading that matches a known model name best
wins. Names are fuzzy-matched against lcc's models.json short names.
"""
from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import subprocess
import tempfile

import cv2
import numpy as np


def find_monitor(bg: np.ndarray, road: np.ndarray | None = None, v_max: int = 100) -> np.ndarray | None:
    """Corners (4,2) of the most label-like dark screen, or None."""
    h, w = bg.shape[:2]
    hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)
    V = hsv[..., 2]
    dark = (V < v_max).astype(np.uint8) * 255
    if road is not None:
        dark[cv2.dilate(road, np.ones((15, 15), np.uint8)) > 0] = 0
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    best = None
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        if a < 0.01 * h * w or a > 0.25 * h * w:
            continue
        comp = (lab == i).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cnts, key=cv2.contourArea)
        hull = cv2.convexHull(c)
        solidity = cv2.contourArea(c) / max(cv2.contourArea(hull), 1)
        if solidity < 0.75:
            continue
        rect = cv2.minAreaRect(hull)
        # bright strokes inside the component
        inside = cv2.erode(comp, np.ones((9, 9), np.uint8)) > 0
        filled = np.zeros_like(comp)
        cv2.drawContours(filled, [hull], -1, 255, -1)
        strokes = ((V > 180) & (filled > 0)).sum() / max(1, (filled > 0).sum())
        if strokes < 0.01:
            continue
        score = strokes * solidity * np.sqrt(a)
        if best is None or score > best[0]:
            quad = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True).reshape(-1, 2)
            if len(quad) != 4:
                quad = cv2.boxPoints(rect)
            best = (score, quad.astype(np.float32))
        del inside
    return None if best is None else _order(best[1])


def _order(q: np.ndarray) -> np.ndarray:
    c = q.mean(0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]
    k = int(np.argmin(q.sum(1)))  # top-left first
    return np.roll(q, -k, axis=0)


def rectify(bg: np.ndarray, quad: np.ndarray, out_w: int = 900) -> np.ndarray:
    tl, tr, br, bl = quad
    wq = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    hq = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    out_h = int(out_w * hq / max(wq, 1))
    M = cv2.getPerspectiveTransform(quad.astype(np.float32),
                                    np.float32([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]]))
    return cv2.warpPerspective(bg, M, (out_w, max(out_h, 10)))


def _tesseract(img: np.ndarray, psm: int = 6) -> str:
    exe = shutil.which("tesseract")
    if not exe:
        raise RuntimeError("tesseract binary not found (it is in the Arch repos: `tesseract tesseract-data-eng`)")
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "crop.png")
        cv2.imwrite(p, img)
        r = subprocess.run([exe, p, "stdout", "--psm", str(psm), "-l", "eng"], capture_output=True, text=True, timeout=60)
        return r.stdout


def _prep_otsu(crop: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.copyMakeBorder(255 - b, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)


def _prep(crop: np.ndarray) -> np.ndarray:
    """Keep only the label's bright strokes (drop the browser toolbar strip and whatever the
    loose screen quad caught around the screen), crop to them, black text on white."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    V, S = hsv[..., 2], hsv[..., 1]
    dark_bg = cv2.erode(((V < 110)).astype(np.uint8), np.ones((15, 15), np.uint8))
    near_dark = cv2.dilate(dark_bg, np.ones((61, 61), np.uint8)) > 0
    strokes = ((V > 160) & (S < 90) & near_dark).astype(np.uint8) * 255
    n, lab, st, _ = cv2.connectedComponentsWithStats(strokes, connectivity=8)
    H, W = strokes.shape
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 8 or (w > 0.6 * W and h < 0.12 * H):
            continue  # specks, thin toolbar strips
        keep[i] = True
    m = keep[lab]
    if m.sum() < 50:
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return cv2.copyMakeBorder(255 - b, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    b = np.where(m[y0:y1, x0:x1], 0, 255).astype(np.uint8)
    scale = 160.0 / max(1, (y1 - y0) / 2)  # ~160 px per text line
    b = cv2.resize(b, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    _, b = cv2.threshold(b, 127, 255, cv2.THRESH_BINARY)
    return cv2.copyMakeBorder(b, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)


def load_model_names(models_json: str | None) -> list[str]:
    names = ["night0", "night1", "day4", "day4-slow", "colab1", "colab2", "colab3", "asym5", "decoupled",
             "fallback", "old-ls0", "old-a2", "old-a4"]
    if models_json and os.path.exists(models_json):
        try:
            d = json.load(open(models_json))
            names = [k for k in d if not k.startswith("_")]
        except (json.JSONDecodeError, OSError):
            pass
    return names


_CONFUSE = str.maketrans({"o": "0", "q": "4", "l": "1", "i": "1", "|": "1", "j": "d", "!": "1", "s": "5",
                          "b": "6", "g": "9", "z": "2"})


def _canon(s: str) -> str:
    """Map characters this handwriting font gets confused with onto one symbol (seen on the
    2026-10-17 monitor: day4 -> 'dayq'/'Jayq', night0 -> 'nighto', colab1 -> 'colabl')."""
    return s.lower().translate(_CONFUSE)


def canonical_model(name: str | None, models_json: str | None) -> str | None:
    """Map a model folder name (RUNS.md on 2026-10-16 logs folders, e.g. e2e-colab-V1) to its
    models.json short name (colab1); short names pass through."""
    if not name or not models_json or not os.path.exists(models_json):
        return name
    try:
        d = json.load(open(models_json))
    except (json.JSONDecodeError, OSError):
        return name
    for k, v in d.items():
        if isinstance(v, dict) and v.get("folder") == name:
            return k
    return name


def parse_label(text: str, names: list[str]) -> dict:
    t = text.replace("\n", " ").strip()
    low = t.lower().replace(" ", "")
    thr = None
    for m in re.finditer(r"([o0])[.,·:]?\s*(\d)\s*(\d)(?!\d)", low):
        v = float(f"0.{m.group(2)}{m.group(3)}")
        if 0.30 <= v <= 1.0:  # the kit never runs below the 0.35 stall line
            thr = v
            break
    best, best_r = None, 0.0
    toks = re.findall(r"[a-z0-9\-|!]{3,}", low)
    for nme in names:
        for tok in toks + [low[: len(nme) + 2]]:
            r = difflib.SequenceMatcher(None, _canon(nme), _canon(tok)).ratio()
            if r > best_r:
                best, best_r = nme, r
    return dict(text=t, model=best if best_r >= 0.75 else None, model_score=round(best_r, 2), throttle=thr)


def read_label(bg: np.ndarray, quad: np.ndarray | None, names: list[str], save_crop: str | None = None,
               road: np.ndarray | None = None) -> dict:
    """OCR the label. With quad=None the monitor is searched with several darkness thresholds and
    the best-scoring reading wins (score = name match + 0.3 if a plausible throttle was read)."""
    quads = [quad] if quad is not None else [find_monitor(bg, road, v) for v in (75, 100, 60)]
    best = None
    for q in quads:
        if q is None:
            continue
        crop = rectify(bg, q)
        for rot in (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE):
            c = crop if rot is None else cv2.rotate(crop, rot)
            for prep in (_prep, _prep_otsu):
                r = parse_label(_tesseract(prep(c)), names)
                sc = r["model_score"] + (0.3 if r["throttle"] is not None else 0)
                if best is None or sc > best[0]:
                    best = (sc, r, c, rot, q)
    if best is None:
        return dict(ok=False, reason="no monitor found", model=None, throttle=None)
    sc, r, c, rot, q = best
    if save_crop:
        cv2.imwrite(save_crop, c)
    r.update(ok=r["model"] is not None, rotation=str(rot), quad=np.asarray(q).tolist())
    return r
