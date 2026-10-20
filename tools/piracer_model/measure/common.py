"""Shared helpers: photo loading (EXIF-transposed), camera intrinsics, the deck CAD mesh, projection."""
from __future__ import annotations

import os
import struct

import cv2
import numpy as np
from PIL import Image, ImageOps

PHOTOS = os.path.expanduser("~/Pictures/PiCar")
DRAWINGS = os.path.expanduser("~/.SecretProjects/physical-pi-car/drawings")
SCRATCH = os.environ.get("PIRACER_SCRATCH", "/tmp/claude-1000/-mnt-hd-Repos-maintenance/39b213b9-efce-4a5c-b034-d1bfc213b8db/scratchpad/piracer")

# Samsung SM-A536E (Galaxy A53 5G) main camera: 9248x6936, EXIF focal 5.23 mm. The sensor is the 64 MP ISOCELL GW3
# (1/1.97", 0.70 um pixels) -> f = 5.23 / 0.00070 = 7471 px. The EXIF "24 mm equivalent" would give 6414 px, but a free
# fit of the deck + tape + wheels converged on 7440 +- 100 px, confirming the 0.70 um pitch. The fit refines f from this prior.
F_PX_PRIOR = 7470.0
F_PX_SIGMA = 150.0


def load_photo(stem: str, scale: int = 1) -> np.ndarray:
    """EXIF-transposed BGR photo (cached as PNG in SCRATCH/full), optionally downscaled by an integer."""
    cache = os.path.join(SCRATCH, "full", f"{stem}.png")
    if os.path.exists(cache):
        img = cv2.imread(cache)
    else:
        im = ImageOps.exif_transpose(Image.open(os.path.join(PHOTOS, f"{stem}.jpg")))
        img = np.array(im)[:, :, ::-1].copy()
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        cv2.imwrite(cache, img)
    if scale != 1:
        img = cv2.resize(img, (img.shape[1] // scale, img.shape[0] // scale), interpolation=cv2.INTER_AREA)
    return img


def intrinsics(w: int, h: int, f_px: float) -> np.ndarray:
    return np.array([[f_px, 0, (w - 1) / 2.0], [0, f_px, (h - 1) / 2.0], [0, 0, 1.0]])


def load_stl(path: str) -> np.ndarray:
    """Binary STL -> (n_tri, 3, 3) float64 vertices."""
    with open(path, "rb") as f:
        f.read(80)
        n = struct.unpack("<I", f.read(4))[0]
        dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        data = np.frombuffer(f.read(), dtype=dt, count=n)
    return data["v"].astype(np.float64)


# Deck assembly in the adapter-bar frame (mm): x right, y forward, z up; bar top face at z=4, plate z 4..8.
# Offsets are the ones used in the 10-17 assembly study (full.py).
DECK_PARTS = {
    "adapter": ("PiMount-Adapter-R7buggy-v2.stl", (0, 0, 0)),
    "plate": ("PiMount v1.3-Plate-NoLegs.stl", (0, 62.9, -8)),
    "front": ("PiMount v1.3-Front.stl", (0, 62.9, 4)),
    "back": ("PiMount v1.3-Back.stl", (0, 62.9, 4)),
}


def deck_triangles(parts=("adapter", "plate", "front", "back")) -> np.ndarray:
    tris = []
    for k in parts:
        f, off = DECK_PARTS[k]
        tris.append(load_stl(os.path.join(DRAWINGS, f)) + np.array(off))
    return np.concatenate(tris, 0)


def project(points: np.ndarray, rvec, tvec, K) -> np.ndarray:
    """World (mm) -> pixel coordinates. points (..., 3)."""
    shp = points.shape[:-1]
    p, _ = cv2.projectPoints(points.reshape(-1, 3), np.asarray(rvec, float), np.asarray(tvec, float), K, None)
    return p.reshape(*shp, 2)


def render_mask(tris: np.ndarray, rvec, tvec, K, shape, scale: int = 1) -> np.ndarray:
    """Binary silhouette of a triangle soup at 1/scale resolution. Back-facing triangles included (silhouette)."""
    h, w = shape[0] // scale, shape[1] // scale
    Ks = K.copy(); Ks[:2] /= scale
    R, _ = cv2.Rodrigues(np.asarray(rvec, float))
    cam = tris.reshape(-1, 3) @ R.T + np.asarray(tvec, float).reshape(1, 3)
    if (cam[:, 2] <= 1.0).any():   # behind the camera: drop those triangles
        ok = (cam[:, 2] > 1.0).reshape(-1, 3).all(1)
    else:
        ok = np.ones(len(tris), bool)
    pix = (cam[:, :2] / cam[:, 2:3]) * np.array([Ks[0, 0], Ks[1, 1]]) + np.array([Ks[0, 2], Ks[1, 2]])
    pix = pix.reshape(-1, 3, 2)[ok]
    mask = np.zeros((h, w), np.uint8)
    pts = np.round(pix).astype(np.int32)
    # one call per triangle: a single fillPoly call with many polygons uses the even-odd rule (overlaps cancel)
    for t in pts:
        cv2.fillConvexPoly(mask, t, 255)
    return mask


def white_mask(img: np.ndarray, s_max: int = 60, v_min: int = 150) -> np.ndarray:
    """Mask of white (3D-printed PLA) pixels: low saturation, high value."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[:, :, 1] < s_max) & (hsv[:, :, 2] > v_min)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return m


def pose_from_points(obj: np.ndarray, img_pts: np.ndarray, K: np.ndarray):
    ok, rvec, tvec = cv2.solvePnP(obj.astype(np.float64), img_pts.astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
    assert ok
    return rvec.ravel(), tvec.ravel()


def camera_center(rvec, tvec) -> np.ndarray:
    R, _ = cv2.Rodrigues(np.asarray(rvec, float))
    return (-R.T @ np.asarray(tvec, float).reshape(3)).ravel()
