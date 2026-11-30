"""Synthetic training frames with exact labels: plan -> camera remap + appearance randomisation.

Why remap (render once, warp many): the printed track is planar, so the image of every floor pixel
is the plan seen through a pinhole camera with radial distortion. For each output pixel we invert
the distortion (Newton), intersect the ray with z = 0 and read the plan raster there. The SAME
function gives the labels (class and track-plane x, y of every label pixel), so a label is exact by
construction and costs no rendering; 3D things (foam walls, the car, people, desks) are drawn on top
in image space through the same camera and mark their pixels as occluded. A full 3D rasteriser would
add shading but no label accuracy; the appearance gap is attacked with randomisation instead.

Conventions: realtrack's (geometry.py): X_cam = R X + t, x right, y down, a pixel's index is its
coordinate; resizing by s maps u -> (u + 0.5) s - 0.5. Cameras are sampled at a reference long side
of 1920 px (the resolution realtrack's calibrations are stored at). The network input is the frame
resized to a long side of NET px and letterboxed (centred, zero padding) to NET x NET; labels are on
the stride-2 grid (NET/2 x NET/2) of that letterboxed frame.

Determinism: frame i of stream `seed` uses np.random.default_rng([seed, i]) only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from . import _paths
from . import tracks as T
from realtrack.geometry import Camera

# Height of the LED the renderer draws on the car (m): metrics.H_LED (= realtrack's H_LED_M, 0.09 m measured
# 2026-11-09). Pools generated BEFORE that date (every pool in runs/, and the networks trained on them) carry
# the LED at LED_HEIGHT_LEGACY_POOL_M; they were NOT regenerated. New pools record their height in meta.npz
# (`led_h_m`), old ones are read as LED_HEIGHT_LEGACY_POOL_M (data.Pool_.led_h_m).
from .metrics import H_LED as LED_HEIGHT_M
LED_HEIGHT_LEGACY_POOL_M = 0.12

NET = 256              # network input side
LBL = NET // 2         # label grid side
SS = 2                 # supersampling of the render (long side SS * NET)
LREF = 1920            # reference long side of the sampled cameras
TRACK_P = {"quarter": 0.45, "oval": 0.30, "reinvent": 0.25}

cv2.setNumThreads(1)


# ----------------------------------------------------------------------------- geometry helpers
def undistort_norm(xd, yd, k1, k2, iters=8):
    """Distorted normalised coordinates -> ideal (Newton on r, fixed iterations; |k| < 0.5)."""
    if k1 == 0 and k2 == 0:
        return xd, yd
    rd = np.sqrt(xd * xd + yd * yd)
    r = rd.copy()
    for _ in range(iters):
        r2 = r * r
        g = r * (1 + k1 * r2 + k2 * r2 * r2) - rd
        dg = 1 + 3 * k1 * r2 + 5 * k2 * r2 * r2
        r = np.maximum(r - g / np.where(np.abs(dg) < 1e-6, 1e-6, dg), 0)
    k = np.where(rd > 1e-12, r / np.maximum(rd, 1e-12), 1.0)
    return xd * k, yd * k


def floor_points(cam: Camera, u: np.ndarray, v: np.ndarray, z: float = 0.0):
    """Reference pixels (any shape) -> world (x, y) on the plane z, NaN for rays not reaching it."""
    xn, yn = undistort_norm((u - cam.cx) / cam.f, (v - cam.cy) / cam.f, cam.k1, cam.k2)
    Rt = cam.R.T
    dx = Rt[0, 0] * xn + Rt[0, 1] * yn + Rt[0, 2]
    dy = Rt[1, 0] * xn + Rt[1, 1] * yn + Rt[1, 2]
    dz = Rt[2, 0] * xn + Rt[2, 1] * yn + Rt[2, 2]
    C = cam.center
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = (z - C[2]) / dz
    lam = np.where(lam > 0, lam, np.nan)
    return np.stack([C[0] + lam * dx, C[1] + lam * dy], -1)


def look_camera(C, fwd, roll, f, cx, cy, W, H, k1=0.0, k2=0.0) -> Camera:
    fwd = np.asarray(fwd, float) / np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    cr, sr = math.cos(roll), math.sin(roll)
    r2, d2 = cr * right + sr * down, -sr * right + cr * down
    R = np.stack([r2, d2, fwd])
    return Camera(float(f), float(cx), float(cy), R, -R @ np.asarray(C, float), int(W), int(H), k1=float(k1), k2=float(k2))


def distortion_ok(cam: Camera) -> bool:
    if not (cam.k1 or cam.k2):
        return True
    rmax = 1.2 * math.hypot(cam.width / 2, cam.height / 2) / cam.f
    r = np.linspace(0, rmax, 60)
    return bool(np.all(1 + 3 * cam.k1 * r ** 2 + 5 * cam.k2 * r ** 4 > 0.05))


@dataclass
class Letterbox:
    """Reference frame (W x H at long side LREF) -> NET x NET letterboxed network input."""
    W: int
    H: int

    @property
    def s(self):
        return NET / max(self.W, self.H)

    @property
    def size(self):            # resized (w, h) before padding
        return int(round(self.W * self.s)), int(round(self.H * self.s))

    @property
    def pad(self):
        w, h = self.size
        return (NET - w) // 2, (NET - h) // 2

    def net_to_ref(self, x, y):
        px, py = self.pad
        return (x - px + 0.5) / self.s - 0.5, (y - py + 0.5) / self.s - 0.5

    def ref_to_net(self, u, v):
        px, py = self.pad
        return (u + 0.5) * self.s - 0.5 + px, (v + 0.5) * self.s - 0.5 + py

    def label_grid_ref(self):
        """Reference coordinates of the LBL x LBL label-pixel centres (and an inside-image mask)."""
        a = np.arange(LBL, dtype=np.float64)
        xs, ys = np.meshgrid(2 * a + 0.5, 2 * a + 0.5)        # label pixel centre in NET coords
        u, v = self.net_to_ref(xs, ys)
        w, h = self.size
        px, py = self.pad
        inside = (xs >= px - 0.5) & (xs <= px + w - 0.5) & (ys >= py - 0.5) & (ys <= py + h - 0.5)
        return u, v, inside

    def to_net_image(self, img: np.ndarray) -> np.ndarray:
        """Full-resolution frame (any size with this aspect) -> NET x NET letterboxed uint8."""
        w, h = self.size
        small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        out = np.zeros((NET, NET, 3), np.uint8)
        px, py = self.pad
        out[py:py + h, px:px + w] = small
        return out


# ----------------------------------------------------------------------------- textures
@lru_cache(maxsize=None)
def _textures():
    d = _paths.GENESIS_ASSETS / "tracks" / "reinvent" / "textures"
    out = {}
    for n in ("Brick_DIFF.jpg", "Carpet_Office_DIFF.jpg", "Concrete_DIFF.jpg", "Wood_Panels_DIFF.jpg", "Grass_DIFF.png", "Road_DIFF.png"):
        im = cv2.imread(str(d / n))
        if im is not None:
            out[n.split("_")[0].split(".")[0].lower()] = cv2.resize(im, (512, 512), interpolation=cv2.INTER_AREA)
    return out


def _procedural_texture(rng, size=256):
    """Random smooth colour noise (several octaves) as a BGR texture."""
    acc = np.zeros((size, size, 3), np.float32)
    for o in range(4):
        n = 4 * 2 ** o
        g = rng.random((n, n, 3)).astype(np.float32)
        acc += cv2.resize(g, (size, size), interpolation=cv2.INTER_CUBIC) / (2 ** o)
    acc -= acc.min()
    acc /= max(acc.max(), 1e-6)
    base = rng.uniform(30, 220, 3)
    amp = rng.uniform(20, 90)
    return np.clip(base + amp * (acc - 0.5) * 2, 0, 255).astype(np.uint8)


def _sample_tex(tex, xy, scale, theta, off):
    """Sample a tiled texture at plane coordinates (metres). scale = texture px per metre."""
    c, s = math.cos(theta), math.sin(theta)
    x, y = xy[..., 0], xy[..., 1]
    mx = ((c * x - s * y) * scale + off[0]).astype(np.float32)
    my = ((s * x + c * y) * scale + off[1]).astype(np.float32)
    mx = np.nan_to_num(mx, nan=0.0)
    my = np.nan_to_num(my, nan=0.0)
    return cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def _hsv_colour(rng, h, s, v):
    """BGR uint8 from HSV ranges (h in degrees)."""
    hh = rng.uniform(*h) % 360 if isinstance(h, tuple) else h
    px = np.uint8([[[int(hh / 2) % 180, int(rng.uniform(*s) * 255), int(rng.uniform(*v) * 255)]]])
    return cv2.cvtColor(px, cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)


def class_colours(rng):
    """Per-class base colours (BGR float). 0 = floor (textured separately)."""
    if rng.random() < 0.85:
        margin = _hsv_colour(rng, (95, 160), (0.12, 0.55), (0.35, 0.92))     # greens / mint
    else:
        margin = _hsv_colour(rng, (0, 360), (0.0, 0.6), (0.3, 0.95))
    road = _hsv_colour(rng, (0, 360), (0.0, 0.3), (0.06, 0.40))
    line = _hsv_colour(rng, (0, 360), (0.0, 0.15), (0.62, 1.0))
    dash = _hsv_colour(rng, (18, 55), (0.45, 1.0), (0.55, 1.0))
    return np.stack([np.zeros(3, np.float32), margin, road, line, dash])


# ----------------------------------------------------------------------------- camera sampling
def sample_camera(rng, L: T.Layout, max_tries=60):
    r = rng.random()
    W, H = (1920, 1080) if r < 0.78 else ((1080, 1920) if r < 0.95 else (1920, 1440))
    hfov = math.radians(rng.uniform(48, 88))
    f = (max(W, H) / 2) / math.tan(hfov / 2)
    cx = W / 2 + rng.normal(0, 0.008 * LREF)
    cy = H / 2 + rng.normal(0, 0.008 * LREF)
    k1 = rng.uniform(-0.12, 0.20)
    k2 = rng.uniform(-0.05, 0.05) if rng.random() < 0.3 else 0.0
    cam = None
    lab_like = rng.random() < 0.4          # a phone at head height looking over most of the layout
    for _ in range(max_tries):
        if lab_like:
            c0 = L.eval_pts.mean(0) if L.name != "quarter" else np.array([-0.6, 1.1])
            tgt = c0 + rng.normal(0, 0.6 if L.name == "quarter" else 1.2, 2)
            h = rng.uniform(1.2, 2.6)
            rho = rng.uniform(1.5, 4.2)
        else:
            tgt = L.road_pts[rng.integers(len(L.road_pts))] + rng.normal(0, 0.4, 2)
            h = rng.uniform(0.7, 3.0)
            rho = rng.uniform(0.5, 4.5)
        az = rng.uniform(0, 2 * math.pi)
        C = np.array([tgt[0] + rho * math.cos(az), tgt[1] + rho * math.sin(az), h])
        look = np.r_[tgt + rng.normal(0, 0.35, 2), 0.0]
        fwd = look - C
        fwd /= np.linalg.norm(fwd)
        if math.degrees(math.asin(-fwd[2])) < 12:
            continue
        roll = math.radians(float(np.clip(rng.normal(0, 4), -12, 12)))
        cam = look_camera(C, fwd, roll, f, cx, cy, W, H, k1, k2)
        if not distortion_ok(cam):
            cam = look_camera(C, fwd, roll, f, cx, cy, W, H, 0.0, 0.0)
        p = cam.project(L.eval_pts)
        ok = np.isfinite(p).all(1) & (p[:, 0] >= 0) & (p[:, 0] < W) & (p[:, 1] >= 0) & (p[:, 1] < H)
        if ok.sum() >= 25:
            return cam
    return cam


# ----------------------------------------------------------------------------- 3D overlays
def _poly_px(cam: Camera, P3: np.ndarray, s_r: float):
    p = cam.project(P3)
    if not np.isfinite(p).all():
        p = p[np.isfinite(p).all(1)]
        if len(p) < 3:
            return None
    q = (p + 0.5) * s_r - 0.5
    if np.abs(q).max() > 1e5:
        return None
    return np.round(q * 16).astype(np.int32)


def _edge_pts(a, b, n=16):
    t = np.linspace(0, 1, n)[:, None]
    return a[None] * (1 - t) + b[None] * t


def wall_polys(rng, cam: Camera, L: T.Layout, s_r):
    out = []
    off = rng.uniform(0.0, 0.05)
    hgt = rng.uniform(0.22, 0.6)
    x0, y0, x1, y1 = L.x0 - off, L.y0 - off, L.x1 + off, L.y1 + off
    sides = [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]
    C = cam.center
    for a, b in sides:
        if rng.random() > 0.8:
            continue
        a3, b3 = np.r_[a, 0.0], np.r_[b, 0.0]
        a3t, b3t = np.r_[a, hgt], np.r_[b, hgt]
        P = np.vstack([_edge_pts(a3, b3), _edge_pts(b3, b3t, 4), _edge_pts(b3t, a3t), _edge_pts(a3t, a3, 4)])
        q = _poly_px(cam, P, s_r)
        if q is not None:
            mid = (np.r_[a, 0] + np.r_[b, 0]) / 2
            out.append((float(np.linalg.norm(mid[:2] - C[:2])), q))
    out.sort(key=lambda t: -t[0])
    return [q for _, q in out]


def car_faces(cam: Camera, xy, heading, L_=0.32, W_=0.19, z0=0.03, z1=0.14):
    c, s = math.cos(heading), math.sin(heading)
    fwd, lat = np.array([c, s]), np.array([-s, c])
    corners = []
    for a in (-0.5, 0.5):
        for b in (-0.5, 0.5):
            corners.append(np.asarray(xy) + fwd * a * L_ + lat * b * W_)
    rr, rf, fr, ff = corners[0], corners[1], corners[2], corners[3]   # (rear,right) (rear,left) (front,right) (front,left)
    base = [rr, fr, ff, rf]
    faces = []
    Cc = cam.center
    for i in range(4):
        a, b = base[i], base[(i + 1) % 4]
        F = np.array([np.r_[a, z0], np.r_[b, z0], np.r_[b, z1], np.r_[a, z1]])
        faces.append(("side", F))
    faces.append(("top", np.array([np.r_[p, z1] for p in base])))
    out = []
    for kind, F in faces:
        d = float(np.linalg.norm(F.mean(0) - Cc))
        out.append((d, kind, F))
    out.sort(key=lambda t: -t[0])
    led = np.r_[np.asarray(xy) - fwd * 0.5 * L_, LED_HEIGHT_M]
    return out, led


# ----------------------------------------------------------------------------- the renderer
def render(idx: int, seed: int = 0, track: str | None = None, dr: bool = True, car_p: float = 0.5,
           marker: np.ndarray | None = None, cam: Camera | None = None, marker_r: float = 0.015):
    """Render one synthetic frame. Returns a dict (see bottom). `marker` = plane points drawn as
    pure red discs (radius marker_r, default 1.5 cm) on the plan, for the label test; `cam` forces the camera."""
    rng = np.random.default_rng([seed, idx])
    if track is None:
        names = list(TRACK_P)
        track = names[int(rng.choice(len(names), p=np.array([TRACK_P[n] for n in names])))]
    L = T.get(track)
    if cam is None:
        cam = sample_camera(rng, L)
    W, H = cam.width, cam.height
    lb = Letterbox(W, H)
    wn, hn = lb.size
    Wr, Hr = SS * wn, SS * hn
    s_r = Wr / W
    ii, jj = np.meshgrid(np.arange(Wr, dtype=np.float64), np.arange(Hr, dtype=np.float64))
    u, v = (ii + 0.5) / s_r - 0.5, (jj + 0.5) / s_r - 0.5
    xy = floor_points(cam, u, v)                         # (Hr, Wr, 2)
    valid = np.isfinite(xy[..., 0])
    pp = L.to_plan_px(np.where(valid[..., None], xy, -1e4))
    cls = cv2.remap(L.classes, pp[..., 0].astype(np.float32), pp[..., 1].astype(np.float32),
                    cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    cls[~valid] = 0

    # ---- colour the plane
    cols = class_colours(rng) if dr else np.float32([[0, 0, 0], [150, 190, 140], [51, 43, 41], [235, 235, 235], [26, 166, 242]])
    img = cols[cls]
    texs = _textures()
    if dr:
        keys = sorted(texs)
        # mat detail texture (multiplicative, plane-mapped)
        dt = texs[keys[rng.integers(len(keys))]]
        g = cv2.cvtColor(_sample_tex(dt, xy, rng.uniform(150, 600), rng.uniform(0, 6.3), rng.uniform(0, 512, 2)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        g = (g - g.mean()) / (g.std() + 1e-6)
        img *= (1 + rng.uniform(0.0, 0.12) * g)[..., None]
        # wrinkles: low-frequency sinusoids + a few creases in plane coordinates
        xv, yv = np.nan_to_num(xy[..., 0]), np.nan_to_num(xy[..., 1])
        mod = np.ones_like(xv, dtype=np.float32)
        for _ in range(rng.integers(0, 4)):
            th = rng.uniform(0, math.pi)
            k = 2 * math.pi / rng.uniform(0.3, 2.5)
            mod += rng.uniform(0, 0.08) * np.sin(k * (math.cos(th) * xv + math.sin(th) * yv) + rng.uniform(0, 6.3)).astype(np.float32)
        for _ in range(rng.integers(0, 6)):
            p0 = L.road_pts[rng.integers(len(L.road_pts))] + rng.normal(0, 0.8, 2)
            th = rng.uniform(0, math.pi)
            dist = np.abs(-math.sin(th) * (xv - p0[0]) + math.cos(th) * (yv - p0[1]))
            along = np.abs(math.cos(th) * (xv - p0[0]) + math.sin(th) * (yv - p0[1]))
            wdt = rng.uniform(0.005, 0.03)
            mod += (rng.uniform(-0.15, 0.25) * np.exp(-(dist / wdt) ** 2) * (along < rng.uniform(0.2, 1.5))).astype(np.float32)
        img *= np.where(cls[..., None] > 0, mod[..., None], 1.0)
        # printed logo / text on the margin (low contrast)
        if rng.random() < 0.5:
            tw = 600
            timg = np.zeros((200, tw), np.uint8)
            txt = "".join(rng.choice(list("LARAPUCRIODEEPRACER"), rng.integers(3, 7)))
            cv2.putText(timg, txt, (10, 160), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(3, 5), 255, int(rng.integers(6, 20)))
            wm = rng.uniform(0.5, 1.5)
            c0 = L.road_pts[rng.integers(len(L.road_pts))] + rng.normal(0, 1.0, 2)
            th = rng.uniform(0, 6.3)
            cth, sth = math.cos(th), math.sin(th)
            X, Y = xv - c0[0], yv - c0[1]
            mx = ((cth * X - sth * Y) / wm * tw + tw / 2).astype(np.float32)
            my = ((sth * X + cth * Y) / wm * tw + 100).astype(np.float32)
            tm = cv2.remap(timg, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 127
            fac = rng.uniform(0.8, 0.95) if rng.random() < 0.7 else rng.uniform(1.05, 1.2)
            img[tm & (cls == 1)] *= fac
        # floor outside the mat (plane-mapped texture) and background above the horizon
        if rng.random() < 0.7:
            ft = texs[keys[rng.integers(len(keys))]]
        else:
            ft = _procedural_texture(rng)
        flo = _sample_tex(ft, xy, rng.uniform(60, 500), rng.uniform(0, 6.3), rng.uniform(0, 512, 2)).astype(np.float32)
        flo *= rng.uniform(0.5, 1.3, 3).astype(np.float32)
        m0 = (cls == 0) & valid
        img[m0] = flo[m0]
        bg = cv2.resize(_procedural_texture(rng, 64), (Wr, Hr), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        img[~valid] = bg[~valid]
    else:
        img[(cls == 0)] = (90, 90, 90)
    if marker is not None:
        mk = np.zeros(cls.shape, bool)
        for p in np.atleast_2d(marker):
            mk |= ((xy[..., 0] - p[0]) ** 2 + (xy[..., 1] - p[1]) ** 2) < marker_r ** 2
        img[mk] = (0, 0, 255)
    img = np.clip(img, 0, 255).astype(np.uint8)
    occ = np.zeros(cls.shape, np.uint8)

    # ---- 3D overlays: walls, car; image-space clutter
    if dr and rng.random() < (0.85 if L.walls else 0.25):
        wc = _hsv_colour(rng, (100, 160), (0.3, 0.9), (0.15, 0.55)) if rng.random() < 0.75 else _hsv_colour(rng, (0, 360), (0, 1), (0.1, 0.9))
        for q in wall_polys(rng, cam, L, s_r):
            m = np.zeros(cls.shape, np.uint8)
            cv2.fillPoly(m, [q], 1, cv2.LINE_8, 4)
            sh = rng.uniform(0.7, 1.15)
            img[m > 0] = np.clip(wc * sh + rng.normal(0, 6, 3), 0, 255)
            occ |= m
    car = None
    if dr and rng.random() < car_p:
        for _ in range(10):
            j = rng.integers(len(L.road_pts))
            p = L.road_pts[j] + rng.normal(0, 0.12, 2)
            s_, _, hd = L.centreline.project(p[None])
            hd = float(hd[0]) if np.isfinite(hd[0]) else rng.uniform(0, 6.3)
            if rng.random() < 0.5:
                hd += math.pi
            hd += rng.normal(0, 0.25)
            faces, led = car_faces(cam, p, hd)
            lp = cam.project(led[None])[0]
            if np.isfinite(lp).all() and 0 <= lp[0] < W and 0 <= lp[1] < H:
                shell = _hsv_colour(rng, (0, 360), (0, 0.8), (0.05, 0.8))
                for d_, kind, F in faces:
                    q = _poly_px(cam, F, s_r)
                    if q is None:
                        continue
                    m = np.zeros(cls.shape, np.uint8)
                    cv2.fillPoly(m, [q], 1, cv2.LINE_8, 4)
                    img[m > 0] = np.clip(shell * (1.25 if kind == "top" else 0.8), 0, 255)
                    occ |= m
                led_r = (lp + 0.5) * s_r - 0.5
                dist = float(np.linalg.norm(led - cam.center))
                rad = max(1.5, 0.015 * cam.f * s_r / dist)
                cv2.circle(img, tuple(np.round(led_r * 16).astype(int)), int(rad * 2.2 * 16), (255, 120, 40), -1, cv2.LINE_AA, 4)
                cv2.circle(img, tuple(np.round(led_r * 16).astype(int)), int(rad * 16), (255, 230, 200), -1, cv2.LINE_AA, 4)
                car = dict(xy=p.tolist(), heading=hd, led_xy=led[:2].tolist(), led_px=lp.tolist())
                break
    if dr:
        _clutter(rng, img, occ, Wr, Hr)

    cls_occ = cls.copy()
    cls_occ[occ > 0] = 0

    # ---- photometric randomisation
    if dr:
        f = img.astype(np.float32)
        if rng.random() < 0.5:                       # glare
            yy, xx = np.mgrid[0:Hr, 0:Wr].astype(np.float32)
            for _ in range(rng.integers(1, 4)):
                c0 = rng.uniform([0, 0], [Wr, Hr])
                ax = rng.uniform(0.04, 0.3) * Wr
                ay = ax * rng.uniform(0.3, 1.0)
                th = rng.uniform(0, math.pi)
                X, Y = xx - c0[0], yy - c0[1]
                Xr, Yr = math.cos(th) * X + math.sin(th) * Y, -math.sin(th) * X + math.cos(th) * Y
                f += rng.uniform(40, 230) * np.exp(-((Xr / ax) ** 2 + (Yr / ay) ** 2))[..., None]
        if rng.random() < 0.35:                      # shadows
            m = np.zeros((Hr, Wr), np.float32)
            for _ in range(rng.integers(1, 3)):
                pts = rng.uniform([0, 0], [Wr, Hr], (rng.integers(3, 7), 2)).astype(np.int32)
                cv2.fillPoly(m, [cv2.convexHull(pts)], 1.0)
            m = cv2.GaussianBlur(m, (0, 0), rng.uniform(2, 20))
            f *= (1 - rng.uniform(0.15, 0.55) * m)[..., None]
        if rng.random() < 0.3:                       # vignetting
            yy, xx = np.mgrid[0:Hr, 0:Wr].astype(np.float32)
            r2 = ((xx - Wr / 2) ** 2 + (yy - Hr / 2) ** 2) / (0.25 * (Wr ** 2 + Hr ** 2))
            f *= (1 - rng.uniform(0.1, 0.5) * r2)[..., None]
        f = f * rng.uniform(0.55, 1.5)               # exposure
        f *= rng.uniform(0.82, 1.18, 3).astype(np.float32)   # white balance
        gray = f.mean(2, keepdims=True)
        f = gray + (f - gray) * rng.uniform(0.5, 1.4)        # saturation
        f = 255 * (np.clip(f, 0, 255) / 255) ** rng.uniform(0.7, 1.45)
        img = np.clip(f, 0, 255).astype(np.uint8)

    small = cv2.resize(img, (wn, hn), interpolation=cv2.INTER_AREA)
    if dr:
        if rng.random() < 0.6:
            small = cv2.GaussianBlur(small, (0, 0), rng.uniform(0.3, 1.3))
        if rng.random() < 0.15:
            k = int(rng.integers(3, 7))
            ker = np.zeros((k, k), np.float32)
            ker[k // 2] = 1.0 / k
            M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1)
            ker = cv2.warpAffine(ker, M, (k, k))
            small = cv2.filter2D(small, -1, ker / max(ker.sum(), 1e-6))
        n = rng.normal(0, rng.uniform(0, 6), small.shape)
        small = np.clip(small.astype(np.float32) + n, 0, 255).astype(np.uint8)
        if rng.random() < 0.7:
            ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 96))])
            small = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    net = np.zeros((NET, NET, 3), np.uint8)
    px, py = lb.pad
    net[py:py + hn, px:px + wn] = small

    # ---- labels on the stride-2 grid of the letterboxed frame
    lu, lv, inside = lb.label_grid_ref()
    lxy = floor_points(cam, lu, lv).astype(np.float32)
    ri = np.clip(np.round((lu + 0.5) * s_r - 0.5).astype(int), 0, Wr - 1)
    rj = np.clip(np.round((lv + 0.5) * s_r - 0.5).astype(int), 0, Hr - 1)
    seg = cls_occ[rj, ri].astype(np.uint8)
    seg[~inside] = 0
    lxy[seg == 0] = np.nan
    return dict(image=net, seg=seg, xy=lxy, track=track, track_id=T.TRACK_NAMES.index(track), camera=cam,
                letterbox=lb, car=car, render=img if marker is not None else None)


def _clutter(rng, img, occ, Wr, Hr):
    """Image-space distractors that occlude the plane: desks, monitors, people, small objects,
    yellow and white distractors (the dash and line colours off the track)."""
    def fill(pts, colour, tex=None):
        m = np.zeros((Hr, Wr), np.uint8)
        cv2.fillPoly(m, [pts.astype(np.int32)], 1)
        if tex is not None:
            t = cv2.resize(tex, (Wr, Hr))
            img[m > 0] = t[m > 0]
        else:
            img[m > 0] = np.clip(colour + rng.normal(0, 5, 3), 0, 255)
        occ[:] |= m
    texs = _textures()
    if rng.random() < 0.45:                  # desk-like quads from a border
        for _ in range(rng.integers(1, 3)):
            side = rng.integers(4)
            a = rng.uniform(0.15, 0.6)
            span = sorted(rng.uniform(0, 1, 2))
            if side == 0:
                P = np.array([[span[0] * Wr, 0], [span[1] * Wr, 0], [span[1] * Wr + rng.normal(0, 40), a * Hr], [span[0] * Wr + rng.normal(0, 40), a * Hr * rng.uniform(0.6, 1.2)]])
            elif side == 1:
                P = np.array([[Wr, span[0] * Hr], [Wr, span[1] * Hr], [Wr * (1 - a), span[1] * Hr], [Wr * (1 - a * rng.uniform(0.6, 1.2)), span[0] * Hr]])
            elif side == 2:
                P = np.array([[span[0] * Wr, Hr], [span[1] * Wr, Hr], [span[1] * Wr, Hr * (1 - a)], [span[0] * Wr, Hr * (1 - a * rng.uniform(0.6, 1.2))]])
            else:
                P = np.array([[0, span[0] * Hr], [0, span[1] * Hr], [Wr * a, span[1] * Hr], [Wr * a * rng.uniform(0.6, 1.2), span[0] * Hr]])
            if rng.random() < 0.5 and "wood" in texs:
                fill(P, None, texs["wood"])
            else:
                fill(P, _hsv_colour(rng, (0, 360), (0, 0.8), (0.2, 0.95)))
    if rng.random() < 0.3:                   # monitor with bright strokes
        c = rng.uniform([0, 0], [Wr, Hr])
        w, h = rng.uniform(0.1, 0.3) * Wr, rng.uniform(0.08, 0.25) * Hr
        P = np.array([[c[0], c[1]], [c[0] + w, c[1] + rng.normal(0, 8)], [c[0] + w, c[1] + h], [c[0], c[1] + h]])
        fill(P, np.float32([20, 20, 20]))
        for _ in range(rng.integers(1, 4)):
            p0 = (c + rng.uniform([0, 0], [w, h])).astype(int)
            cv2.putText(img, "".join(rng.choice(list("night0.7day4colab"), 4)), tuple(int(t) for t in p0), cv2.FONT_HERSHEY_SIMPLEX,
                        rng.uniform(0.5, 1.5), (240, 240, 240), int(rng.integers(1, 4)))
    if rng.random() < 0.25:                  # a person entering from a border
        side = rng.integers(4)
        c = np.array([rng.uniform(0, Wr), rng.uniform(0, Hr)])
        c[side % 2] = [0, Wr, Hr, 0][side] if side in (1, 2) else 0
        ax, ay = rng.uniform(0.08, 0.3) * Wr, rng.uniform(0.15, 0.5) * Hr
        m = np.zeros((Hr, Wr), np.uint8)
        cv2.ellipse(m, (int(c[0]), int(c[1])), (int(ax), int(ay)), rng.uniform(0, 180), 0, 360, 1, -1)
        img[m > 0] = np.clip(_hsv_colour(rng, (0, 360), (0, 0.7), (0.05, 0.8)) + rng.normal(0, 8, 3), 0, 255)
        occ[:] |= m
    for _ in range(rng.integers(0, 6)):      # small objects (tape rolls, cups), also on the mat
        c = rng.uniform([0, 0], [Wr, Hr])
        r_ = rng.uniform(3, 25)
        m = np.zeros((Hr, Wr), np.uint8)
        cv2.ellipse(m, (int(c[0]), int(c[1])), (int(r_), int(r_ * rng.uniform(0.4, 1))), rng.uniform(0, 180), 0, 360, 1, -1)
        img[m > 0] = _hsv_colour(rng, (0, 360), (0, 1), (0.2, 1.0))
        occ[:] |= m
    if rng.random() < 0.35:                  # yellow / white distractors (strips, cables, tape)
        for _ in range(rng.integers(1, 5)):
            p0 = rng.uniform([0, 0], [Wr, Hr])
            p1 = p0 + rng.normal(0, 60, 2)
            col = _hsv_colour(rng, (18, 55), (0.5, 1), (0.6, 1)) if rng.random() < 0.5 else _hsv_colour(rng, (0, 360), (0, 0.1), (0.75, 1))
            m = np.zeros((Hr, Wr), np.uint8)
            cv2.line(m, tuple(p0.astype(int)), tuple(p1.astype(int)), 1, int(rng.integers(2, 9)))
            img[m > 0] = col
            occ[:] |= m


# ----------------------------------------------------------------------------- preview CLI
def preview(out_dir: str, n: int = 24, seed: int = 0):
    import os
    os.makedirs(out_dir, exist_ok=True)
    pal = np.array([[0, 0, 0], [60, 140, 60], [90, 60, 60], [255, 255, 255], [0, 200, 255]], np.uint8)
    tiles = []
    for i in range(n):
        d = render(i, seed)
        im = d["image"].copy()
        segc = cv2.resize(pal[d["seg"]], (NET, NET), interpolation=cv2.INTER_NEAREST)
        # coordinate check: project the track's eval points with the label camera, draw them
        lb = d["letterbox"]
        p = d["camera"].project(T.get(d["track"]).eval_pts)
        q = np.stack(lb.ref_to_net(p[:, 0], p[:, 1]), -1)
        ov = im.copy()
        for x, y in q[np.isfinite(q).all(1)]:
            if 0 <= x < NET and 0 <= y < NET:
                cv2.circle(ov, (int(round(x)), int(round(y))), 1, (0, 0, 255), -1)
        cv2.putText(im, f"{d['track']}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        tiles.append(np.hstack([im, ov, segc]))
    rows = [np.hstack(tiles[i:i + 2]) for i in range(0, n, 2)]
    sheet = np.vstack(rows)
    cv2.imwrite(os.path.join(out_dir, f"synth_preview_seed{seed}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return sheet


if __name__ == "__main__":
    import argparse
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", default=None)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bench", type=int, default=0)
    a = ap.parse_args()
    if a.preview:
        preview(a.preview, a.n, a.seed)
    if a.bench:
        t = time.time()
        for i in range(a.bench):
            render(i, 99)
        print(f"{(time.time() - t) / a.bench * 1000:.1f} ms / frame")
