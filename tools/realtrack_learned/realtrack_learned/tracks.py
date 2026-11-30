"""The three track layouts as planar plans: class rasters, evaluation points, symmetry groups.

Classes (uint8): 0 = not the printed mat (floor, walls, anything), 1 = mat margin (printed, no
marking), 2 = road (asphalt), 3 = white border line, 4 = yellow centre dash.

Layouts (all metres, z = 0 is the floor):
- ``quarter``: the walled quarter tile of the lab, in realtrack's design frame (trackmodel.py:
  corner C at the origin, straight along +x at y = R from x = 0 to 1.25, arc to the U-bend apex at
  (-R, 0)); the print is 3.45 x 2.20 m: x in [-2.20, 1.25], y in [0, 2.20].
- ``oval``: the full stadium of the same design (the tile mirrored about x = 1.25 and y = 0; the
  "smaller variant of the Oval track" of the dissertation plan), print 6.90 x 4.40 m. Its plan is
  symmetric under the 180-degree rotation about (1.25, 0): a camera and its rotated copy see the
  same image, so its coordinates are learned and scored modulo that rotation.
- ``reinvent``: genesis ``routes/reinvent_base.npy`` (centre / inner / outer road edges) drawn in
  genesis' procedural look: 0.04 m white strips outside the road edges, 0.30 m dashes every 0.65 m,
  0.05 m wide; margin 0.40 m around the outer lines' bounding box (the size of a future print is not
  known; this is an assumption).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np

from . import _paths  # noqa: F401  (realtrack on sys.path)
from realtrack.trackmodel import Centreline, TrackSpec, quarter_point, stadium_centreline

RES = 0.005            # plan raster resolution, m / px
SHIFT = 4              # fillPoly fixed-point bits (1/16 px)
TRACK_NAMES = ("quarter", "oval", "reinvent")
CLASS_NAMES = ("outside", "margin", "road", "line", "dash")


@dataclass
class Layout:
    name: str
    x0: float
    y0: float
    x1: float
    y1: float
    classes: np.ndarray                      # (H, W) uint8 plan raster, row 0 = y1 (top)
    eval_pts: np.ndarray                     # (N, 2) line centres + dash centres (m)
    road_pts: np.ndarray                     # (M, 2) points on the road (|d| <= 0.27) for the car metric
    centreline: Centreline
    symmetries: list = field(default_factory=lambda: [np.eye(3)])   # 3x3 plane transforms (orientation-preserving)
    centre: tuple = (0.0, 0.0)               # coordinate normalisation
    scale: float = 1.0
    walls: bool = False                      # the lab tile is walled with foam

    @property
    def shape(self):
        return self.classes.shape

    def to_plan_px(self, xy: np.ndarray) -> np.ndarray:
        """Plane metres -> plan raster pixel coordinates (col, row) with pixel centres at integers."""
        xy = np.asarray(xy, float)
        return np.stack([(xy[..., 0] - self.x0) / RES - 0.5, (self.y1 - xy[..., 1]) / RES - 0.5], -1)

    def norm(self, xy):
        return (np.asarray(xy, np.float32) - np.asarray(self.centre, np.float32)) / np.float32(self.scale)

    def denorm(self, q):
        return np.asarray(q, np.float64) * self.scale + np.asarray(self.centre, np.float64)

    def class_at(self, xy: np.ndarray) -> np.ndarray:
        p = np.rint(self.to_plan_px(xy)).astype(int)
        h, w = self.classes.shape
        ok = (p[..., 0] >= 0) & (p[..., 0] < w) & (p[..., 1] >= 0) & (p[..., 1] < h)
        out = np.zeros(p.shape[:-1], np.uint8)
        out[ok] = self.classes[p[..., 1][ok], p[..., 0][ok]]
        return out


def _raster(x0, y0, x1, y1):
    w = int(math.ceil((x1 - x0) / RES))
    h = int(math.ceil((y1 - y0) / RES))
    return np.zeros((h, w), np.uint8)


def _fill(img, polys, value, x0, y1):
    pts = []
    for P in polys:
        q = np.stack([(P[:, 0] - x0) / RES - 0.5, (y1 - P[:, 1]) / RES - 0.5], -1)
        pts.append(np.round(q * (1 << SHIFT)).astype(np.int32))
    cv2.fillPoly(img, pts, int(value), lineType=cv2.LINE_8, shift=SHIFT)


# ----------------------------------------------------------------------------- quarter / oval
def _quarter_band(spec: TrackSpec, d_lo: float, d_hi: float, s_lo: float, s_hi: float, n: int = 400):
    s = np.linspace(s_lo, s_hi, n)
    return np.vstack([quarter_point(s, spec.R, d_hi, spec.straight), quarter_point(s[::-1], spec.R, d_lo, spec.straight)])


def _quarter_polys(spec: TrackSpec):
    """Polygons of one quarter (design frame): road, the two lines, the dashes."""
    s0 = spec.s_min
    road = [_quarter_band(spec, -spec.road / 2, spec.road / 2, s0, 0.0)]
    lines = [_quarter_band(spec, spec.road / 2, spec.half_width, s0, 0.0),
             _quarter_band(spec, -spec.half_width, -spec.road / 2, s0, 0.0)]
    p = spec.dash_period()
    L = p * spec.dash_nominal / (spec.dash_nominal + spec.gap_nominal)
    dashes = [_quarter_band(spec, -spec.dash_width / 2, spec.dash_width / 2, c - L / 2, c + L / 2, 40)
              for c in spec.dash_centres_s()]
    return road, lines, dashes


def _mirror(P, sx, sy, straight):
    Q = P.copy()
    if sx < 0:
        Q[:, 0] = 2 * straight - Q[:, 0]
    if sy < 0:
        Q[:, 1] = -Q[:, 1]
    return Q


def _quarter_eval(spec: TrackSpec):
    s = np.linspace(spec.s_min, 0.0, 120)
    pts = [quarter_point(s, spec.R, d, spec.straight) for d in (spec.e, -spec.e)]
    pts.append(quarter_point(spec.dash_centres_s(), spec.R, 0.0, spec.straight))
    return np.vstack(pts)          # == realtrack/dash-sequence PTS248 (both lines x 120 + 8 dashes)


def _quarter_road(spec: TrackSpec, step=0.05):
    s = np.arange(spec.s_min, 0.0, step)
    S, D = np.meshgrid(s, np.linspace(-0.27, 0.27, 7))
    return quarter_point(S.ravel(), spec.R, D.ravel(), spec.straight)


def build_quarter() -> Layout:
    spec = TrackSpec()
    x0, y0, x1, y1 = -2.20, 0.0, spec.straight, 2.20
    img = _raster(x0, y0, x1, y1)
    img[:] = 1
    road, lines, dashes = _quarter_polys(spec)
    _fill(img, road, 2, x0, y1)
    _fill(img, lines, 3, x0, y1)
    _fill(img, dashes, 4, x0, y1)
    return Layout("quarter", x0, y0, x1, y1, img, _quarter_eval(spec), _quarter_road(spec),
                  Centreline.from_quarter(spec.R, spec.straight), [np.eye(3)],
                  centre=((x0 + x1) / 2, (y0 + y1) / 2), scale=1.75, walls=True)


def build_oval() -> Layout:
    spec = TrackSpec()
    st = spec.straight
    x0, y0, x1, y1 = -2.20, -2.20, 2 * st + 2.20, 2.20
    img = _raster(x0, y0, x1, y1)
    img[:] = 1
    road, lines, dashes = _quarter_polys(spec)
    ev, rd = _quarter_eval(spec), _quarter_road(spec)
    evs, rds = [], []
    for sx in (1, -1):
        for sy in (1, -1):
            _fill(img, [_mirror(P, sx, sy, st) for P in road], 2, x0, y1)
            _fill(img, [_mirror(P, sx, sy, st) for P in lines], 3, x0, y1)
            _fill(img, [_mirror(P, sx, sy, st) for P in dashes], 4, x0, y1)
            evs.append(_mirror(ev, sx, sy, st))
            rds.append(_mirror(rd, sx, sy, st))
    pts, s, _ = stadium_centreline(spec.R, 2 * st)
    pts = np.vstack([pts, pts[:1]])
    s = np.r_[s, s[-1] + np.linalg.norm(pts[-1] - pts[-2])]
    rot = np.array([[-1, 0, 2 * st], [0, -1, 0], [0, 0, 1.0]])        # 180 deg about (1.25, 0)
    return Layout("oval", x0, y0, x1, y1, img, np.vstack(evs), np.vstack(rds), Centreline(pts, s),
                  [np.eye(3), rot], centre=(st, 0.0), scale=3.0)


# ----------------------------------------------------------------------------- reinvent_base
def _densify(P: np.ndarray, step: float = 0.01, closed: bool = True) -> np.ndarray:
    Q = np.vstack([P, P[:1]]) if closed else P
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    t = np.arange(0, s[-1], step)
    return np.column_stack([np.interp(t, s, Q[:, 0]), np.interp(t, s, Q[:, 1])])


def _ring_normals(P: np.ndarray) -> np.ndarray:
    d = np.roll(P, -1, axis=0) - np.roll(P, 1, axis=0)
    n = np.column_stack([-d[:, 1], d[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _offset_away(ring: np.ndarray, ref: np.ndarray, dist: float) -> np.ndarray:
    """Offset a closed ring by `dist`, away from the matching points of ring `ref`."""
    n = _ring_normals(ring)
    away = ring - ref
    sgn = np.sign((n * away).sum(1, keepdims=True))
    sgn[sgn == 0] = 1
    return ring + n * sgn * dist


def build_reinvent(line_width=0.04, dash_len=0.30, dash_gap=0.35, dash_w=0.05, margin=0.40) -> Layout:
    a = np.load(_paths.GENESIS_ASSETS / "routes" / "reinvent_base.npy").astype(float)
    if np.allclose(a[0, :2], a[-1, :2]):
        a = a[:-1]
    step = np.linalg.norm(np.roll(a[:, :2], -1, 0) - a[:, :2], axis=1)
    a = a[step >= 1e-3]
    C, I, O = a[:, 0:2], a[:, 2:4], a[:, 4:6]
    # densify all three with the same parameter so the rings stay in correspondence
    def dens(P):
        Q = np.vstack([P, P[:1]])
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C_closed, axis=0), axis=1))]
        tt = np.arange(0, t[-1], 0.01)
        return np.column_stack([np.interp(tt, t, Q[:, 0]), np.interp(tt, t, Q[:, 1])])
    C_closed = np.vstack([C, C[:1]])
    Cd, Id, Od = dens(C), dens(I), dens(O)
    Iline = _offset_away(Id, Od, line_width)
    Oline = _offset_away(Od, Id, line_width)
    xmin, ymin = Oline.min(0) - margin
    xmax, ymax = Oline.max(0) + margin
    x0, y0, x1, y1 = float(xmin), float(ymin), float(xmax), float(ymax)
    img = _raster(x0, y0, x1, y1)
    img[:] = 1
    tmp = np.zeros_like(img)
    _fill(tmp, [Oline], 3, x0, y1)
    _fill(tmp, [Od], 2, x0, y1)
    _fill(tmp, [Id], 3, x0, y1)
    _fill(tmp, [Iline], 1, x0, y1)
    img = np.where(tmp > 0, tmp, img).astype(np.uint8)
    # dashes along the centreline arclength
    seg = np.linalg.norm(np.diff(np.vstack([Cd, Cd[:1]]), axis=0), axis=1)
    cum = np.r_[0, np.cumsum(seg)]
    total = cum[-1]
    Cc = np.vstack([Cd, Cd[:1]])
    nC = _ring_normals(Cd)
    nC = np.vstack([nC, nC[:1]])
    dpolys, dcent = [], []
    s = 0.0
    while s + dash_len <= total:
        t = np.linspace(s, s + dash_len, 16)
        P = np.column_stack([np.interp(t, cum, Cc[:, 0]), np.interp(t, cum, Cc[:, 1])])
        N = np.column_stack([np.interp(t, cum, nC[:, 0]), np.interp(t, cum, nC[:, 1])])
        N /= np.linalg.norm(N, axis=1, keepdims=True)
        dpolys.append(np.vstack([P + N * dash_w / 2, (P - N * dash_w / 2)[::-1]]))
        dcent.append(P[8])
        s += dash_len + dash_gap
    _fill(img, dpolys, 4, x0, y1)
    # evaluation points: line centres every ~5 cm on both lines + dash centres
    Ilc, Olc = _offset_away(Id, Od, line_width / 2), _offset_away(Od, Id, line_width / 2)
    ev = np.vstack([Ilc[::5], Olc[::5], np.array(dcent)])
    # road points |d| <= 0.27 m
    hw = 0.5 * np.linalg.norm(Od - Id, axis=1, keepdims=True)
    u = (Od - Id) / np.maximum(2 * hw, 1e-9)
    rd = np.vstack([Cd[::5] + u[::5] * dd for dd in np.linspace(-0.27, 0.27, 7)])
    cl = Centreline(Cc, cum)
    return Layout("reinvent", x0, y0, x1, y1, img, ev, rd, cl, [np.eye(3)],
                  centre=((x0 + x1) / 2, (y0 + y1) / 2), scale=3.5)


@lru_cache(maxsize=None)
def get(name: str) -> Layout:
    return {"quarter": build_quarter, "oval": build_oval, "reinvent": build_reinvent}[name]()


def apply_T(T: np.ndarray, xy: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, float)
    return xy @ T[:2, :2].T + T[:2, 2]


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "plans.png"
    pal = np.array([[60, 60, 60], [140, 190, 150], [51, 43, 41], [235, 235, 235], [26, 166, 242]], np.uint8)
    tiles = []
    for n in TRACK_NAMES:
        L = get(n)
        im = pal[L.classes]
        s = 600 / im.shape[1]
        im = cv2.resize(im, (600, int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
        P = L.to_plan_px(L.eval_pts) * s
        for p in P:
            cv2.circle(im, tuple(np.round(p).astype(int)), 1, (0, 0, 255), -1)
        cv2.putText(im, f"{n} {L.x1 - L.x0:.2f}x{L.y1 - L.y0:.2f} m", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        tiles.append(im)
    H = sum(t.shape[0] for t in tiles)
    cv2.imwrite(out, np.vstack(tiles))
    print("wrote", out, H)
