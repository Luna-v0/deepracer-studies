"""Metric model of the lab track: the DESIGN of the printed quarter tile and its full stadium.

Source of the geometry (read-only): /home/lunav0/.SecretProjects/physical_track/render_quarter.py
(the user's design; the 1:1 print quarter_1to1.pdf is 345 x 220 cm, laid in a 350 x 225 cm room
walled with foam). All lengths here are metres.

    R_IN = 0.80   corner -> inner edge of the inner white line
    LINE = 0.04   white line width
    ROAD = 0.66   asphalt between the lines (outer edge to outer edge 0.74)
    R_MID = 1.17  centreline radius;  white-line centres at R_MID -+ 0.35
    STRAIGHT = 1.25  the tile's half-straight
    dashes: nominal 0.20 dash / 0.20 gap / 0.05 wide, stretched so 8 periods fill the quarter
            (period 0.38598 m), centred at (i + 1/2) * period from the U-bend apex

Design frame (shared by every camera placement and by the twin): corner C at the origin; the
tile's straight runs along +x at y = R_MID from x = 0 to 1.25 (its end is the far foam wall); the
arc goes from angle 90 deg (top, where the straight joins) to 180 deg, the U-BEND APEX at
(-R_MID, 0) on the tile's bottom edge. The full stadium is the tile mirrored about x = 1.25 and
y = 0.

Track coordinates (s, d):
    s = arc length along the centreline, s = 0 at the U-bend apex, INCREASING COUNTER-CLOCKWISE
        (seen from above): on the tile s runs from -3.088 m (far-wall end of the straight)
        through -1.838 m (straight/arc joint) to 0 (apex). ds/dt > 0 is CCW, ds/dt < 0 is CW.
    d = signed lateral offset from the centreline, POSITIVE TOWARD THE INFIELD (toward C),
        whatever the driving direction. The white lines' centres are at d = +-0.35, the asphalt
        edges at +-0.33, the outer edges of the lines at +-0.37.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.spatial import cKDTree

DESIGN_SOURCE = "/home/lunav0/.SecretProjects/physical_track/render_quarter.py"


@dataclass
class TrackSpec:
    """Track parameters, with provenance (design / measured / assumed) per field."""

    R: float = 1.17                     # centreline radius (m), design R_MID
    road: float = 0.66                  # asphalt width between the white lines (m)
    line_width: float = 0.04            # white line width (m)
    straight: float = 1.25              # the tile's (half) straight (m)
    dash_nominal: float = 0.20
    gap_nominal: float = 0.20
    dash_width: float = 0.05
    car_half_width: float = 0.10        # DeepRacer body half width (m) for the departure rule
    provenance: dict = field(default_factory=lambda: {
        "R": f"design: R_MID in {DESIGN_SOURCE}",
        "road": f"design: ROAD in {DESIGN_SOURCE}",
        "line_width": f"design: LINE in {DESIGN_SOURCE}",
        "straight": f"design: STRAIGHT in {DESIGN_SOURCE}",
        "car_half_width": "assumed: DeepRacer ~0.20 m wide",
    })

    @property
    def e(self) -> float:
        """Offset of the white lines' centres from the centreline (0.35 m by design)."""
        return self.road / 2 + self.line_width / 2

    @property
    def half_width(self) -> float:
        """Outer edges of the white lines (0.37 m by design)."""
        return self.road / 2 + self.line_width

    @property
    def off_track_d(self) -> float:
        """|d| beyond which part of the car body is outside the track: the brief's rule
        |d| > half-width - car half-width, with half-width = the outer edge of the white line."""
        return self.half_width - self.car_half_width

    @property
    def arc_len(self) -> float:
        return math.pi / 2 * self.R

    @property
    def quarter_len(self) -> float:
        return self.arc_len + self.straight

    @property
    def s_min(self) -> float:
        """s of the far-wall end of the tile."""
        return -self.quarter_len

    def dash_period(self) -> float:
        n = max(1, round(self.quarter_len / (self.dash_nominal + self.gap_nominal)))
        return self.quarter_len / n

    def dash_centres_s(self) -> np.ndarray:
        """Design s of every dash centre on the tile (negative: measured back from the apex)."""
        p = self.dash_period()
        n = round(self.quarter_len / p)
        return -((np.arange(n) + 0.5) * p)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(e=self.e, half_width=self.half_width, dash_period=self.dash_period())
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TrackSpec":
        keys = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in keys})


# --------------------------------------------------------------------------------------
# Analytic quarter geometry (design frame)
# --------------------------------------------------------------------------------------

EXT = 0.6  # the model extends this far past both tile ends (car slightly past the wall / apex)


def quarter_nearest(X: np.ndarray, r: float, straight: float = 1.25, R: float | None = None):
    """Nearest point on a quarter-shaped curve whose arc radius is r (a white line is the curve
    with r = R -+ e). Returns (nearest_xy, s_on_centreline_scale, signed offset toward C).
    s is reported on the CENTRELINE scale (R) so every curve shares one s; pass R for that."""
    R = R if R is not None else r
    X = np.atleast_2d(np.asarray(X, float))
    x, y = X[:, 0], X[:, 1]
    # straight: (x, r), x in [-?, straight + EXT]; only x >= 0 belongs to the straight
    xs = np.clip(x, 0.0, straight + EXT)
    dS2 = (x - xs) ** 2 + (y - r) ** 2
    sS = -math.pi / 2 * R - xs
    oS = r - y + (R - r)
    # arc: angle in [90, 180 + ext] deg about the origin
    phi = np.arctan2(y, x)                   # (-pi, pi]
    phi = np.where(phi < -math.pi / 2, phi + 2 * math.pi, phi)  # continuous across 180 deg
    lo, hi = math.pi / 2, math.pi + EXT / max(R, 1e-6)
    phc = np.clip(phi, lo, hi)
    ax, ay = r * np.cos(phc), r * np.sin(phc)
    dA2 = (x - ax) ** 2 + (y - ay) ** 2
    sA = R * (phc - math.pi)
    oA = r - np.hypot(x, y) + (R - r)
    useA = dA2 <= dS2
    near = np.where(useA[:, None], np.column_stack([ax, ay]), np.column_stack([xs, np.full_like(x, r)]))
    s = np.where(useA, sA, sS)
    off = np.where(useA, oA, oS)
    return near, s, off


def quarter_point(s: np.ndarray, R: float, d: np.ndarray | float = 0.0, straight: float = 1.25) -> np.ndarray:
    """(s, d) -> design-frame (x, y) on the tile (s <= 0; slightly beyond both ends allowed)."""
    s = np.atleast_1d(np.asarray(s, float))
    d = np.broadcast_to(np.asarray(d, float), s.shape)
    a = math.pi / 2 * R
    out = np.empty((len(s), 2))
    st = s < -a
    # straight: x = -a - s, y = R - d
    out[st, 0] = -a - s[st]
    out[st, 1] = R - d[st]
    th = math.pi + s[~st] / R
    rad = R - d[~st]
    out[~st, 0] = rad * np.cos(th)
    out[~st, 1] = rad * np.sin(th)
    return out


def quarter_heading(s: np.ndarray, R: float) -> np.ndarray:
    """Centreline heading (rad) for travel with increasing s (CCW)."""
    s = np.atleast_1d(np.asarray(s, float))
    a = math.pi / 2 * R
    h = np.where(s < -a, math.pi, math.pi + s / R + math.pi / 2)
    return np.mod(h + math.pi, 2 * math.pi) - math.pi


def quarter_curvature(s: np.ndarray, R: float) -> np.ndarray:
    """Centreline curvature (1/m, positive = turning left for increasing s)."""
    s = np.atleast_1d(np.asarray(s, float))
    return np.where(s < -math.pi / 2 * R, 0.0, 1.0 / R)


# --------------------------------------------------------------------------------------
# Full stadium (the twin) and a general polyline centreline
# --------------------------------------------------------------------------------------


def stadium_centreline(R: float = 1.17, straight_full: float = 2.50, step: float = 0.01):
    """Closed CCW stadium centreline, row 0 = the U-bend apex of the filmed quarter (-R, 0).
    Returns (pts (N,2), s (N,), segment label per point)."""
    L_arc = math.pi * R
    L = 2 * L_arc + 2 * straight_full
    s = np.linspace(0, L, max(8, int(round(L / step))), endpoint=False)  # uniform, closes exactly
    pts = np.empty((len(s), 2))
    lab = np.empty(len(s), dtype=object)
    for i, si in enumerate(s):
        if si < L_arc / 2:                       # lower half of the left U (mirror of the tile arc)
            th = math.pi + si / R
            pts[i] = (R * math.cos(th), R * math.sin(th))
            lab[i] = "left U (mirror)"
        elif si < L_arc / 2 + straight_full:     # bottom straight, +x
            pts[i] = (si - L_arc / 2, -R)
            lab[i] = "bottom straight"
        elif si < 1.5 * L_arc + straight_full:   # right U, centred (straight_full, 0)
            th = -math.pi / 2 + (si - L_arc / 2 - straight_full) / R
            pts[i] = (straight_full + R * math.cos(th), R * math.sin(th))
            lab[i] = "right U"
        elif si < 1.5 * L_arc + 2 * straight_full:  # top straight, -x
            pts[i] = (straight_full - (si - 1.5 * L_arc - straight_full), R)
            lab[i] = "top straight"
        else:                                    # upper half of the left U = the tile's arc
            th = math.pi / 2 + (si - 1.5 * L_arc - 2 * straight_full) / R
            pts[i] = (R * math.cos(th), R * math.sin(th))
            lab[i] = "left U (tile)"
    return pts, s, lab


class Centreline:
    """Dense centreline polyline with arc length s; projection by KD-tree + exact
    point-to-segment distance on the adjacent segments. d > 0 on the LEFT of increasing s
    (= the infield for a CCW loop)."""

    def __init__(self, pts: np.ndarray, s: np.ndarray):
        self.pts = np.asarray(pts, float)
        self.s = np.asarray(s, float)
        self.tree = cKDTree(self.pts)
        self.seg = np.diff(self.pts, axis=0)

    @classmethod
    def from_quarter(cls, R: float, straight: float = 1.25, step: float = 0.005):
        s = np.arange(-(math.pi / 2 * R + straight) - EXT, EXT + step / 2, step)
        return cls(quarter_point(s, R, 0.0, straight), s)

    def project(self, X: np.ndarray):
        X = np.atleast_2d(np.asarray(X, float))
        out = [np.full(len(X), np.nan) for _ in range(3)]
        ok = np.all(np.isfinite(X), axis=1)
        if not ok.any():
            return tuple(out)
        Xo = X[ok]
        _, i = self.tree.query(Xo)
        n = len(self.pts)
        best = [np.full(len(Xo), np.inf), np.zeros(len(Xo)), np.zeros(len(Xo)), np.zeros(len(Xo))]
        for j0 in (i - 1, i):
            j = np.clip(j0, 0, n - 2)
            a, v = self.pts[j], self.seg[j]
            L2 = np.maximum((v ** 2).sum(1), 1e-18)
            t = np.clip(((Xo - a) * v).sum(1) / L2, 0, 1)
            p = a + t[:, None] * v
            d2 = ((Xo - p) ** 2).sum(1)
            cross = v[:, 0] * (Xo[:, 1] - a[:, 1]) - v[:, 1] * (Xo[:, 0] - a[:, 0])
            b = d2 < best[0]
            best[0] = np.where(b, d2, best[0])
            best[1] = np.where(b, self.s[j] + t * (self.s[j + 1] - self.s[j]), best[1])
            best[2] = np.where(b, cross / np.sqrt(L2), best[2])
            best[3] = np.where(b, np.arctan2(v[:, 1], v[:, 0]), best[3])
        out[0][ok], out[1][ok], out[2][ok] = best[1], best[2], best[3]
        return tuple(out)

    def point_at(self, s):
        s = np.atleast_1d(np.asarray(s, float))
        return np.column_stack([np.interp(s, self.s, self.pts[:, 0]), np.interp(s, self.s, self.pts[:, 1])])
