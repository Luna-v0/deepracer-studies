"""Footprint-based on / off-track test (OPTIONAL; the default rule is the LED point's).

The LED rule (attempts.py) is a point rule: |d| of the reference point > 0.37 - 0.10 = 0.27 m for >= 0.15 s,
a fixed car half-width of 0.10 m that ignores the heading. When the car is angled, a front corner crosses
the white line before the LED point does. This module puts the car's rectangle (length L, width W) on the
track at every frame, oriented by the heading, and calls the frame OFF when any corner (or wheel contact
point) is beyond the white line, |d| > `limit` for THAT corner (d of the corner's own (x, y)).

Geometry (all metres, design frame; heading CCW from +x):
    the rectangle extends `front` ahead of and `rear` behind the REFERENCE point (the LED, or the LED shifted
    by the reference offset of pipeline.reference_point), and W/2 to each side of the line through it.
    anchor "rear":   the reference point is the LED at the rear edge of the body: rear = 0, front = L
    anchor "centre": the reference point is the car centre (the reference offset is the measured
                     LED -> car-centre distance): rear = front = L / 2
    anchor "auto":   "centre" when a reference offset is set, else "rear"
Corners are numbered FL, FR, RR, RL (front-left, front-right, rear-right, rear-left of the car). points="wheels"
tests the four wheels' outer contact points (on the axles, at the outer faces) instead of the body's corners.

Heading: the smoothed direction of the LED's velocity (kinematics), undefined below 0.15 m/s. Where it is undefined the
LAST valid heading of the attempt is held (`footprint_heading_src` = 2); before the first one a frame has none
(src 0) and is not tested (`footprint_off` False, NaN distances).

Dimensions (URDF / mesh assets of the AWS DeepRacer Evo; NOT measured on the lab car):
    /home/lunav0/.SecretProjects/deepracer-genesis/deepracer_genesis/assets/urdf/deepracer/deepracer_processed.urdf
    (identical joint origins and meshes in /mnt/hd/Repos/deepracer-env/simulation/urdf/deepracer/deepracer_single_cam.urdf)
    * body shell, meshes/deepracer/car_body_link_v3.STL (identical in both repos): x in [-0.0822, 0.2420] (0.3242 m long),
      y in +-0.0939 (0.1877 m wide), placed at x = -0.0762 in the chassis frame by car_body_joint
    * wheels: rear axle x = -0.081663, y = +-0.08105; front hinges x = +0.082311, y = +-0.079601 (wheelbase 0.163974 m =
      physics/limits.py WHEELBASE_M); wheel meshes 0.0718 m diameter, 0.034 m (rear) / 0.035 m (front) wide
      => outer wheel faces at y = +-0.0981 (rear) / +-0.0971 (front): 0.196 m over the wheels
    * the shell reaches 0.0767 m behind the rear axle and 0.0835 m ahead of the front axle.
The LED's position on the car (assumed at the rear edge, on the centre line) is NOT known; the protocol measures it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .trackmodel import Centreline, TrackSpec

# --- dimensions (see the module docstring for where each comes from) -------------------
BODY_LENGTH_M = 0.3242          # car_body_link_v3.STL: x extent
BODY_WIDTH_M = 0.1877           # car_body_link_v3.STL: y extent
WIDTH_OVER_WHEELS_M = 0.1962    # 2 * (0.08105 rear half-track + 0.034 / 2 wheel half-width)
REAR_HALF_TRACK_OUTER_M = 0.0981   # rear outer wheel face
FRONT_HALF_TRACK_OUTER_M = 0.0971  # front outer wheel face (steering hinge y 0.079601 + 0.035 / 2)
WHEELBASE_M = 0.163974          # physics/limits.py WHEELBASE_M (URDF joint origins)
REAR_OVERHANG_M = 0.0767        # shell behind the rear axle: 0.1584 - 0.081663
FRONT_OVERHANG_M = 0.0835       # shell ahead of the front axle: 0.1658 - 0.082311

CORNER_NAMES = ("FL", "FR", "RR", "RL")
SRC_NONE, SRC_OWN, SRC_HELD = 0, 1, 2


@dataclass
class Footprint:
    length_m: float = BODY_LENGTH_M
    width_m: float = WIDTH_OVER_WHEELS_M
    anchor: str = "auto"                 # "rear" | "centre" | "auto" (centre when a reference offset is set)
    limit: str | float = "outer"         # "outer" = outer edge of the white line (0.37), "centre" = line centre (0.35), or metres
    points: str = "corners"              # "corners" (body rectangle) | "wheels" (outer wheel contact points)
    rear_shift_m: float = 0.0            # the LED sits this far FORWARD of the rear edge (anchor "rear"): rear = this

    def limit_m(self, spec: TrackSpec) -> float:
        if isinstance(self.limit, (int, float)):
            return float(self.limit)
        if self.limit == "outer":
            return spec.half_width
        if self.limit == "centre":
            return spec.e
        raise ValueError(f"footprint limit must be 'outer', 'centre' or a number of metres, not {self.limit!r}")

    def extents(self, ref_offset_set: bool) -> tuple[float, float]:
        """(front, rear): metres ahead of / behind the reference point."""
        anchor = self.anchor
        if anchor == "auto":
            anchor = "centre" if ref_offset_set else "rear"
        if anchor == "centre":
            return self.length_m / 2, self.length_m / 2
        if anchor == "rear":
            return self.length_m - self.rear_shift_m, self.rear_shift_m
        raise ValueError(f"footprint anchor must be 'rear', 'centre' or 'auto', not {self.anchor!r}")

    def to_dict(self) -> dict:
        return asdict(self)


def test_points(xy: np.ndarray, heading: np.ndarray, fp: Footprint, ref_offset_set: bool = False) -> np.ndarray:
    """(n, 4, 2): the four tested points (FL, FR, RR, RL) of the car at each reference position and heading."""
    xy = np.asarray(xy, float)
    h = np.asarray(heading, float)
    front, rear = fp.extents(ref_offset_set)
    c, s = np.cos(h), np.sin(h)
    ahead = np.column_stack([c, s])
    left = np.column_stack([-s, c])
    if fp.points == "corners":
        loc = [(front, fp.width_m / 2), (front, -fp.width_m / 2), (-rear, -fp.width_m / 2), (-rear, fp.width_m / 2)]
    elif fp.points == "wheels":
        xf, xr = front - FRONT_OVERHANG_M, -(rear - REAR_OVERHANG_M)
        loc = [(xf, FRONT_HALF_TRACK_OUTER_M), (xf, -FRONT_HALF_TRACK_OUTER_M), (xr, -REAR_HALF_TRACK_OUTER_M), (xr, REAR_HALF_TRACK_OUTER_M)]
    else:
        raise ValueError(f"footprint points must be 'corners' or 'wheels', not {fp.points!r}")
    return np.stack([xy + a * ahead + b * left for a, b in loc], axis=1)


def hold_heading(heading: np.ndarray, valid: np.ndarray, attempt: np.ndarray, max_hold_s: float | None = None,
                 t: np.ndarray | None = None):
    """Heading per frame: the measured one where it exists (src 1), else the last measured heading of the SAME attempt
    (src 2, optionally for at most `max_hold_s`), else none (src 0, NaN). Invalid frames have none."""
    n = len(heading)
    out = np.full(n, np.nan)
    src = np.zeros(n, np.int8)
    last, last_t, last_att = np.nan, -np.inf, None
    for i in range(n):
        if not valid[i]:
            continue
        if attempt[i] != last_att:
            last, last_t, last_att = np.nan, -np.inf, attempt[i]
        if np.isfinite(heading[i]):
            out[i], src[i] = heading[i], SRC_OWN
            last, last_t = heading[i], (t[i] if t is not None else 0.0)
        elif np.isfinite(last) and (max_hold_s is None or t is None or t[i] - last_t <= max_hold_s):
            out[i], src[i] = last, SRC_HELD
    return out, src


def evaluate(xy_ref: np.ndarray, heading: np.ndarray, valid: np.ndarray, attempt: np.ndarray, spec: TrackSpec,
             fp: Footprint, ref_offset_set: bool = False, max_hold_s: float | None = None, t: np.ndarray | None = None,
             cl: Centreline | None = None) -> dict:
    """Per-frame footprint test. Returns arrays: heading (held), src, off (bool), max_abs_d, min_abs_d, worst (index of the
    corner with the largest |d|, -1 where untested), worst_d (its signed d), corner_d (n, 4)."""
    cl = cl or Centreline.from_quarter(spec.R, spec.straight)
    hd, src = hold_heading(heading, valid, attempt, max_hold_s, t)
    n = len(hd)
    ok = (src > 0) & np.isfinite(xy_ref).all(axis=1)
    corner_d = np.full((n, 4), np.nan)
    if ok.any():
        P = test_points(xy_ref[ok], hd[ok], fp, ref_offset_set)
        _, dd, _ = cl.project(P.reshape(-1, 2))
        corner_d[ok] = dd.reshape(-1, 4)
    lim = fp.limit_m(spec)
    a = np.abs(corner_d)
    with np.errstate(invalid="ignore"):
        max_abs = np.where(ok, np.nanmax(np.where(ok[:, None], a, -np.inf), axis=1), np.nan)
        min_abs = np.where(ok, np.nanmin(np.where(ok[:, None], a, np.inf), axis=1), np.nan)
    worst = np.where(ok, np.nanargmax(np.where(ok[:, None], a, -np.inf), axis=1), -1).astype(int)
    worst_d = np.where(ok, corner_d[np.arange(n), np.maximum(worst, 0)], np.nan)
    off = ok & (max_abs > lim)
    return dict(heading=hd, src=src, off=off, max_abs_d=max_abs, min_abs_d=min_abs, worst=worst, worst_d=worst_d,
                corner_d=corner_d, limit=lim)


def worst_name(idx: np.ndarray) -> np.ndarray:
    names = np.array(CORNER_NAMES + ("",), dtype=object)
    return names[np.where(np.asarray(idx) >= 0, idx, 4)]
