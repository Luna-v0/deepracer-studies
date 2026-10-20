"""Export the lab track as a deepracer-genesis track ("track twin").

genesis format (deepracer_genesis/envs/track.py load_route, tools/track_builder.py
route_from_waypoints / install_track): an (W, 6) float array, metres,
[center_x, center_y, inner_x, inner_y, outer_x, outer_y]; inner/outer are the BORDER points (the
outer edges of the white lines: the mesh paints the lines inward from them, line_width 0.04 =
the design's LINE); waypoint order = driving order, canonically counter-clockwise; row 0 = start
and s origin. Two routes are written:

  lara_stadium.npy   the full stadium the tile belongs to (the design mirrored about x = 1.25 and
                     y = 0), CLOSED, CCW, row 0 = the filmed U-bend apex (s = 0 here = s = 0 in
                     realtrack). Only the filmed quarter exists physically.
  lara_tile.npy      the walled, drivable quarter only, OPEN (like genesis' Straight_track), CCW
                     order from the far-wall end to the apex; realtrack s = row arc length - 3.088.

plus lara_twin.json: dimensions, dash geometry, palette, which waypoints are MEASURED (the tile,
observed by a registered camera, with the as-built deviation table) and which are ASSUMED (the
mirrored remainder: design only), and the genesis calls to install it.
"""
from __future__ import annotations

import json
import os

import numpy as np

from .trackmodel import DESIGN_SOURCE, TrackSpec, quarter_point, stadium_centreline


def _borders(pts: np.ndarray, half: float, closed: bool) -> tuple[np.ndarray, np.ndarray]:
    if closed:
        t = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    else:
        t = np.gradient(pts, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    n_left = np.column_stack([-t[:, 1], t[:, 0]])
    return pts + half * n_left, pts - half * n_left  # inner (infield, left of CCW), outer


def export(out_dir: str, spec: TrackSpec | None = None, step: float = 0.05, as_built: dict | None = None,
           observed_s: tuple | None = None) -> dict:
    spec = spec or TrackSpec()
    os.makedirs(out_dir, exist_ok=True)
    half = spec.half_width
    # full stadium
    pts, s, lab = stadium_centreline(spec.R, 2 * spec.straight, step)
    inner, outer = _borders(pts, half, closed=True)
    stadium = np.column_stack([pts, inner, outer])
    np.save(os.path.join(out_dir, "lara_stadium.npy"), stadium)
    L = float(s[-1] + np.linalg.norm(pts[0] - pts[-1]))
    s_tile0 = L - spec.quarter_len
    measured = (s >= s_tile0 - 1e-9)
    if observed_s:
        lo, hi = observed_s
        measured &= (s - L >= lo - 1e-9) | (s == 0)
    # tile only, open
    st = np.arange(spec.s_min, 1e-9, step)
    if st[-1] < -1e-6:
        st = np.r_[st, 0.0]
    ptile = quarter_point(st, spec.R, 0.0, spec.straight)
    ti, to = _borders(ptile, half, closed=False)
    tile = np.column_stack([ptile, ti, to])
    np.save(os.path.join(out_dir, "lara_tile.npy"), tile)
    # checks genesis' loader / builder rely on
    seg = np.linalg.norm(np.diff(stadium[:, :2], axis=0), axis=1)
    widths = np.linalg.norm(stadium[:, 2:4] - stadium[:, 4:6], axis=1)
    area2 = float(np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1]))
    info = dict(
        name_suggestions=dict(stadium="lara_stadium", tile="lara_tile"),
        source=DESIGN_SOURCE,
        frame="design frame of realtrack (trackmodel.py): corner C at the origin, tile straight along +x at y = R",
        dimensions_m=dict(centreline_radius=spec.R, asphalt=spec.road, line_width=spec.line_width,
                          border_to_border=2 * half, half_straight=spec.straight, full_straight=2 * spec.straight,
                          stadium_length=L, tile_length=spec.quarter_len,
                          stadium_footprint=[2 * spec.straight + 2 * (spec.R + half), 2 * (spec.R + half)],
                          tile_print=[3.45, 2.20], room=[3.50, 2.25]),
        dashes_m=dict(period=spec.dash_period(), length=spec.dash_period() * spec.dash_nominal / (spec.dash_nominal + spec.gap_nominal),
                      gap=spec.dash_period() * spec.gap_nominal / (spec.dash_nominal + spec.gap_nominal), width=spec.dash_width,
                      first_centre_from_apex=spec.dash_period() / 2,
                      note="genesis build_track_mesh defaults are dash_len=0.30, dash_gap=0.35: pass these instead"),
        palette_rgb=dict(road=[41, 43, 51], border=[235, 235, 235], centerline=[242, 166, 26], grass=[92, 138, 92],
                         note="the design used genesis' _PALETTE, so the defaults already match"),
        routes=dict(
            stadium=dict(file="lara_stadium.npy", shape=list(stadium.shape), closed=True, winding="CCW (shoelace area > 0)",
                         shoelace_area_m2=area2 / 2, row0="the filmed U-bend apex (-R, 0); realtrack s = 0",
                         spacing_m=[float(seg.min()), float(seg.max())], width_m=[float(widths.min()), float(widths.max())]),
            tile=dict(file="lara_tile.npy", shape=list(tile.shape), closed=False,
                      order="CCW: row 0 = far-wall end of the straight (realtrack s = -3.088), last row = apex (s = 0)")),
        measured_vs_assumed=dict(
            per_waypoint_file="lara_stadium_measured.npy (bool per stadium row)",
            n_measured=int(measured.sum()), n_assumed=int((~measured).sum()),
            measured="the printed quarter (s in [-3.088, 0]): it exists and every registered video sees most of it; "
                     "its as-built deviation from the design is in as_built_deviation",
            assumed="the other three quarters: the design mirrored about x = 1.25 and y = 0; never printed, never observed"),
        as_built_deviation=as_built or {},
        genesis_install=(
            "import numpy as np\n"
            "from deepracer_genesis.tools.track_builder import install_track, build_track_mesh\n"
            "route = np.load('lara_stadium.npy')   # or lara_tile.npy (open)\n"
            "install_track('lara_stadium', route)  # writes assets/tracks/generated/lara_stadium/{route.npy,track.obj}\n"
            "# dashes: re-bake with the measured pattern if the default look matters for the camera policy:\n"
            "# build_track_mesh(route, out_obj, line_width=0.04, dash_len=0.193, dash_gap=0.193)\n"
            "# eval on the filmed quarter only: spawn.random_start=False (row 0 = apex), random_direction as needed"),
        missing=[
            "whether the full stadium should be the training track, or the walled tile only (an open 3.09 m route with "
            "walls at both ends; genesis walls are visual only, no collision)",
            "the foam walls' positions as geometry (room 3.50 x 2.25 m, tile 3.45 x 2.20 m; the mesh has no wall here)",
            "mat wrinkles/glare and the printed LARA / PUC logos (texture, not geometry)",
        ],
    )
    np.save(os.path.join(out_dir, "lara_stadium_measured.npy"), measured)
    json.dump(info, open(os.path.join(out_dir, "lara_twin.json"), "w"), indent=2)
    return info
