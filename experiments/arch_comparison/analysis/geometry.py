"""Per-track waypoint-geometry descriptors the curvature hypothesis needs.

Curvature is the env's own per-waypoint definition (signed d(yaw)/ds in
waypoint order), so a descriptor here means the same thing the simulator's
speed limit and look-ahead features see.
"""

import os

import numpy as np
import pandas as pd

from deepracer_genesis import ASSETS_DIR
from deepracer_genesis.envs.track import TRACKS, load_route

from experiments.arch_comparison.analysis import config as C


def route_curvature(route: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Signed curvature per waypoint and segment lengths of one route.

    Args:
        route: ``(W, 6)`` waypoint array as ``load_route`` returns it.

    Returns:
        ``(curvature, seg_len)`` — both ``(W,)``, curvature in 1/m, positive
        on a left turn when driving in waypoint order.
    """
    centre = route[:, 0:2].astype(np.float64)
    seg = np.roll(centre, -1, axis=0) - centre
    seg_len = np.linalg.norm(seg, axis=1)
    yaw = np.arctan2(seg[:, 1], seg[:, 0])
    dyaw = np.remainder(np.roll(yaw, -1) - yaw + np.pi, 2 * np.pi) - np.pi
    return dyaw / np.maximum(seg_len, 1e-6), seg_len


def _circular_runs(flags: np.ndarray) -> int:
    """Number of contiguous True runs on a closed loop.

    Args:
        flags: ``(W,)`` boolean, waypoint order, last waypoint adjacent to
            the first.

    Returns:
        Count of maximal runs, counting a run that wraps the seam once.
    """
    if not flags.any():
        return 0
    if flags.all():
        return 1
    padded = np.concatenate([flags, flags[:1]])
    return int(np.sum(~padded[:-1] & padded[1:]))


def route_descriptors(name: str) -> dict:
    """Geometry descriptors of one track's centreline.

    Args:
        name: Track key as registered in ``deepracer_genesis.envs.track.TRACKS``.

    Returns:
        Descriptor row: waypoint count, length, ``|k|`` mean/p95/max, tight
        radius, hairpin and corner runs, the share of length inside them, and
        the mean physical half width.
    """
    _mesh, route_rel, _field = TRACKS[name]
    route = load_route(os.path.join(ASSETS_DIR, route_rel))
    k, seg_len = route_curvature(route)
    ak = np.abs(k)
    total = float(seg_len.sum())
    tight = ak > 1.0 / C.R_TIGHT_M
    corner = ak > 1.0 / C.R_CORNER_M
    half_width = 0.5 * np.linalg.norm(route[:, 4:6] - route[:, 2:4], axis=1)
    return {
        "track": name,
        "wps": int(len(route)),
        "len_m": total,
        "k_abs_mean": float(ak.mean()),
        "k_abs_p95": float(np.percentile(ak, 95)),
        "k_abs_max": float(ak.max()),
        "r_min_m": float(1.0 / max(ak.max(), 1e-9)),
        "tight_wps": int(tight.sum()),
        "tight_frac": float(tight.mean()),
        "tight_len_frac": float(seg_len[tight].sum() / max(total, 1e-9)),
        "tight_runs": _circular_runs(tight),
        "corner_wps": int(corner.sum()),
        "corner_len_frac": float(seg_len[corner].sum() / max(total, 1e-9)),
        "corner_runs": _circular_runs(corner),
        "half_width_m": float(half_width.mean()),
    }


def track_descriptors(names: tuple[str, ...] | list[str]) -> pd.DataFrame:
    """Geometry descriptor table for several tracks.

    Args:
        names: Track keys; every one must be registered in ``TRACKS``.

    Returns:
        One row per track, indexed by ``track``.
    """
    rows = [route_descriptors(name) for name in names]
    return pd.DataFrame(rows).set_index("track")
