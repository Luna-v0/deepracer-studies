import math

import numpy as np
import pytest

from realtrack.trackmodel import (Centreline, TrackSpec, quarter_heading, quarter_nearest, quarter_point,
                                  stadium_centreline)


SPEC = TrackSpec()


def test_design_numbers():
    assert SPEC.e == pytest.approx(0.35)
    assert SPEC.half_width == pytest.approx(0.37)
    assert SPEC.arc_len == pytest.approx(math.pi / 2 * 1.17)
    assert SPEC.quarter_len == pytest.approx(math.pi / 2 * 1.17 + 1.25)
    assert SPEC.dash_period() == pytest.approx(SPEC.quarter_len / 8)


def test_landmarks():
    P = quarter_point([0.0, -SPEC.arc_len, SPEC.s_min, -SPEC.arc_len / 2], SPEC.R)
    assert np.allclose(P[0], [-1.17, 0.0])          # U-bend apex
    assert np.allclose(P[1], [0.0, 1.17])           # straight/arc joint
    assert np.allclose(P[2], [1.25, 1.17])          # far-wall end
    assert np.allclose(P[3], [-1.17 / math.sqrt(2), 1.17 / math.sqrt(2)])


@pytest.mark.parametrize("d", [-0.3, 0.0, 0.2, 0.35])
def test_sd_roundtrip_analytic(d):
    s = np.linspace(SPEC.s_min, 0.0, 77)
    X = quarter_point(s, SPEC.R, d)
    _, s2, d2 = quarter_nearest(X, SPEC.R, SPEC.straight, SPEC.R)
    assert np.allclose(s2, s, atol=1e-9)
    assert np.allclose(d2, d, atol=1e-9)


@pytest.mark.parametrize("d", [-0.36, -0.1, 0.0, 0.27])
def test_sd_roundtrip_polyline(d):
    cl = Centreline.from_quarter(SPEC.R, SPEC.straight, step=0.005)
    s = np.linspace(SPEC.s_min + 0.01, -0.01, 101)
    X = quarter_point(s, SPEC.R, d)
    s2, d2, _ = cl.project(X)
    # a 5 mm polyline: sub-millimetre in both coordinates, also for points off the centreline
    assert np.allclose(s2, s, atol=1.5e-3)
    assert np.allclose(d2, d, atol=5e-4)


def test_d_positive_toward_infield():
    # a point toward the corner centre C from the straight is +d, outward is -d
    _, _, d_in = quarter_nearest(np.array([[0.6, 1.0]]), SPEC.R, SPEC.straight, SPEC.R)
    _, _, d_out = quarter_nearest(np.array([[0.6, 1.4]]), SPEC.R, SPEC.straight, SPEC.R)
    assert d_in[0] > 0 > d_out[0]
    # on the arc
    _, _, d_arc = quarter_nearest(np.array([[-0.7, 0.7]]), SPEC.R, SPEC.straight, SPEC.R)
    assert d_arc[0] == pytest.approx(SPEC.R - math.hypot(0.7, 0.7))


def test_increasing_s_is_counter_clockwise():
    s = np.linspace(SPEC.s_min, 0, 400)
    P = quarter_point(s, SPEC.R)
    h = np.unwrap(np.arctan2(*np.diff(P, axis=0).T[::-1]))
    assert h[-1] - h[0] == pytest.approx(math.pi / 2, abs=0.02)  # turns LEFT by 90 deg
    h0 = quarter_heading([SPEC.s_min], SPEC.R)[0]
    assert abs(math.cos(h0) + 1) < 1e-9  # heading -x on the straight, toward the arc


def test_edge_line_is_corner_of_radius_R_minus_d():
    s = np.linspace(SPEC.s_min, 0.0, 50)
    for d0 in (SPEC.e, -SPEC.e):
        X = quarter_point(s, SPEC.R, d0)
        near, _, off = quarter_nearest(X, SPEC.R - d0, SPEC.straight, SPEC.R)
        assert np.allclose(near, X, atol=1e-9)
        assert np.allclose(off, d0, atol=1e-9)


def test_stadium_closed_ccw_and_contains_tile():
    pts, s, lab = stadium_centreline(SPEC.R, 2 * SPEC.straight, 0.01)
    assert np.allclose(pts[0], [-SPEC.R, 0.0])
    area2 = np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])
    assert area2 > 0  # CCW
    L = 2 * math.pi * SPEC.R + 4 * SPEC.straight
    seg = np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1)
    assert seg.sum() == pytest.approx(L, rel=1e-3)
    # the last quarter of the stadium is the filmed tile
    tail = pts[s >= L - SPEC.quarter_len + 0.02]
    _, _, off = quarter_nearest(tail, SPEC.R, SPEC.straight, SPEC.R)
    assert np.abs(off).max() < 1e-3
