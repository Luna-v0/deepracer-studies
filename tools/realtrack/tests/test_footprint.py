"""Footprint on / off-track test: geometry, heading hold, a synthetic car driving across the line at several headings."""
import math

import numpy as np
import pandas as pd
import pytest

from realtrack import checks, footprint as fpm, pipeline
from realtrack.trackmodel import TrackSpec, quarter_point

from test_geometry import make_camera
from test_offset_sections import _analyse, _raw_from_path

SPEC = TrackSpec()
L, W = fpm.BODY_LENGTH_M, fpm.WIDTH_OVER_WHEELS_M


def test_dimensions_are_the_urdf_numbers():
    assert L == pytest.approx(0.3242) and fpm.BODY_WIDTH_M == pytest.approx(0.1877) and W == pytest.approx(0.1962)
    assert W == pytest.approx(2 * (0.08105 + 0.034 / 2), abs=2e-4)
    assert fpm.REAR_OVERHANG_M + fpm.WHEELBASE_M + fpm.FRONT_OVERHANG_M == pytest.approx(L, abs=1e-3)


def test_test_points_rear_and_centre_anchor_and_rotation():
    fp = fpm.Footprint(anchor="rear")
    P = fpm.test_points(np.array([[1.0, 2.0]]), np.array([0.0]), fp)[0]            # heading +x
    assert np.allclose(P, [[1 + L, 2 + W / 2], [1 + L, 2 - W / 2], [1, 2 - W / 2], [1, 2 + W / 2]])   # FL FR RR RL
    Pc = fpm.test_points(np.array([[1.0, 2.0]]), np.array([0.0]), fpm.Footprint(anchor="centre"))[0]
    assert np.allclose(Pc[:, 0], [1 + L / 2, 1 + L / 2, 1 - L / 2, 1 - L / 2])
    P90 = fpm.test_points(np.array([[0.0, 0.0]]), np.array([math.pi / 2]), fp)[0]  # heading +y: FL is toward -x
    assert np.allclose(P90[0], [-W / 2, L], atol=1e-12) and np.allclose(P90[2], [W / 2, 0], atol=1e-12)
    # auto: centre once a reference offset is set, rear otherwise
    assert fpm.Footprint().extents(False) == (L, 0.0) and fpm.Footprint().extents(True) == (L / 2, L / 2)
    assert fpm.Footprint(anchor="rear", rear_shift_m=0.05).extents(False) == pytest.approx((L - 0.05, 0.05))
    Pw = fpm.test_points(np.array([[0.0, 0.0]]), np.array([0.0]), fpm.Footprint(anchor="rear", points="wheels"))[0]
    assert np.allclose(Pw[:, 1], [0.0971, -0.0971, -0.0981, 0.0981])              # outer wheel faces
    assert np.allclose(Pw[:, 0], [L - fpm.FRONT_OVERHANG_M, L - fpm.FRONT_OVERHANG_M, fpm.REAR_OVERHANG_M, fpm.REAR_OVERHANG_M])
    with pytest.raises(ValueError):
        fpm.test_points(np.zeros((1, 2)), np.zeros(1), fpm.Footprint(points="bad"))
    with pytest.raises(ValueError):
        fpm.Footprint(anchor="bad").extents(False)


def test_hold_heading_marks_frames_without_one():
    nan = np.nan
    h = np.array([nan, nan, 0.5, nan, nan, 0.7, nan, 1.0, nan])
    valid = np.array([1, 1, 1, 1, 1, 1, 0, 1, 1], bool)
    att = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1])
    out, src = fpm.hold_heading(h, valid, att)
    assert list(src) == [0, 0, 1, 2, 2, 1, 0, 1, 2]                    # none before the first heading; held; invalid = none
    assert np.isnan(out[0]) and out[3] == 0.5 and out[4] == 0.5 and out[8] == 1.0
    # a new attempt never inherits the previous heading
    _, src2 = fpm.hold_heading(np.array([0.5, nan, nan]), np.ones(3, bool), np.array([0, 1, 1]))
    assert list(src2) == [1, 0, 0]
    # held for at most max_hold_s
    t = np.arange(9) * 0.1
    _, src3 = fpm.hold_heading(np.array([0.5] + [nan] * 8), np.ones(9, bool), np.zeros(9, int), max_hold_s=0.35, t=t)
    assert list(src3) == [1, 2, 2, 2, 0, 0, 0, 0, 0]


def test_evaluate_matches_the_corner_geometry_at_several_headings():
    """A car straddling the outer line on the straight (outer side = d < 0 = larger y), heading at several angles
    (0 = along +x, CW travel; positive = turning toward the outside). The outermost corner is the front-left one."""
    cl = None
    for theta_deg in (0, 15, 30, 45, 90):
        th = math.radians(theta_deg)
        d_led = -0.20
        xy = quarter_point(np.array([-2.6]), SPEC.R, d_led)                 # (x, R + 0.20) on the straight
        ev = fpm.evaluate(xy, np.array([th]), np.array([True]), np.array([0]), SPEC, fpm.Footprint(anchor="rear"))
        expect = 0.20 + L * math.sin(th) + (W / 2) * math.cos(th)         # |d| of the front-left corner
        assert ev["max_abs_d"][0] == pytest.approx(expect, abs=2e-3)
        assert ev["off"][0] == (expect > 0.37)
        assert fpm.CORNER_NAMES[ev["worst"][0]] == "FL"
        assert ev["src"][0] == fpm.SRC_OWN
    # parallel to the track the footprint is the point rule with a 0.098 half-width: off when |d_led| > 0.37 - 0.0981
    for d_led, off in ((-0.268, False), (-0.276, True)):
        xy = quarter_point(np.array([-2.6]), SPEC.R, d_led)
        ev = fpm.evaluate(xy, np.array([0.0]), np.array([True]), np.array([0]), SPEC, fpm.Footprint(anchor="rear"))
        assert bool(ev["off"][0]) is off
    # the limit is configurable: the line centre (0.35) is stricter than the outer edge (0.37)
    xy = quarter_point(np.array([-2.6]), SPEC.R, -0.26)
    args = (xy, np.array([0.0]), np.array([True]), np.array([0]), SPEC)
    assert not fpm.evaluate(*args, fpm.Footprint(anchor="rear", limit="outer"))["off"][0]
    assert fpm.evaluate(*args, fpm.Footprint(anchor="rear", limit="centre"))["off"][0]
    assert fpm.evaluate(*args, fpm.Footprint(anchor="rear", limit=0.30))["off"][0]
    assert fpm.Footprint(limit="outer").limit_m(SPEC) == pytest.approx(0.37) and fpm.Footprint(limit="centre").limit_m(SPEC) == pytest.approx(0.35)
    with pytest.raises(ValueError):
        fpm.Footprint(limit="bad").limit_m(SPEC)
    # no heading: not tested, NaN distances, never off
    ev = fpm.evaluate(xy, np.array([np.nan]), np.array([True]), np.array([0]), SPEC, fpm.Footprint(anchor="rear"))
    assert ev["src"][0] == 0 and not ev["off"][0] and np.isnan(ev["max_abs_d"][0]) and ev["worst"][0] == -1


def test_footprint_crosses_the_line_before_the_led_does_and_leads_by_the_geometry():
    """Drive across the outer line at several angles: the front corner crosses |d| = 0.37 earlier than the LED passes
    0.27; the lead time follows from the corner's extra reach and the drift speed."""
    cam = make_camera()
    v = 0.6
    for theta_deg in (20, 35, 60):
        th = math.radians(theta_deg)
        n = 120
        t = np.arange(n) / 30.0
        x = 0.1 + v * np.cos(th) * t                                            # moving toward +x, drifting outward (+y)
        y = SPEC.R + 0.05 + v * np.sin(th) * t                                  # LED d = -0.05 - v sin(th) t
        raw = _raw_from_path(cam, np.column_stack([x, y]), t)
        fr, sm = _analyse(raw, cam, pipeline.Config(telemetry=None, footprint=True))
        a = [r for r in sm["attempts"] if r["drive"]][0]
        assert a["n_departures"] == 1 and a["footprint_departure"]
        assert a["footprint_first_off_t"] < a["departures"][0]["t"]
        assert a["footprint_lead_s"] == pytest.approx(a["departures"][0]["t"] - a["footprint_first_off_t"])
        # geometry: |d_corner| = |d_led| + L sin(th) + W/2 cos(th) vs the LED threshold 0.27: the lead is the extra reach / (v sin th)
        reach = L * math.sin(th) + (W / 2) * math.cos(th)
        expected_lead = (reach - (0.37 - 0.27)) / (v * math.sin(th))
        assert a["footprint_lead_s"] == pytest.approx(expected_lead, abs=0.12)
        assert a["footprint_lead_s"] > 0.05
        assert a["footprint_off_frames"] > 0 and a["footprint_nohead_frames"] >= 0
        # per-frame columns
        for c in ("footprint_off", "footprint_max_abs_d_m", "footprint_worst_corner", "footprint_heading_src", "footprint_heading_rad"):
            assert c in fr
        first = fr.loc[fr["footprint_off"], "t_video_s"].iloc[0]
        assert first == pytest.approx(a["footprint_first_off_t"], abs=0.2)
        assert fr.loc[fr["footprint_off"], "footprint_worst_corner"].iloc[0] == "FL"


def test_default_pipeline_is_unchanged_and_the_rule_switch_changes_decisions():
    cam = make_camera()
    th = math.radians(15)
    t = np.arange(23) / 30.0
    # an outward-angled car that never leaves by the LED rule (LED d from -0.10 to -0.255) but whose nose crosses the line
    x = 0.1 + 0.8 * math.cos(th) * t
    y = SPEC.R + 0.10 + 0.8 * math.sin(th) * t
    raw = _raw_from_path(cam, np.column_stack([x, y]), t)
    fr0, sm0 = _analyse(raw, cam, pipeline.Config(telemetry=None))
    assert not any(c.startswith("footprint") for c in fr0.columns)                    # default: nothing new
    assert "footprint_departure" not in [r for r in sm0["attempts"] if r["drive"]][0]
    fr1, sm1 = _analyse(raw, cam, pipeline.Config(telemetry=None, footprint=True))
    a0, a1 = [[r for r in s["attempts"] if r["drive"]][0] for s in (sm0, sm1)]
    assert a1["n_departures"] == a0["n_departures"] == 0 and a1["bend_clean"] == a0["bend_clean"]   # footprint=True only adds columns
    assert a1["footprint_departure"] and a1["footprint_max_abs_d_m"] > 0.37
    assert np.array_equal(fr0["d_m"].to_numpy(), fr1["d_m"].to_numpy(), equal_nan=True)
    assert not fr1["off_track"].any()                                                  # on/off-track columns still the point rule
    fr2, sm2 = _analyse(raw, cam, pipeline.Config(telemetry=None, departure_rule="footprint"))
    a2 = [r for r in sm2["attempts"] if r["drive"]][0]
    assert a2["departures_rule"] == "footprint" and a2["n_departures"] == 1 and a2["led_n_departures"] == 0
    assert fr2["off_track"].any() and fr2["off_track"].sum() == fr2["footprint_off"].sum()
    assert sm2["footprint"]["rule"] == "footprint" and sm2["footprint"]["limit_m"] == pytest.approx(0.37)
    with pytest.raises(ValueError):
        _analyse(raw, cam, pipeline.Config(telemetry=None, departure_rule="bad"))


def test_score_rules_and_summary_on_a_synthetic_video():
    cam = make_camera()
    th = math.radians(35)
    t = np.arange(120) / 30.0
    raw = _raw_from_path(cam, np.column_stack([0.1 + 0.6 * math.cos(th) * t, SPEC.R + 0.05 + 0.6 * math.sin(th) * t]), t)
    fr, sm = _analyse(raw, cam, pipeline.Config(telemetry=None))
    rows = checks.score_rules(fr, sm, fpm.Footprint(anchor="rear"), SPEC, video="syn")
    s = checks.summarise_rules(rows)
    assert s["n_drive_attempts"] == 1 and s["led_departure_attempts"] == 1 and s["footprint_departure_attempts"] == 1 and s["both"] == 1
    assert s["led_events_confirmed"] == 1 and s["status_changes"] == 0 and s["lead_s_median"] > 0.05
    # a centre-anchored (shorter reach) footprint leads by less; the heading noise override works
    centre = checks.summarise_rules(checks.score_rules(fr, sm, fpm.Footprint(anchor="centre"), SPEC, ref_offset_set=True))
    assert centre["lead_s_median"] < s["lead_s_median"]
    noisy = checks.score_rules(fr, sm, fpm.Footprint(anchor="rear"), SPEC, heading=fr["heading_rad"].to_numpy() + 0.0)
    assert noisy[0]["fp_first_t"] == rows[0]["fp_first_t"]
