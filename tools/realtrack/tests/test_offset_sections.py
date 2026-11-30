"""LED -> car-reference-point offset and the per-section metrics."""
import math

import numpy as np
import pandas as pd
import pytest

from realtrack import pipeline, sections
from realtrack.geometry import H_LED_M
from realtrack.trackmodel import TrackSpec, quarter_point

from test_geometry import make_camera

SPEC = TrackSpec()


# ---------------------------------------------------------------------------------------------
# reference point
# ---------------------------------------------------------------------------------------------


def test_reference_point_geometry():
    xy = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    h = np.array([0.0, math.pi / 2, np.nan, math.pi])
    out = pipeline.reference_point(xy, h, 0.10, 0.0)
    assert np.allclose(out[0], [0.10, 0.0])                  # ahead along +x
    assert np.allclose(out[1], [1.0, 1.10])                  # ahead along +y
    assert np.allclose(out[2], xy[2])                        # heading undefined: the LED position
    assert np.allclose(out[3], [2.90, 3.0])                  # ahead along -x
    lat = pipeline.reference_point(xy, h, 0.0, 0.05)         # 5 cm to the left of the heading
    assert np.allclose(lat[0], [0.0, 0.05]) and np.allclose(lat[1], [0.95, 1.0]) and np.allclose(lat[2], xy[2])
    both = pipeline.reference_point(xy[:1], h[:1], 0.10, 0.05)
    assert np.allclose(both[0], [0.10, 0.05])
    zero = pipeline.reference_point(xy, h, 0.0, 0.0)
    assert np.array_equal(zero, xy) and zero is not xy       # default: the LED, as a copy


def test_ref_offset_for_precedence_and_defaults():
    cfg = pipeline.Config(telemetry=None)
    d = pipeline.ref_offset_for(cfg, {})
    assert d["long_m"] == 0.0 and d["lat_m"] == 0.0 and d["source"].startswith("none")
    cfg2 = pipeline.Config(telemetry=None, ref_offset_long_m=0.10)
    assert pipeline.ref_offset_for(cfg2, {})["long_m"] == 0.10
    o = pipeline.ref_offset_for(cfg2, {"ref_offset_long_m": 0.12, "ref_offset_lat_m": -0.01, "ref_offset_source": "measured"})
    assert (o["long_m"], o["lat_m"], o["source"]) == (0.12, -0.01, "measured")   # overrides.yaml wins


def _raw_from_path(cam, xy_led, t, h_led=H_LED_M):   # the pixels are made at the height the pipeline default projects them at
    """Raw detections of an LED moving along `xy_led` (design frame) seen by `cam`."""
    P = np.column_stack([xy_led, np.full(len(xy_led), h_led)])
    px = cam.project(P)
    n = len(t)
    return pd.DataFrame(dict(frame=np.arange(n), t_video_s=t, led_u_px=px[:, 0], led_v_px=px[:, 1],
                             detected=np.ones(n, bool), jump=np.zeros(n, bool), fg_near_px=np.zeros(n)))


def _analyse(raw, cam, cfg, w=1920, h=1080):
    summary = dict(start_time=None, h_led_m=cfg.h_led)
    return pipeline.analyse(raw, summary, cam, w, h, float(raw["t_video_s"].iloc[-1]), SPEC, cfg, None, {})


def test_analyse_default_offset_is_the_led_and_columns_exist():
    cam = make_camera()
    s = np.linspace(-1.7, -0.2, 90)                              # CCW along the arc at d = 0.05
    t = np.arange(90) / 30.0
    raw = _raw_from_path(cam, quarter_point(s, SPEC.R, 0.05), t)
    fr, sm = _analyse(raw, cam, pipeline.Config(telemetry=None))
    for c in ("x_ref_m", "y_ref_m", "s_ref_m", "d_ref_m", "ref_offset_applied"):
        assert c in fr
    assert np.array_equal(fr["d_ref_m"].to_numpy(), fr["d_m"].to_numpy(), equal_nan=True)
    assert np.array_equal(fr["s_ref_m"].to_numpy(), fr["s_m"].to_numpy(), equal_nan=True)
    assert not fr["ref_offset_applied"].any()
    assert sm["ref_offset"]["long_m"] == 0.0


def test_analyse_offset_moves_the_point_along_the_heading_on_the_straight_and_the_arc():
    cam = make_camera()
    # straight, CCW (increasing s, heading -x), d = 0.10, 1.0 m/s: the point moves 0.10 m ahead in s, d unchanged
    s = np.linspace(-3.0, -2.0, 60)
    t = (s - s[0]) / 1.0
    raw = _raw_from_path(cam, quarter_point(s, SPEC.R, 0.10), t)
    fr, sm = _analyse(raw, cam, pipeline.Config(telemetry=None, ref_offset_long_m=0.10))
    ok = fr["ref_offset_applied"].to_numpy() & fr["valid"].to_numpy()
    assert ok.sum() > 40
    assert np.allclose((fr["s_ref_m"] - fr["s_m"]).to_numpy()[ok], 0.10, atol=2e-3)
    assert np.allclose((fr["d_ref_m"] - fr["d_m"]).to_numpy()[ok], 0.0, atol=2e-3)
    assert sm["ref_offset"]["long_m"] == 0.10 and sm["ref_offset"]["source"].startswith("set by")
    # lateral offset, CW travel (heading +x on the straight): left of the heading is +y = LESS d (toward the outfield)
    raw_cw = _raw_from_path(cam, quarter_point(s[::-1], SPEC.R, 0.10), t)
    fr2, _ = _analyse(raw_cw, cam, pipeline.Config(telemetry=None, ref_offset_lat_m=0.05))
    ok2 = fr2["ref_offset_applied"].to_numpy() & fr2["valid"].to_numpy()
    assert np.allclose((fr2["d_ref_m"] - fr2["d_m"]).to_numpy()[ok2], -0.05, atol=2e-3)
    assert np.allclose((fr2["s_ref_m"] - fr2["s_m"]).to_numpy()[ok2], 0.0, atol=2e-3)
    # arc, CCW at d = 0.05 (circle radius R - 0.05 about C): the tangent point is farther from C: d falls by ~ L^2 / (2 r)
    s_arc = np.linspace(-1.7, -0.2, 120)
    t_arc = (s_arc - s_arc[0]) / 0.8
    raw_arc = _raw_from_path(cam, quarter_point(s_arc, SPEC.R, 0.05), t_arc)
    fr3, _ = _analyse(raw_arc, cam, pipeline.Config(telemetry=None, ref_offset_long_m=0.10))
    ok3 = fr3["ref_offset_applied"].to_numpy() & fr3["valid"].to_numpy()
    r = SPEC.R - 0.05
    expect = -(math.hypot(r, 0.10) - r)                          # -4.3 mm... on the d = 0.05 circle
    assert np.nanmedian((fr3["d_ref_m"] - fr3["d_m"]).to_numpy()[ok3]) == pytest.approx(expect, abs=1.5e-3)
    assert np.nanmedian((fr3["s_ref_m"] - fr3["s_m"]).to_numpy()[ok3]) == pytest.approx(0.10 * 1.0, abs=6e-3)


def test_offset_changes_the_departure_decision_and_scoring_uses_the_reference_point():
    cam = make_camera()
    # CW along the straight (heading +x) at d = -0.20 (outfield side, inside the 0.27 limit); 0.10 m to the left of a +x heading
    # is +y = toward the outfield: d_ref = -0.30 is a departure
    s = np.linspace(-3.0, -2.0, 70)
    t = (s - s[0]) / 0.8
    raw = _raw_from_path(cam, quarter_point(s[::-1], SPEC.R, -0.20), t)
    fr0, sm0 = _analyse(raw, cam, pipeline.Config(telemetry=None))
    fr1, sm1 = _analyse(raw, cam, pipeline.Config(telemetry=None, ref_offset_lat_m=0.10))
    a0 = [a for a in sm0["attempts"] if a["drive"]][0]
    a1 = [a for a in sm1["attempts"] if a["drive"]][0]
    assert a0["n_departures"] == 0 and a1["n_departures"] == 1
    assert a1["abs_d_mean_m"] == pytest.approx(0.30, abs=5e-3)
    assert fr1["off_track"].any() and not fr0["off_track"].any()


# ---------------------------------------------------------------------------------------------
# sections
# ---------------------------------------------------------------------------------------------


def test_section_edges_are_aligned_to_the_joint():
    e = sections.section_edges(SPEC, 0.5)
    joint = -SPEC.arc_len
    assert e[0] == pytest.approx(SPEC.s_min) and e[-1] == 0.0
    assert np.any(np.isclose(e, joint))                          # the joint is an edge: no section straddles it
    assert np.allclose(e[:2], [-3.0878, -2.8378], atol=1e-3)
    assert np.allclose(np.diff(e)[1:-1], 0.5)                     # interior sections are 0.5 m, the ends are what is left
    assert np.diff(e)[0] == pytest.approx(0.25, abs=1e-3) and np.diff(e)[-1] == pytest.approx(0.338, abs=1e-3)
    et = sections.edges_table(SPEC, 0.5)
    assert (et.loc[et["s_hi_m"] <= joint + 1e-9, "part"] == "straight").all()
    assert (et.loc[et["s_lo_m"] >= joint - 1e-9, "part"] == "arc").all()
    for w in (0.4, 0.3, 1.0):
        ew = sections.section_edges(SPEC, w)
        assert np.any(np.isclose(ew, joint)) and np.all(np.diff(ew) > 0) and np.all(np.diff(ew) <= w + 1e-9)
    with pytest.raises(ValueError):
        sections.section_edges(SPEC, 0.0)


def test_section_index_clips_to_the_end_sections():
    e = sections.section_edges(SPEC, 0.5)
    idx = sections.section_index(np.array([-3.15, -3.0, -1.84, -1.83, -0.2, 0.05, np.nan]), e)
    assert list(idx) == [0, 0, 2, 3, 6, 6, -1]


def _frames_for_pass(speed=0.8, d_fun=lambda s: 0.05 + 0.0 * s, fps=30.0, s0=-2.9, s1=-0.1, direction=+1):
    n = int(abs(s1 - s0) / speed * fps)
    s = np.linspace(s0, s1, n)
    if direction < 0:
        s = s[::-1]
    d = d_fun(s)
    t = np.arange(n) / fps
    xy = quarter_point(s, SPEC.R, d)
    return pd.DataFrame(dict(
        t_video_s=t, valid=np.ones(n, bool), attempt=np.zeros(n, int), s_m=s, d_m=d, x_m=xy[:, 0], y_m=xy[:, 1],
        speed_mps=np.full(n, speed), jerk_mps3=np.full(n, 2.0), curvature_1pm=np.full(n, np.nan),
        steer_cmd=np.full(n, np.nan)), index=np.arange(n))


def test_attempt_sections_values_and_covered_flag():
    fr = _frames_for_pass(s0=-3.08, d_fun=lambda s: np.where(s > -1.838, 0.10, 0.02))  # 2 cm on the straight, 10 cm on the arc
    summary = dict(name="v", attempts=[dict(attempt=0, drive=True, direction="CCW")], alignment={})
    df = sections.attempt_sections(fr, summary, SPEC, 0.5, 8)
    assert set(df["section"]) == set(range(7))                   # the pass crosses all seven sections
    arc = df[df["part"] == "arc"]
    assert np.allclose(arc["d_mean_m"], 0.10) and np.allclose(arc["abs_d_max_m"], 0.10)
    assert np.allclose(df[df["part"] == "straight"]["d_mean_m"], 0.02)
    assert (df["speed_mean_mps"].round(3) == 0.8).all() and np.allclose(df["jerk_rms_mps3"], 2.0)
    assert df["n_valid"].sum() == len(fr) and df["n_moving"].sum() == len(fr) and df["covered"].all()
    # a 0.5 m section at 0.8 m/s and 30 fps holds ~19 frames; a short pass over it is not 'covered'
    fr2 = _frames_for_pass(s0=-1.6, s1=-1.5)
    d2 = sections.attempt_sections(fr2, summary, SPEC, 0.5, 8)
    assert len(d2) == 1 and not d2["covered"].iloc[0] and d2["n_moving"].iloc[0] < d2["n_required"].iloc[0]
    # a car parked in a section: its frames are valid but it is not driving through: no statistics, not covered
    fr_park = _frames_for_pass(s0=-1.6, s1=-1.5, speed=0.8).iloc[:1].copy()
    fr_park = pd.concat([fr_park] * 40, ignore_index=True)
    fr_park["t_video_s"] = np.arange(40) / 30.0
    fr_park["speed_mps"] = 0.02
    dp = sections.attempt_sections(fr_park, summary, SPEC, 0.5, 8)
    assert dp["n_valid"].iloc[0] == 40 and dp["n_moving"].iloc[0] == 0 and not dp["covered"].iloc[0] and np.isnan(dp["d_mean_m"].iloc[0])
    dall = sections.attempt_sections(fr_park, summary, SPEC, 0.5, 8, min_speed=0.0)
    assert dall["n_moving"].iloc[0] == 40 and dall["covered"].iloc[0]
    # the shorter end sections need proportionally fewer frames
    assert sections.required_frames(0.25, 0.5, 8) == 4 and sections.required_frames(0.5, 0.5, 8) == 8
    assert sections.required_frames(0.01, 0.5, 8) == 3
    # steering rate only for fine-aligned runs
    fr3 = fr.copy()
    fr3["steer_cmd"] = np.sin(fr3["t_video_s"])
    coarse = sections.attempt_sections(fr3, summary, SPEC, 0.5, 8)
    fine = sections.attempt_sections(fr3, dict(summary, alignment=dict(fine=True)), SPEC, 0.5, 8)
    assert coarse["n_steer"].sum() == 0 and fine["n_steer"].sum() > 0
    assert fine["steer_rate_rms_1ps"].dropna().between(0.0, 1.0).all()


def test_sections_use_the_reference_point_when_present():
    fr = _frames_for_pass()
    fr["s_ref_m"] = fr["s_m"] + 0.6                              # shifts every frame one section toward the apex
    fr["d_ref_m"] = fr["d_m"] + 0.01
    summary = dict(name="v", attempts=[dict(attempt=0, drive=True, direction="CCW")], alignment={})
    a = sections.attempt_sections(fr.drop(columns=["s_ref_m", "d_ref_m"]), summary, SPEC)
    b = sections.attempt_sections(fr, summary, SPEC)
    assert np.allclose(b["d_mean_m"].to_numpy()[:3], 0.06) and np.allclose(a["d_mean_m"].to_numpy()[:3], 0.05)
    assert b["section"].max() == 6 and a["section"].max() == 6 and list(b["section"])[0] > list(a["section"])[0]


def test_aggregate_pools_covered_attempts_frame_weighted():
    rows = []
    for k, (n1, n2, d1, d2) in enumerate([(20, 10, 0.04, 0.10), (10, 3, 0.10, 0.50)]):   # second attempt: 3 frames only
        for sec, n, d in ((3, n1, d1), (4, n2, d2)):
            rows.append(dict(video="v", run="R1", model="m", throttle=0.5, session="s", attempt=k, drive=True, direction="CW",
                             section=sec, part="arc", s_lo_m=-1.838, s_hi_m=-1.338, length_m=0.5, n_valid=n + 5, n_moving=n,
                             n_required=8, covered=n >= 8, s_extent_m=0.4, off_track_frames=0, abs_d_mean_m=abs(d),
                             abs_d_max_m=abs(d) + 0.01, d_mean_m=d, speed_mean_mps=0.5 + 0.1 * k, jerk_rms_mps3=2.0 + k, n_jerk=n,
                             steer_rate_rms_1ps=np.nan, n_steer=0))
    agg = sections.aggregate(pd.DataFrame(rows), SPEC, 0.5, 8)
    m = agg[(agg["level"] == "model") & (agg["section"] == 3)].iloc[0]
    assert m["n_attempts"] == 2 and m["n_covered"] == 2 and m["n_moving"] == 30 and m["n_valid"] == 40
    assert m["d_mean_m"] == pytest.approx((20 * 0.04 + 10 * 0.10) / 30)
    assert m["speed_mean_mps"] == pytest.approx((20 * 0.5 + 10 * 0.6) / 30)
    assert m["jerk_rms_mps3"] == pytest.approx(math.sqrt((20 * 4 + 10 * 9) / 30))
    s4 = agg[(agg["level"] == "model") & (agg["section"] == 4)].iloc[0]
    assert s4["n_attempts"] == 2 and s4["n_covered"] == 1 and s4["d_mean_m"] == pytest.approx(0.10)  # the 3-frame attempt is left out
    empty = agg[(agg["level"] == "model") & (agg["section"] == 0)].iloc[0]
    assert empty["n_attempts"] == 0 and not empty["covered"] and np.isnan(empty["d_mean_m"])
    assert set(agg["level"]) == {"run", "model"}
