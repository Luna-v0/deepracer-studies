import math

import cv2
import numpy as np
import pytest

from realtrack import attempts, calibrate, kinematics, telemetry, twin
from realtrack.features import TrackFeatures
from realtrack.trackmodel import TrackSpec, quarter_point

from test_geometry import make_camera

SPEC = TrackSpec()


def synthetic_features(cam, noise_px=0.3, seed=0):
    """Line-centre pixels and dash centroids of the design as seen by `cam`."""
    rng = np.random.default_rng(seed)
    s = np.linspace(SPEC.s_min, 0.0, 1500)
    px = []
    for d in (SPEC.e, -SPEC.e):
        p = cam.project(quarter_point(s, SPEC.R, d))
        px.append(p)
    border = np.vstack(px)
    ok = (border[:, 0] > 0) & (border[:, 0] < cam.width) & (border[:, 1] > 0) & (border[:, 1] < cam.height)
    border = border[ok] + rng.normal(0, noise_px, (ok.sum(), 2))
    dash = cam.project(quarter_point(SPEC.dash_centres_s(), SPEC.R, 0.0))
    road = np.zeros((cam.height, cam.width), np.uint8)
    poly = np.vstack([cam.project(quarter_point(s, SPEC.R, SPEC.road / 2)),
                      cam.project(quarter_point(s[::-1], SPEC.R, -SPEC.road / 2))])
    cv2.fillPoly(road, [poly.astype(np.int32)], 255)
    return TrackFeatures(road, border, road * 0, dash, np.zeros_like(dash), [], (cam.height, cam.width))


def test_refine_recovers_camera_from_design_features():
    true = make_camera(f=1360.0)
    F = synthetic_features(true)
    # perturbed start: 5 % focal, a few cm and a degree off
    p = true.params()
    p[0] *= 1.05
    p[1:4] += np.radians([1.0, -0.8, 0.5])
    p[4:7] += [0.03, -0.02, 0.04]
    start = calibrate.Camera.from_params(p, true.cx, true.cy, true.width, true.height)
    cam, R, info = calibrate.refine(start, SPEC.R, SPEC, F.border_px, F.dash_centroids)
    st = calibrate.residual_stats(cam, R, SPEC, F)
    assert st["border_median_px"] < 0.5
    cmp = calibrate.compare_cameras(true, cam, SPEC.R, SPEC)
    assert cmp["max_m"] < 0.01


def test_wilson_interval():
    lo, hi = attempts.wilson(0, 10)
    assert lo == 0.0 and 0.15 < hi < 0.3
    lo, hi = attempts.wilson(5, 10)
    assert lo < 0.5 < hi
    assert all(math.isnan(v) for v in attempts.wilson(0, 0))


def test_kinematics_on_a_circle():
    r, v = 1.0, 1.2
    t = np.cumsum(np.r_[0, np.random.default_rng(1).uniform(0.03, 0.037, 120)])  # VFR ~30 fps
    th = v * t / r
    x, y = r * np.cos(th), r * np.sin(th)
    k = kinematics.kinematics(t, x, y)
    mid = slice(15, -15)
    assert np.nanmedian(k["speed"][mid]) == pytest.approx(v, rel=1e-3)
    assert np.nanmedian(k["curvature"][mid]) == pytest.approx(1 / r, rel=1e-2)   # CCW = +
    assert np.nanmedian(k["yaw_rate"][mid]) == pytest.approx(v / r, rel=1e-2)
    k2 = kinematics.kinematics(t, x, -y)  # mirrored: clockwise
    assert np.nanmedian(k2["curvature"][mid]) == pytest.approx(-1 / r, rel=1e-2)


def test_command_lookup_and_lag_recovery():
    rng = np.random.default_rng(3)
    tc = np.arange(0, 40, 0.07)
    steer = np.clip(np.cumsum(rng.normal(0, 0.15, len(tc))) * 0.2, -1, 1)
    run = dict(t_ns=(1_000_000_000_000 + tc * 1e9).astype(np.int64), steer=steer, throttle=np.full(len(tc), 0.5))
    s_at, thr, age = telemetry.command_at(run, np.array([-0.1, 0.0, 0.1, 50.0]))
    assert math.isnan(s_at[0]) and s_at[1] == steer[0] and s_at[2] == steer[1] and math.isnan(s_at[3])
    # response = steering delayed by 0.25 s, seen at video time t = t_car + offset
    offset, lag = 3.0, 0.25
    tv = np.arange(4, 40, 1 / 30)
    resp = telemetry.command_at(run, tv - offset - lag)[0] * 1.5 + rng.normal(0, 0.05, len(tv))
    groups = (tv // 4).astype(int)
    out = telemetry.xcorr_lag(tv, resp, run, offset, groups, n_boot=50)
    assert out["ok"] and out["lag_s"] == pytest.approx(lag, abs=0.03)
    assert out["lag_ci90_s"][0] - 0.02 <= lag <= out["lag_ci90_s"][1] + 0.02


def test_attempt_scoring_bend_and_departure():
    # a CCW drive over the whole arc, with a departure on the straight
    s = np.linspace(-2.6, -0.02, 200)
    d = np.where((s > -2.3) & (s < -2.15), 0.33, 0.05)
    t = np.linspace(0, 4, 200)
    xy = quarter_point(s, SPEC.R, d)
    fr = dict(t=t, valid=np.ones(200, bool), s=s, d=d, x=xy[:, 0], y=xy[:, 1], speed=np.full(200, 0.7),
              curvature=np.full(200, np.nan), jerk=np.full(200, np.nan))
    a = attempts.score_attempt(fr, 0, 199, SPEC, 4.0)
    assert a["drive"] and a["direction"] == "CCW"
    assert a["n_departures"] == 1 and a["bend_traversal"] and a["bend_clean"] and not a["completion"]
    assert a["progress_m"] == pytest.approx(0.3, abs=0.02)


def test_twin_export(tmp_path):
    info = twin.export(str(tmp_path), SPEC, step=0.05)
    r = np.load(tmp_path / "lara_stadium.npy")
    assert r.shape[1] == 6
    assert np.allclose(np.linalg.norm(r[:, 2:4] - r[:, 4:6], axis=1), 2 * SPEC.half_width, atol=1e-6)
    assert np.allclose(r[0, :2], [-SPEC.R, 0])
    assert info["routes"]["stadium"]["shoelace_area_m2"] > 0
    # inner border is on the infield side (closer to the corner centre C)
    assert np.linalg.norm(r[0, 2:4]) < np.linalg.norm(r[0, 4:6])
    tile = np.load(tmp_path / "lara_tile.npy")
    assert np.allclose(tile[0, :2], [1.25, SPEC.R]) and np.allclose(tile[-1, :2], [-SPEC.R, 0], atol=1e-9)


def test_led_candidates_need_a_saturated_core_and_skip_static_blue():
    from realtrack import detect
    img = np.full((200, 300, 3), (60, 140, 60), np.uint8)          # green floor (BGR)
    cv2.circle(img, (60, 100), 8, (255, 40, 20), -1)                # saturated blue LED
    cv2.circle(img, (150, 100), 8, (255, 225, 215), -1)             # bluish-white glare, S ~ 40-50
    cv2.circle(img, (240, 100), 8, (255, 40, 20), -1)               # a static blue lamp
    bg = np.full_like(img, (60, 140, 60))
    cv2.circle(bg, (240, 100), 8, (255, 40, 20), -1)                # ... also in the background
    c = detect.led_candidates(img, None, exclude=detect.static_blue(bg))
    xs = sorted(round(x) for x, _, _ in c)
    assert xs == [60]
