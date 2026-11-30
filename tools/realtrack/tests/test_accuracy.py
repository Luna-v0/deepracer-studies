"""Marked-pose accuracy analysis: the marks, the evaluation on exact data, and the synthetic self-test."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from realtrack import accuracy
from realtrack.geometry import H_LED_M, Camera
from realtrack.trackmodel import TrackSpec, quarter_point

SPEC = TrackSpec()


def test_standard_marks_cover_arc_straight_and_three_lateral_offsets():
    m = accuracy.standard_marks(SPEC)
    assert len(m) == 12 and list(m["mark"]) == [f"M{i:02d}" for i in range(1, 13)]
    assert (m["part"] == "arc").sum() == 7 and (m["part"] == "straight").sum() == 5
    assert sorted(set(np.round(m["d_m"], 2))) == [-0.20, 0.0, 0.20]
    assert all((m["d_m"].round(2) == dv).sum() == 4 for dv in (-0.20, 0.0, 0.20))
    assert m["s_m"].between(SPEC.s_min, 0.0).all() and (np.diff(m["s_m"]) < 0).all()
    xy = quarter_point(m["s_m"].to_numpy(), SPEC.R, m["d_m"].to_numpy(), SPEC.straight)
    assert np.allclose(m[["x_m", "y_m"]].to_numpy(), xy)
    # every mark sits at a dash centre or a gap centre (a printed feature) along s
    assert np.all(np.isclose(np.abs(m["along_from_dash_m"]), 0.0, atol=1e-9) | np.isclose(np.abs(m["along_from_dash_m"]), SPEC.dash_period() / 2, atol=1e-9))
    arc = m[m["part"] == "arc"]
    assert np.allclose(arc["arc_r_m"], SPEC.R - arc["d_m"])        # tape from the corner: radius R - d
    st = m[m["part"] == "straight"]
    assert np.allclose(st["x_m"] + st["x_from_far_wall_m"], SPEC.straight)
    assert "| M01 |" in accuracy.marks_markdown(m)


def _px_exact(cam, marks, h, n=5):
    xy = marks[["x_m", "y_m"]].to_numpy()
    rows = []
    for (_, r), x in zip(marks.iterrows(), xy):
        uv = cam.project(np.array([[x[0], x[1], h]]))[0]
        rows.append(pd.DataFrame(dict(mark=r["mark"], u=np.full(n, uv[0]), v=np.full(n, uv[1]))))
    return pd.concat(rows, ignore_index=True)


def test_evaluate_is_exact_on_noise_free_data_and_matches_the_height_formula():
    cam = accuracy.default_camera()
    marks = accuracy.standard_marks(SPEC)
    pm = accuracy.evaluate(_px_exact(cam, marks, 0.12), marks, cam, 0.12, SPEC)
    assert len(pm) == 12 and pm["err_m"].max() < 1e-8 and pm["ed_m"].abs().max() < 1e-8 and pm["es_m"].abs().max() < 1e-8
    assert pm["scatter_m"].max() < 1e-9
    # the LED really at 0.10 m, assumed 0.12: the ground point is off along the line of sight by D (h_true - h) / (C_z - h_true)
    pm2 = accuracy.evaluate(_px_exact(cam, marks, 0.10), marks, cam, 0.12, SPEC)
    Cz = cam.center[2]
    expect = pm2["dist_cam_m"] * (0.10 - 0.12) / (Cz - 0.10)
    assert np.allclose(pm2["e_range_m"], expect, atol=1e-8)
    assert np.allclose(pm2["e_cross_m"], 0.0, atol=1e-8)
    s = accuracy.summarise(pm2, cam, 0.12)
    assert s["implied_h_led_m"] == pytest.approx(0.10, abs=2e-4)
    assert not accuracy.acceptance(s)["pass"]


def test_marks_may_be_given_as_s_d_only_and_per_mark_led_height():
    cam = accuracy.default_camera()
    marks = accuracy.standard_marks(SPEC)[["mark", "s_m", "d_m"]]
    full = accuracy.standard_marks(SPEC)
    marks = marks.assign(h_led_m=0.10)
    px = _px_exact(cam, full, 0.10)
    pm = accuracy.evaluate(px, marks, cam, 0.12, SPEC)     # the per-mark measured height (0.10) overrides the default
    assert pm["err_m"].max() < 1e-8


def test_synthetic_self_test_noise_floor_and_detectable_errors():
    res = accuracy.run_synthetic(seed=0)
    ideal = res["ideal"]["summary"]["all"]
    assert ideal["d_rms_m"] < 0.006 and ideal["err_p95_m"] < 0.015       # the method's noise floor: a few mm
    assert res["ideal"]["acceptance"]["pass"]
    lo, hi = res["LED 2 cm lower than assumed"], res["LED 2 cm higher than assumed"]
    assert not lo["acceptance"]["pass"] and not hi["acceptance"]["pass"]  # a 2 cm height error is caught ...
    assert res["LED 2 cm lower than assumed"]["summary"]["implied_h_led_m"] == pytest.approx(H_LED_M - 0.02, abs=0.004)   # ... and measured
    assert res["LED 2 cm higher than assumed"]["summary"]["implied_h_led_m"] == pytest.approx(H_LED_M + 0.02, abs=0.004)
    # unmodelled lens distortion costs accuracy; fitting it recovers the ideal result
    unmod, fitted = res["lens k1=+0.07 not modelled"]["summary"]["all"], res["lens k1=+0.07, k1 fitted"]["summary"]["all"]
    assert fitted["s_rms_m"] < unmod["s_rms_m"] and fitted["err_p95_m"] <= unmod["err_p95_m"] + 1e-9
    assert "| ideal |" in accuracy.synthetic_markdown(res)


def test_evaluate_session_from_files(tmp_path):
    cam = accuracy.default_camera().scaled(2.0)                 # a 3840-wide video
    marks = accuracy.standard_marks(SPEC).iloc[:3].copy()
    marks["t0_s"] = [1.0, 6.0, 11.0]
    marks["t1_s"] = [4.0, 9.0, 14.0]
    mpath = tmp_path / "marks.csv"
    marks[["mark", "s_m", "d_m", "t0_s", "t1_s"]].to_csv(mpath, index=False)
    t = np.arange(0, 15, 1 / 30)
    u = np.full(len(t), np.nan)
    v = np.full(len(t), np.nan)
    for (_, r), (a, b) in zip(marks.iterrows(), [(1.0, 4.0), (6.0, 9.0), (11.0, 14.0)]):
        uv = cam.project(np.array([[r["x_m"], r["y_m"], 0.12]]))[0]
        sel = (t >= a) & (t <= b)
        u[sel], v[sel] = uv
    frames = pd.DataFrame(dict(t_video_s=t, led_u_px=u, led_v_px=v, detected=np.isfinite(u), occluded=False, jump=False))
    frames.loc[(t > 2.0) & (t < 2.3), "occluded"] = True        # a hand in view: dropped
    fpath = tmp_path / "frames.parquet"
    frames.to_parquet(fpath)
    ref = accuracy.default_camera()
    cpath = tmp_path / "metrics.json"
    json.dump(dict(resolution=[3840, 2160], calibration=dict(camera=ref.to_dict())), open(cpath, "w"))
    r = accuracy.evaluate_session(str(mpath), str(fpath), str(cpath), 0.12)
    pm = r["per_mark"]
    assert len(pm) == 3 and pm["err_m"].max() < 1e-6
    assert pm["n"].iloc[0] < 90 and pm["n"].iloc[1] >= 85          # the occluded frames of mark 1 were dropped
    assert r["acceptance"]["pass"]
