"""Optional lens distortion (k1, k2) and free principal point: geometry round trips, backward
compatible serialisation, and the calibration fit recovering them from synthetic features."""
import numpy as np
import pytest

from realtrack import calibrate
from realtrack.geometry import H_LED_M, Camera

from test_geometry import make_camera
from test_pipeline_parts import SPEC, synthetic_features


def distorted(k1=-0.06, k2=0.02, dcx=12.0, dcy=-8.0, f=1360.0):
    cam = make_camera(f=f)
    cam.k1, cam.k2 = k1, k2
    cam.cx += dcx
    cam.cy += dcy
    return cam


def test_default_camera_is_the_old_pinhole_and_serialises_unchanged():
    cam = make_camera()
    assert not cam.has_distortion
    d = cam.to_dict()
    assert "k1" not in d and "k2" not in d          # nothing new in a calibration without distortion
    P = np.array([[0.3, 1.0, 0.0], [-0.5, 0.4, 0.12]])
    Xc = P @ cam.R.T + cam.t
    expect = np.column_stack([cam.f * Xc[:, 0] / Xc[:, 2] + cam.cx, cam.f * Xc[:, 1] / Xc[:, 2] + cam.cy])
    assert np.allclose(cam.project(P), expect, atol=1e-9)
    assert np.allclose(cam.undistort_px(expect), expect)
    # an old json (no k1/k2) loads with no distortion; a new one round-trips
    old = Camera.from_dict(d)
    assert old.k1 == 0.0 and old.k2 == 0.0
    cd = distorted()
    back = Camera.from_dict(cd.to_dict())
    assert (back.k1, back.k2) == (cd.k1, cd.k2)
    assert np.allclose(back.project(P), cd.project(P), atol=1e-9)


@pytest.mark.parametrize("k1,k2", [(-0.06, 0.0), (0.05, 0.0), (-0.08, 0.04), (0.03, -0.02)])
def test_project_backproject_roundtrip_with_distortion(k1, k2):
    cam = distorted(k1, k2)
    rng = np.random.default_rng(0)
    for z in (0.0, 0.12):
        P = np.column_stack([rng.uniform(-1.5, 1.2, 300), rng.uniform(0.0, 2.0, 300), np.full(300, z)])
        px = cam.project(P)
        assert np.allclose(cam.backproject(px, z=z), P[:, :2], atol=1e-8)


def test_distortion_moves_the_pixels_radially_and_undistort_inverts():
    cam = distorted(k1=-0.06, k2=0.0, dcx=0, dcy=0)
    P = np.array([[0.5, 1.2, 0.0], [-1.0, 0.3, 0.0]])
    px, px0 = cam.project(P), cam.pinhole().project(P)
    ctr = np.array([cam.cx, cam.cy])
    r, r0 = np.linalg.norm(px - ctr, axis=1), np.linalg.norm(px0 - ctr, axis=1)
    assert np.all(r < r0)                                   # barrel (k1 < 0): points pulled to the centre
    assert np.allclose(cam.undistort_px(px), px0, atol=1e-7)


def test_scaled_camera_keeps_distortion_and_matches_resized_image():
    cam = distorted()
    big = cam.scaled(2.0)
    P = np.array([[0.2, 1.0, 0.0], [-0.5, 0.4, 0.12]])
    assert (big.k1, big.k2) == (cam.k1, cam.k2)
    assert np.allclose(big.project(P), 2 * cam.project(P), atol=1e-8)


def _start(true, cam0):
    p = true.params()
    p[0] *= 1.03
    p[1:4] += np.radians([0.5, -0.4, 0.3])
    p[4:7] += [0.02, -0.01, 0.03]
    return Camera.from_params(p, cam0.cx, cam0.cy, true.width, true.height)


def test_refine_default_ignores_distortion_flags_off():
    """Without fit_k1 / free_pp the fit keeps k = 0 and the principal point: the old behaviour."""
    true = distorted()
    F = synthetic_features(true)
    cam0 = make_camera()
    cam, R, info = calibrate.refine(_start(true, cam0), SPEC.R, SPEC, F.border_px, F.dash_centroids)
    assert cam.k1 == 0.0 and cam.k2 == 0.0 and (cam.cx, cam.cy) == (cam0.cx, cam0.cy)
    assert info["free"] == ["f", "rx", "ry", "rz", "tx", "ty", "tz"]


def test_refine_recovers_k1_and_pp_and_lowers_ground_error():
    true = distorted(k1=-0.06, k2=0.0, dcx=12.0, dcy=-8.0)
    F = synthetic_features(true, noise_px=0.3)
    cam0 = make_camera()
    start = _start(true, cam0)
    pin, _, _ = calibrate.refine(start, SPEC.R, SPEC, F.border_px, F.dash_centroids)
    k1c, _, _ = calibrate.refine(start, SPEC.R, SPEC, F.border_px, F.dash_centroids, fit_k1=True)
    full, _, info = calibrate.refine(start, SPEC.R, SPEC, F.border_px, F.dash_centroids, fit_k1=True, free_pp=True)
    e_pin = calibrate.compare_cameras(true, pin, SPEC.R, SPEC)["mean_m"]
    e_k1 = calibrate.compare_cameras(true, k1c, SPEC.R, SPEC)["mean_m"]
    e_full = calibrate.compare_cameras(true, full, SPEC.R, SPEC)["mean_m"]
    assert k1c.k1 == pytest.approx(-0.06, abs=0.02)         # the pp offset is not modelled here
    assert full.k1 == pytest.approx(-0.06, abs=0.01)
    assert (full.cx - cam0.cx) == pytest.approx(12.0, abs=3.0)
    assert (full.cy - cam0.cy) == pytest.approx(-8.0, abs=3.0)
    assert e_k1 < 0.5 * e_pin and e_full < 0.5 * e_pin
    assert e_full < 0.002                                  # 2 mm on the ground
    assert info["free"][-3:] == ["k1", "dcx", "dcy"] and info["distortion"]["k1"] == pytest.approx(full.k1)
    st = calibrate.residual_stats(full, SPEC.R, SPEC, F)
    assert st["border_median_px"] < 0.5


def test_refine_recovers_k2_in_two_stages():
    true = distorted(k1=-0.06, k2=0.03, dcx=0.0, dcy=0.0)
    F = synthetic_features(true, noise_px=0.2)
    cam0 = make_camera()
    cam, _, info = calibrate.refine(_start(true, cam0), SPEC.R, SPEC, F.border_px, F.dash_centroids,
                                    fit_k1=True, fit_k2=True)
    assert "k2" in info["free"]
    assert calibrate.compare_cameras(true, cam, SPEC.R, SPEC)["mean_m"] < 0.002
    assert calibrate.residual_stats(cam, SPEC.R, SPEC, F)["border_median_px"] < 0.5


def test_register_with_fit_opts_records_both_fits():
    """The pinhole registration is kept in extra['distortion'] and the extended camera replaces it
    only when it fits at least as well."""
    true = distorted(k1=-0.06, k2=0.0, dcx=0.0, dcy=0.0)
    F = synthetic_features(true)
    cam0 = make_camera()
    # register() extracts features from an image; here call refine + the same keep rule directly
    pin, _, _ = calibrate.refine(_start(true, cam0), SPEC.R, SPEC, F.border_px, F.dash_centroids)
    ext, _, _ = calibrate.refine(pin, SPEC.R, SPEC, F.border_px, F.dash_centroids, fit_k1=True)
    st_p = calibrate.residual_stats(pin, SPEC.R, SPEC, F)
    st_x = calibrate.residual_stats(ext, SPEC.R, SPEC, F)
    assert st_x["border_median_px"] <= st_p["border_median_px"] + 0.05
    assert calibrate._distortion_monotonic(ext)
    bad = make_camera()
    bad.k1 = -0.9
    assert not calibrate._distortion_monotonic(bad)


def test_fit_opts_from_config():
    from realtrack import pipeline
    assert pipeline.fit_opts(pipeline.Config()) is None                      # default: the pinhole fit
    assert pipeline.fit_opts(pipeline.Config(distortion="k1")) == dict(fit_k1=True, fit_k2=False, free_pp=False)
    assert pipeline.fit_opts(pipeline.Config(distortion="k1k2", free_pp=True)) == dict(fit_k1=True, fit_k2=True, free_pp=True)
    assert pipeline.fit_opts(pipeline.Config(free_pp=True)) == dict(fit_k1=False, fit_k2=False, free_pp=True)
    with pytest.raises(ValueError):
        pipeline.fit_opts(pipeline.Config(distortion="k3"))


def test_inlier_border_drops_pixels_that_are_not_lines():
    true = make_camera()
    F = synthetic_features(true, noise_px=0.2)
    rng = np.random.default_rng(1)
    junk = np.column_stack([rng.uniform(100, 1800, 300), rng.uniform(50, 1000, 300)])
    mixed = np.vstack([F.border_px, junk])
    keep = calibrate.inlier_border(true, SPEC.R, SPEC, mixed, gate_px=6.0)
    assert len(F.border_px) * 0.98 <= len(keep) <= len(F.border_px) + 0.35 * len(junk)   # junk near a line may stay
    assert len(keep) < len(mixed) - 0.5 * len(junk)


def _video_dict(cam, raw, name="synthetic"):
    return dict(name=name, cam=cam, raw=raw, summary=dict(
        name=name, start_time=None, h_led_m=H_LED_M, resolution=[1920, 1080], duration_s=float(raw["t_video_s"].iloc[-1])))


def test_led_effect_of_a_lens_term_is_small_and_a_null_change_is_zero():
    import pandas as pd
    from realtrack import checks
    from test_offset_sections import _raw_from_path
    from realtrack.trackmodel import quarter_point
    cam = make_camera()
    s = np.linspace(-1.7, -0.2, 120)                                         # a CCW pass over the arc at d = 0.05
    t = np.arange(120) / 30.0
    raw = _raw_from_path(cam, quarter_point(s, SPEC.R, 0.05), t)
    v = _video_dict(cam, raw)
    fr0, sm0 = checks.project_frames(v, cam, SPEC)
    same = checks.led_effect(v, fr0, sm0, *checks.project_frames(v, cam, SPEC), cam, SPEC)
    assert same["drive_frames"]["all"]["xy_max_cm"] < 1e-9
    lens = make_camera()
    lens.k1 = 0.07
    eff = checks.led_effect(v, fr0, sm0, *checks.project_frames(v, lens, SPEC), cam, SPEC)
    a = eff["drive_frames"]["all"]
    assert a["n"] > 80 and 0.0 < a["xy_max_cm"] < 40.0                       # the same pixels seen through another camera
    assert {"near", "far", "img-inner", "img-outer"} <= set(eff["drive_frames"])
    assert eff["attempts"] and eff["attempts"][0]["n_dep_base"] == 0


def test_offset_check_runs_on_a_synthetic_video_and_reports_the_shift_along_the_path():
    from realtrack import checks
    from test_offset_sections import _raw_from_path
    from realtrack.trackmodel import quarter_point
    cam = make_camera()
    s = np.linspace(-3.0, -2.0, 60)                                          # CCW along the straight, 1 m/s
    t = (s - s[0]) / 1.0
    v = _video_dict(cam, _raw_from_path(cam, quarter_point(s, SPEC.R, 0.10), t))
    r = checks.offset_check(v, SPEC, offsets=(0.10, 0.15))
    o = r["offsets"]["0.10"]
    assert o["label"].startswith("ASSUMED")
    assert o["frames"]["straight"]["s_mean_signed_cm"] == pytest.approx(10.0, abs=0.3)
    assert abs(o["frames"]["straight"]["d_mean_signed_cm"]) < 0.3
    assert o["flips_into_off_track"] == 0 and "0.15" in r["offsets"]
    assert "ASSUMED" in checks.offset_md([r])


def _render_track(cam):
    """The design (asphalt, white lines, yellow dashes) rendered through `cam` onto a brown 'desk'."""
    import cv2
    from realtrack.trackmodel import quarter_point
    img = np.full((cam.height, cam.width, 3), (70, 110, 140), np.uint8)
    s = np.linspace(SPEC.s_min, 0, 600)
    poly = np.vstack([cam.project(quarter_point(s, SPEC.R, SPEC.road / 2)), cam.project(quarter_point(s[::-1], SPEC.R, -SPEC.road / 2))])
    cv2.fillPoly(img, [poly.astype(np.int32)], (45, 45, 45))
    for d in (SPEC.e, -SPEC.e):
        cv2.polylines(img, [cam.project(quarter_point(s, SPEC.R, d)).astype(np.int32)], False, (240, 240, 240), 5, cv2.LINE_AA)
    for c in SPEC.dash_centres_s():
        P = cam.project(quarter_point(np.linspace(c - 0.095, c + 0.095, 20), SPEC.R, 0.0))
        cv2.polylines(img, [P.astype(np.int32)], False, (0, 200, 240), 6, cv2.LINE_AA)
    return img


def test_register_with_fit_opts_end_to_end_on_a_rendered_image():
    true = make_camera(f=1360.0)
    true.k1 = -0.06
    img = _render_track(true)
    p = true.params()
    p[0] *= 1.04
    p[1:4] += np.radians([0.6, -0.5, 0.3])
    p[4:7] += [0.02, -0.015, 0.03]
    start = Camera.from_params(p, true.cx, true.cy, true.width, true.height)
    cam0, F, st0, extra0 = calibrate.register(img, SPEC, init_cams=[start], log=lambda *a: None)
    assert cam0.k1 == 0.0 and "distortion" not in extra0                       # default: unchanged
    cam1, _, st1, extra1 = calibrate.register(img, SPEC, init_cams=[start], log=lambda *a: None,
                                              fit_opts=dict(fit_k1=True, fit_k2=False, free_pp=False))
    d = extra1["distortion"]
    assert d["kept"] and set(d) >= {"opts", "pinhole", "extended"}
    assert -0.08 < cam1.k1 < -0.04
    assert st1["border_median_px"] <= st0["border_median_px"] + 0.05 and st1["dash_median_px"] < st0["dash_median_px"]
    assert extra1["mode"].endswith("+ k1") and d["pinhole"]["residuals"]["border_median_px"] == pytest.approx(st0["border_median_px"])
