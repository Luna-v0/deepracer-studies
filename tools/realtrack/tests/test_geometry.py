import math

import numpy as np
import pytest

from realtrack.geometry import (Camera, apply_h, camera_from_homography, focal_from_homography,
                                homography_dlt, led_parallax_shift)


def make_camera(f=1400.0, w=1920, h=1080, C=(-2.6, 1.0, 1.65), look_at=(0.0, 1.0, 0.0), roll_deg=3.0):
    C = np.asarray(C, float)
    z = np.asarray(look_at, float) - C
    z /= np.linalg.norm(z)
    up = np.array([0, 0, 1.0])
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])  # rows: camera axes in world coords -> world->camera rotation
    r = math.radians(roll_deg)
    Rr = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    R = Rr @ R
    return Camera(f, w / 2, h / 2, R, -R @ C, w, h)


def test_camera_is_above_floor_and_proper():
    cam = make_camera()
    assert cam.height_above_floor == pytest.approx(1.65)
    assert np.linalg.det(cam.R) == pytest.approx(1.0)


def test_project_backproject_roundtrip_floor_and_height():
    cam = make_camera()
    rng = np.random.default_rng(0)
    for z in (0.0, 0.12):
        P = np.column_stack([rng.uniform(-1.5, 1.2, 200), rng.uniform(0.0, 2.0, 200), np.full(200, z)])
        px = cam.project(P)
        Q = cam.backproject(px, z=z)
        assert np.allclose(Q, P[:, :2], atol=1e-9)


def test_homography_matches_projection():
    cam = make_camera()
    P = np.array([[0, 0], [1, 0.5], [-1, 1.5], [0.3, 1.9], [0.7, 1.1]], float)
    H = cam.H_floor()
    assert np.allclose(apply_h(H, P), cam.project(P), atol=1e-9)


def test_homography_dlt_roundtrip():
    cam = make_camera()
    W = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.3], [-0.4, 1.7]], float)
    H = homography_dlt(W, cam.project(W))
    assert np.allclose(apply_h(H, W), cam.project(W), atol=1e-6)


def test_focal_and_pose_recovered_from_floor_homography():
    cam = make_camera(f=1333.0)
    W = np.array([[0, 0], [1.2, 0], [1.2, 1.5], [0, 1.5], [-0.8, 0.9]], float)
    H = homography_dlt(W, cam.project(W))
    f, est = focal_from_homography(H, cam.cx, cam.cy)
    assert f == pytest.approx(1333.0, rel=1e-4)
    # the two constraints individually can be ill-conditioned (0/0) for some views; the combined
    # least-squares estimate is the one used
    cam2 = camera_from_homography(H, f, cam.cx, cam.cy, cam.width, cam.height)
    assert np.allclose(cam2.center, cam.center, atol=1e-4)
    assert np.allclose(cam2.R, cam.R, atol=1e-5)


def test_mirrored_world_puts_camera_below_floor():
    cam = make_camera()
    W = np.array([[0, 0], [1.2, 0], [1.2, 1.5], [0, 1.5]], float)
    Wm = W * np.array([1, -1])  # label the world with a reflection
    H = homography_dlt(Wm, cam.project(W))
    f, _ = focal_from_homography(H, cam.cx, cam.cy)
    cam2 = camera_from_homography(H, f, cam.cx, cam.cy)
    assert cam2.center[2] < 0


def test_led_parallax_correction():
    """An LED at height h seen by the camera: intersecting its ray with z = h gives the true
    position; intersecting with the floor overshoots by |X - C_xy| * h / (C_z - h)."""
    cam = make_camera()
    h = 0.12
    X = np.array([[0.5, 1.2, h], [-1.0, 0.3, h], [1.1, 1.9, h]])
    px = cam.project(X)
    good = cam.backproject(px, z=h)
    floor = cam.backproject(px, z=0.0)
    assert np.allclose(good, X[:, :2], atol=1e-9)
    err = np.linalg.norm(floor - X[:, :2], axis=1)
    C = cam.center
    expected = np.linalg.norm(X[:, :2] - C[:2], axis=1) * h / (C[2] - h)
    assert np.allclose(err, expected, rtol=1e-9)
    # the helper is phrased from the floor point
    assert np.allclose(led_parallax_shift(cam, floor, h), err, rtol=1e-9)


def test_scaled_camera_matches_resized_image():
    cam = make_camera()
    big = cam.scaled(2.0)
    P = np.array([[0.2, 1.0], [-0.5, 0.4]])
    assert np.allclose(big.project(P), 2 * cam.project(P), atol=1e-9)


def test_led_height_is_one_constant_read_by_every_default():
    """geometry.H_LED_M (0.09 m, the user's ruler measurement of 2026-11-09) is the only place the height lives."""
    import inspect

    from realtrack import accuracy, detect, geometry, pipeline
    assert geometry.H_LED_M == pytest.approx(0.09)
    assert pipeline.Config().h_led == geometry.H_LED_M
    assert inspect.signature(detect.search_mask).parameters["h_led"].default == geometry.H_LED_M
    for fn in (accuracy.evaluate, accuracy.summarise, accuracy.evaluate_session):
        assert inspect.signature(fn).parameters["h_led"].default == geometry.H_LED_M
    assert 0.12 in geometry.H_LED_ALT_M and geometry.H_LED_ASSUMED_BEFORE_MEASUREMENT_M == pytest.approx(0.12)
