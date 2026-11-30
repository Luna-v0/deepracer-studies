"""Evaluation measures and the geometric solver on constructed cases with known answers."""
import numpy as np

from realtrack_learned import metrics as MT
from realtrack_learned import solve as SV
from realtrack_learned import synth as S
from realtrack_learned import tracks as T
from realtrack.geometry import Camera


def _cam(k1=0.0):
    C = np.array([-2.6, 1.0, 1.65])
    tgt = np.array([-0.5, 1.0, 0.0])
    return S.look_camera(C, tgt - C, 0.03, 1370.0, 960, 540, 1920, 1080, k1=k1)


def _shifted(cam: Camera, d):
    C = cam.center + np.asarray(d, float)
    return Camera(cam.f, cam.cx, cam.cy, cam.R.copy(), -cam.R @ C, cam.width, cam.height, k1=cam.k1, k2=cam.k2)


def test_identical_cameras_zero():
    cam = _cam(0.05)
    P = T.get("quarter").eval_pts
    r = MT.reproj(cam, cam, P)
    g = MT.ground(cam, cam, P)
    e = MT.err248(cam, cam, P)
    assert r["vis_med"] < 1e-9 and g["med_cm"] < 1e-9 and e["med"] < 1e-9 and e["ground_cm"] < 1e-9


def test_ground_error_equals_camera_translation():
    cam = _cam()
    est = _shifted(cam, [0.03, -0.04, 0.0])              # 5 cm in the floor plane
    P = T.get("quarter").eval_pts
    g = MT.ground(est, cam, P)
    assert abs(g["med_cm"] - 5.0) < 1e-6 and abs(g["max_cm"] - 5.0) < 1e-6
    # on the plane z = h the same horizontal shift gives the same error
    gl = MT.ground(est, cam, T.get("quarter").road_pts, z=MT.H_LED)
    assert abs(gl["med_cm"] - 5.0) < 1e-6
    # a pure height error scales with the distance: not constant, but positive
    est_h = _shifted(cam, [0, 0, 0.05])
    assert MT.ground(est_h, cam, P)["med_cm"] > 1.0


def test_reproj_known_pixel_offset():
    cam = _cam()
    est = Camera(cam.f, cam.cx + 3.0, cam.cy - 4.0, cam.R.copy(), cam.t.copy(), 1920, 1080)
    r = MT.reproj(est, cam, T.get("quarter").eval_pts)
    assert abs(r["vis_med"] - 5.0) < 1e-6 and abs(r["all_med"] - 5.0) < 1e-6


def test_oval_symmetry_is_scored_modulo_rotation():
    L = T.get("oval")
    C = np.array([1.25, -3.5, 2.0])
    cam = S.look_camera(C, np.array([1.25, 0.0, 0.0]) - C, 0.0, 1300.0, 960, 540, 1920, 1080)
    Trot = L.symmetries[1]
    A = np.diag([-1.0, -1.0, 1.0])
    b = np.array([Trot[0, 2], Trot[1, 2], 0.0])
    Re = cam.R @ A
    est = Camera(cam.f, cam.cx, cam.cy, Re, cam.t - Re @ b, 1920, 1080)
    assert MT.reproj(est, cam, L.eval_pts)["vis_med"] > 50
    r = MT.reproj(est, cam, L.eval_pts, L.symmetries)
    g = MT.ground(est, cam, L.eval_pts, group=L.symmetries)
    assert r["vis_med"] < 1e-6 and r["sym"] == 1 and g["med_cm"] < 1e-6


def test_solver_recovers_camera_from_exact_and_noisy_correspondences():
    cam = _cam(k1=0.08)
    lb = S.Letterbox(1920, 1080)
    u, v, inside = lb.label_grid_ref()
    xy = S.floor_points(cam, u, v)
    L = T.get("quarter")
    m = inside & np.isfinite(xy[..., 0]) & (L.class_at(np.where(np.isfinite(xy), xy, -1e4)) >= 2)
    uu, vv, P = u[m], v[m], xy[m]
    st = SV.solve(uu, vv, P, np.zeros(len(uu)), 1920, 1080)
    assert st["ok"]
    assert MT.reproj(st["camera"], cam, L.eval_pts)["vis_med"] < 0.05
    assert abs(st["k1"] - 0.08) < 1e-3
    # 30 % gross outliers + 1 cm noise on the plane coordinates
    rng = np.random.default_rng(0)
    Pn = P + rng.normal(0, 0.01, P.shape)
    bad = rng.random(len(P)) < 0.3
    Pn[bad] = rng.uniform([-2, 0], [1.2, 2.2], (bad.sum(), 2))
    st = SV.solve(uu, vv, Pn, np.zeros(len(uu)), 1920, 1080)
    assert st["ok"] and MT.reproj(st["camera"], cam, L.eval_pts)["vis_med"] < 2.0


def test_solver_refuses_too_few_points():
    st = SV.solve(np.zeros(5), np.zeros(5), np.zeros((5, 2)), np.zeros(5), 1920, 1080)
    assert not st["ok"]


def test_led_height_comes_from_realtrack_and_old_pools_keep_0_12():
    from realtrack.geometry import H_LED_M
    assert MT.H_LED == H_LED_M == S.LED_HEIGHT_M                  # evaluation and NEW renders use realtrack's constant (0.09 m)
    assert S.LED_HEIGHT_LEGACY_POOL_M == 0.12                     # the pools in runs/ were drawn with the LED here and were not regenerated
