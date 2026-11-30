"""Generator labels are exact: label coordinates reproject onto their pixels, a plane point drawn
on the plan appears where the label camera projects it, and the generator is deterministic."""
import numpy as np
import pytest

from realtrack_learned import synth as S
from realtrack_learned import tracks as T


@pytest.mark.parametrize("idx,track", [(0, "quarter"), (1, "oval"), (2, "reinvent"), (3, None), (4, None)])
def test_label_coords_reproject(idx, track):
    d = S.render(idx, seed=11, track=track)
    cam, lb = d["camera"], d["letterbox"]
    u, v, inside = lb.label_grid_ref()
    m = d["seg"] > 0
    assert m.sum() > 50
    p = cam.project(np.column_stack([d["xy"][m][:, 0], d["xy"][m][:, 1]]).astype(np.float64))
    err = np.hypot(p[:, 0] - u[m], p[:, 1] - v[m])
    # xy is stored as float32: |x| <= 9 m -> ~1e-6 m -> << 0.01 px at the reference resolution
    assert np.nanmax(err) < 0.01


def test_floor_points_matches_realtrack_backproject():
    d = S.render(5, seed=11, track="quarter", dr=False)
    cam = d["camera"]
    cam.k1, cam.k2 = 0.15, -0.03
    rng = np.random.default_rng(0)
    px = rng.uniform([0, 0], [cam.width, cam.height], (500, 2))
    a = S.floor_points(cam, px[:, 0], px[:, 1])
    b = cam.backproject(px)
    ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    assert ok.sum() > 100
    assert np.max(np.abs(a[ok] - b[ok])) < 1e-6


@pytest.mark.parametrize("track", ["quarter", "oval", "reinvent"])
def test_marker_appears_where_label_camera_projects_it(track):
    """A red disc drawn on the PLAN at a known (x, y) shows up in the warped image at the pixel the
    sample's camera projects (x, y) to: in the supersampled render and in the network input."""
    L = T.get(track)
    for idx in range(6, 30):
        d0 = S.render(idx, seed=21, track=track, dr=False, car_p=0.0)
        cam, lb = d0["camera"], d0["letterbox"]
        p = cam.project(L.eval_pts)
        ok = np.isfinite(p).all(1) & (p[:, 0] > 60) & (p[:, 0] < cam.width - 60) & (p[:, 1] > 60) & (p[:, 1] < cam.height - 60)
        if ok.sum() < 3:
            continue
        # a point on the road between the lines, far enough from other markers
        X = L.eval_pts[np.flatnonzero(ok)[len(np.flatnonzero(ok)) // 2]]
        d = S.render(idx, seed=21, track=track, dr=False, car_p=0.0, marker=X[None], cam=cam, marker_r=0.06)
        img = d["render"]
        red = (img[..., 2] > 200) & (img[..., 1] < 40) & (img[..., 0] < 40)
        if red.sum() < 30:
            continue                    # too far away to measure a centroid
        ys, xs = np.nonzero(red)
        s_r = img.shape[1] / cam.width
        u_hat, v_hat = (xs.mean() + 0.5) / s_r - 0.5, (ys.mean() + 0.5) / s_r - 0.5
        u, v = cam.project(X[None])[0]
        # the disc's centroid in the image is offset from the projected centre only by perspective (tiny)
        assert np.hypot(u_hat - u, v_hat - v) < 0.5 / s_r      # half a render pixel
        net = d["image"]
        # the dash colour (B 26, G 166, R 242) has R - G = 76: the threshold keeps only marker pixels
        rg = net[..., 2].astype(float) - net[..., 1]
        rb = net[..., 2].astype(float) - net[..., 0]
        redn = (rg > 90) & (rb > 90)
        ys, xs = np.nonzero(redn)
        assert len(xs) > 0
        w = rg[ys, xs] - 90
        un, vn = lb.ref_to_net(u, v)
        assert np.hypot((xs * w).sum() / w.sum() - un, (ys * w).sum() / w.sum() - vn) < 0.5   # half a network pixel
        return
    pytest.skip("no sample with a resolvable marker")


def test_seg_matches_plan_without_occluders():
    for idx in range(3):
        d = S.render(idx, seed=31, dr=False, car_p=0.0)
        L = T.get(d["track"])
        u, v, inside = d["letterbox"].label_grid_ref()
        xy = S.floor_points(d["camera"], u, v)
        ok = inside & np.isfinite(xy[..., 0])
        expect = L.class_at(np.where(ok[..., None], xy, -1e4))
        agree = (expect[ok] == d["seg"][ok]).mean()
        assert agree > 0.97          # disagreement only at class boundaries (label = nearest render pixel)


def test_deterministic():
    a = S.render(7, seed=3)
    b = S.render(7, seed=3)
    assert np.array_equal(a["image"], b["image"])
    assert np.array_equal(a["seg"], b["seg"])
    assert np.array_equal(np.nan_to_num(a["xy"]), np.nan_to_num(b["xy"]))
    c = S.render(8, seed=3)
    assert not np.array_equal(a["image"], c["image"])


def test_letterbox_roundtrip():
    for W, H in ((1920, 1080), (1080, 1920), (1920, 1440)):
        lb = S.Letterbox(W, H)
        u = np.array([0.0, 100.3, W - 1.0])
        v = np.array([0.0, 50.7, H - 1.0])
        x, y = lb.ref_to_net(u, v)
        uu, vv = lb.net_to_ref(x, y)
        assert np.allclose(u, uu) and np.allclose(v, vv)
