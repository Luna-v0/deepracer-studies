"""Pre-generated pools of synthetic frames (so that every design trains on the SAME frames) and the
torch Dataset that reads them.

A pool directory holds: img.bin + img_off.npy (JPEG q95 bytes of the NET x NET input), seg.npy
(uint8 LBL x LBL labels), meta.npz (track id, camera, car). The track-plane coordinate labels are
NOT stored: they are recomputed from the stored camera at load time (synth.floor_points on the label
grid), exactly as the generator computes them, and masked by seg > 0.
"""
from __future__ import annotations

import os
import time
from multiprocessing import Pool

import cv2
import numpy as np

from . import synth as S
from . import tracks as T
from realtrack.geometry import Camera


def cam_to_vec(c: Camera) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(c.R)
    return np.r_[c.f, c.cx, c.cy, rvec.ravel(), c.t, c.k1, c.k2, c.width, c.height].astype(np.float64)


def vec_to_cam(v) -> Camera:
    R, _ = cv2.Rodrigues(np.asarray(v[3:6], float).reshape(3, 1))
    return Camera(float(v[0]), float(v[1]), float(v[2]), R, np.asarray(v[6:9], float), int(v[11]), int(v[12]),
                  k1=float(v[9]), k2=float(v[10]))


def _work(args):
    i, seed, car_p, track = args
    os.nice(19) if os.getpriority(os.PRIO_PROCESS, 0) < 19 else None
    d = S.render(i, seed, track=track, car_p=car_p)
    ok, enc = cv2.imencode(".jpg", d["image"], [cv2.IMWRITE_JPEG_QUALITY, 95])
    car = d["car"]
    return (i, enc.tobytes(), d["seg"], d["track_id"], cam_to_vec(d["camera"]),
            car is not None, np.array(car["led_xy"] if car else [np.nan] * 2), np.array(car["led_px"] if car else [np.nan] * 2))


def generate_pool(out_dir: str, seed: int, n: int, procs: int = 7, car_p: float = 0.5, track: str | None = None):
    os.makedirs(out_dir, exist_ok=True)
    seg = np.lib.format.open_memmap(os.path.join(out_dir, "seg.npy"), "w+", np.uint8, (n, S.LBL, S.LBL))
    tid = np.zeros(n, np.int8)
    camv = np.zeros((n, 13))
    car_ok = np.zeros(n, bool)
    led_xy = np.full((n, 2), np.nan)
    led_px = np.full((n, 2), np.nan)
    blobs = [None] * n
    t0 = time.time()
    with Pool(procs) as pool:
        for k, (i, b, sg, t, cv, co, lx, lp) in enumerate(pool.imap_unordered(_work, [(i, seed, car_p, track) for i in range(n)], chunksize=16)):
            blobs[i] = b
            seg[i] = sg
            tid[i], camv[i], car_ok[i], led_xy[i], led_px[i] = t, cv, co, lx, lp
            if (k + 1) % 2000 == 0:
                print(f"[pool {os.path.basename(out_dir)}] {k + 1}/{n} {time.time() - t0:.0f}s", flush=True)
    off = np.cumsum([0] + [len(b) for b in blobs])
    with open(os.path.join(out_dir, "img.bin"), "wb") as f:
        for b in blobs:
            f.write(b)
    np.save(os.path.join(out_dir, "img_off.npy"), off)
    seg.flush()
    np.savez(os.path.join(out_dir, "meta.npz"), track_id=tid, cam=camv, car_ok=car_ok, led_xy=led_xy, led_px=led_px,
             seed=seed, n=n, car_p=car_p, led_h_m=S.LED_HEIGHT_M)
    print(f"[pool] wrote {n} frames to {out_dir} in {time.time() - t0:.0f}s", flush=True)


class Pool_:
    """Read access to a pool (numpy; used by the Dataset and the evaluation)."""

    def __init__(self, d: str):
        self.dir = d
        m = np.load(os.path.join(d, "meta.npz"))
        self.track_id = m["track_id"].astype(int)
        self.cam = m["cam"]
        self.car_ok = m["car_ok"]
        self.led_xy = m["led_xy"]
        self.led_px = m["led_px"]
        self.led_h_m = float(m["led_h_m"]) if "led_h_m" in m.files else S.LED_HEIGHT_LEGACY_POOL_M   # height the pool's LED was drawn at
        self.off = np.load(os.path.join(d, "img_off.npy"))
        self.seg = np.load(os.path.join(d, "seg.npy"), mmap_mode="r")
        self._bin = None

    def __len__(self):
        return len(self.track_id)

    def image(self, i):
        if self._bin is None:
            self._bin = np.memmap(os.path.join(self.dir, "img.bin"), np.uint8, "r")
        return cv2.imdecode(np.asarray(self._bin[self.off[i]:self.off[i + 1]]), cv2.IMREAD_COLOR)

    def camera(self, i) -> Camera:
        return vec_to_cam(self.cam[i])

    def xy(self, i):
        c = self.camera(i)
        u, v, inside = S.Letterbox(c.width, c.height).label_grid_ref()
        xy = S.floor_points(c, u, v).astype(np.float32)
        xy[np.asarray(self.seg[i]) == 0] = np.nan
        return xy


try:
    import torch
    from torch.utils.data import Dataset

    class TorchPool(Dataset):
        """Items: image (3, NET, NET) float in [0, 1] (BGR order kept), seg (LBL, LBL) long, xy_norm
        (2, LBL, LBL) float (NaN = no label), track id, car target (normalised xy, valid flag),
        camera vector, LED pixel."""

        def __init__(self, d: str, tracks: tuple | None = None):
            self.p = Pool_(d)
            idx = np.arange(len(self.p))
            if tracks is not None:
                keep = [T.TRACK_NAMES.index(t) for t in tracks]
                idx = idx[np.isin(self.p.track_id, keep)]
            self.idx = idx

        def __len__(self):
            return len(self.idx)

        def __getitem__(self, k):
            i = int(self.idx[k])
            p = self.p
            img = p.image(i)
            t = int(p.track_id[i])
            L = T.get(T.TRACK_NAMES[t])
            xy = L.norm(p.xy(i))
            car = L.norm(p.led_xy[i]) if p.car_ok[i] else np.zeros(2, np.float32)
            return dict(image=torch.from_numpy(img).permute(2, 0, 1).float() / 255.0,
                        seg=torch.from_numpy(np.asarray(p.seg[i]).astype(np.int64)),
                        xy=torch.from_numpy(np.ascontiguousarray(xy.transpose(2, 0, 1))),
                        track=t, car=torch.from_numpy(np.asarray(car, np.float32)), car_ok=bool(p.car_ok[i]),
                        cam=torch.from_numpy(p.cam[i].astype(np.float32)), idx=i)
except ImportError:  # pragma: no cover
    pass


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--procs", type=int, default=7)
    ap.add_argument("--car-p", type=float, default=0.5)
    ap.add_argument("--track", default=None)
    a = ap.parse_args()
    generate_pool(a.out, a.seed, a.n, a.procs, a.car_p, a.track)
