#!/usr/bin/env python
"""Independent check of the Genesis body masks: cast rays with trimesh (CPU, no Genesis) from the lens through the same lens
model and compare 'ray hits the body STL' with the mask PNG pixel.  Random pixels + pixels in a 3 px band around the mask edge.

    PYTHONDONTWRITEBYTECODE=1 /home/lunav0/.SecretProjects/deepracer-genesis/.venv/bin/python validate_mask.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lens as L  # noqa: E402

M = json.loads((HERE / "metrics_astra.json").read_text())
cam = np.array(M["camera_mm"], float)
pitch = M["pitch_deg"]
rng = np.random.default_rng(0)
report = []
for cid in ("opus_H1", "fable_H1", "styled_v1", "opus_C2", "astra_C3"):
    stl = M["concepts"][cid]["stl"]
    mesh = trimesh.load(stl)
    for lname in ("pin120x80", "fish120x80"):
        lens = L.LENSES[lname]
        mask = cv2.imread(str(HERE / "renders" / lname / f"{cid}_straight_mask.png"), cv2.IMREAD_GRAYSCALE) > 127
        edge = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) - cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8))
        ys, xs = np.nonzero(edge)
        pick = rng.choice(len(ys), size=min(600, len(ys)), replace=False) if len(ys) else np.array([], int)
        ru = rng.uniform(0, L.W, 900); rv = rng.uniform(0, L.H, 900)
        u = np.concatenate([ru, xs[pick] + 0.5]); v = np.concatenate([rv, ys[pick] + 0.5])
        X, Y, Z = lens.rays(u, v)
        dx, dy, dz = L.cam_to_vehicle(X, Y, Z, pitch)
        d = np.stack([dx, dy, dz], 1)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        origins = np.tile(cam, (len(d), 1))
        # the hit test: any triangle on the ray ahead of the lens
        idx = mesh.ray.intersects_first(origins, d)
        hit = idx >= 0
        m = mask[np.clip(v.astype(int), 0, L.H - 1), np.clip(u.astype(int), 0, L.W - 1)]
        agree = (hit == m)
        n_rand = len(ru)
        res = dict(concept=cid, lens=lname, rays=len(u), agree_pct_all=100.0 * agree.mean(),
                   agree_pct_random=100.0 * agree[:n_rand].mean(), agree_pct_edge_band=100.0 * agree[n_rand:].mean() if len(u) > n_rand else None,
                   mask_pct=100.0 * mask.mean(), hits_random=int(hit[:n_rand].sum()), mismatch_random=int((~agree[:n_rand]).sum()))
        report.append(res)
        print(res, flush=True)
(HERE / "validate_mask.json").write_text(json.dumps(report, indent=1))
