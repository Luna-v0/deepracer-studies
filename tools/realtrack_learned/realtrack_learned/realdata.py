"""The real test set: realtrack's 41 car-free background images of the lab quarter tile with
realtrack's own camera for each (the ORACLE: hand-seeded, fitted by realtrack to its own detected
features; not independent truth), grouped into the distinct camera placements, plus the per-image
results of the geometric dash-sequence registration (2026-11-09 experiment), same error measure.

Pixels only: the PNG backgrounds are per-pixel medians written by realtrack; nothing is copied out of
their folders (derived images go to the scratch directory)."""
from __future__ import annotations

import glob
import json
import os

import cv2
import numpy as np

from . import _paths
from realtrack.geometry import Camera

RT = str(_paths.REALTRACK_DIR)


def all_stems():
    return sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(f"{RT}/runs/*/*/background.png"))


class RealCase:
    def __init__(self, stem: str):
        self.stem = stem
        rd = glob.glob(f"{RT}/runs/*/{stem}")[0]
        met = json.load(open(f"{rd}/metrics.json"))
        cal = met.get("calibration") or {}
        self.status = met.get("status")
        self.gt_mode = cal.get("mode", "")
        self.quality = cal.get("quality")
        cj = f"{RT}/calib/p{stem}.json"
        self.cam_gt, self.gt_source = None, None
        if os.path.exists(cj):
            self.cam_gt = Camera.from_dict(json.load(open(cj))["camera"])
            self.gt_source = "calib"
        elif cal.get("camera"):
            self.cam_gt = Camera.from_dict(cal["camera"])
            self.gt_source = "metrics"
        self._rd = rd

    @property
    def gt_ok(self):
        return self.cam_gt is not None and self.status == "ok"

    @property
    def gt_reused(self):
        return "unrefined" in self.gt_mode or "forced" in self.gt_mode

    def image(self):
        """Background resized to the oracle camera's size (1920 on the long side)."""
        bg = cv2.imread(f"{self._rd}/background.png")
        W, H = self.cam_gt.width, self.cam_gt.height
        if bg.shape[1] != W:
            bg = cv2.resize(bg, (W, H), interpolation=cv2.INTER_AREA)
        return bg


def load_cases():
    return [c for c in (RealCase(s) for s in all_stems()) if c.gt_ok]


def placements(cases, d_c=0.15, d_f=0.10):
    """Cluster the oracle cameras into distinct placements (centre within 15 cm, focal length within
    10 %, same image width), the rule of the dash-sequence experiment (placements.py). Returns
    {stem: placement label}."""
    cl = []
    for c in cases:
        C, f = c.cam_gt.center, c.cam_gt.f
        for k in cl:
            if np.linalg.norm(k["C"] - C) < d_c and abs(k["f"] - f) / f < d_f and k["w"] == c.cam_gt.width:
                k["m"].append(c.stem)
                break
        else:
            cl.append(dict(C=C, f=f, w=c.cam_gt.width, m=[c.stem]))
    out = {}
    for i, k in enumerate(cl):
        for s in k["m"]:
            out[s] = f"P{i + 1}"
    return out


def dash_results(path=None):
    """{(stem, detector): record} from results_all_strict.jsonl (tag all_strict)."""
    path = path or _paths.DASH_SEQ_RESULTS
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path):
        r = json.loads(line)
        if r.get("tag", "all_strict") != "all_strict":
            continue
        out[(r["stem"], r["detector"])] = r
    return out
