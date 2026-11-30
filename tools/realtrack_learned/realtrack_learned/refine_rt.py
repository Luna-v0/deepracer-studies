"""Learned camera as the SEED of realtrack's own least squares (run in realtrack's venv: it needs
opencv-contrib for realtrack.features). For every real background: realtrack's feature detector
(white-line skeleton + yellow dash centroids), then calibrate.refine started from the learned camera,
then the same error measure against realtrack's stored (oracle) camera.

Caveat: the oracle is realtrack's refine on these same features, so a refine that converges lands
on the oracle by construction; what this measures is whether the learned camera is inside the
basin of convergence, i.e. whether it can replace the hand seeding / the dash-sequence search.

    ../realtrack/.venv/bin/python -m realtrack_learned.refine_rt DIR/real_cameras.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from . import _paths  # noqa: F401
from . import metrics as MT
from . import realdata as R
from realtrack import calibrate, features
from realtrack.geometry import Camera
from realtrack.trackmodel import TrackSpec
from .tracks import _quarter_eval


def main():
    path = sys.argv[1]
    d = json.load(open(path))
    spec = TrackSpec()
    P = _quarter_eval(spec)
    rows = []
    for c in R.load_cases():
        if c.stem not in d["cameras"]:
            rows.append(dict(stem=c.stem, refined=False))
            continue
        cam0 = Camera.from_dict(d["cameras"][c.stem])
        bg = c.image()
        F = features.extract(bg)
        # one-stage: realtrack's refine as it is (lines + nearest-dash assignment)
        cam1, _, _ = calibrate.refine(cam0, spec.R, spec, F.border_px, F.dash_centroids)
        # coarse-to-fine: the same refine with a wide robust scale (30 px) first, then realtrack's 3 px
        # (a lines-only first stage was tried on B_main's seeds and did not help)
        camL, _, _ = calibrate.refine(cam0, spec.R, spec, F.border_px, F.dash_centroids, f_scale_px=30.0)
        cam2, _, _ = calibrate.refine(camL, spec.R, spec, F.border_px, F.dash_centroids)
        e0 = MT.err248(cam0, c.cam_gt, P)
        row = dict(stem=c.stem, refined=True, seed_px=e0["med"])
        for tag, cam in (("1stage", cam1), ("2stage", cam2)):
            st = calibrate.residual_stats(cam, spec.R, spec, F)
            e = MT.err248(cam, c.cam_gt, P)
            row.update({f"{tag}_px": e["med"], f"{tag}_ground_cm": e["ground_cm"], f"{tag}_border_median_px": st["border_median_px"],
                        f"{tag}_dash_median_px": st["dash_median_px"], f"{tag}_good_fit": bool(calibrate._fits_well(st))})
        row["refined_px"], row["refined_ground_cm"] = row["1stage_px"], row["1stage_ground_cm"]
        rows.append(row)
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rows[-1].items() if not k.endswith('median_px')}, flush=True)
    out = os.path.join(os.path.dirname(path), "real_refined_rt.json")
    json.dump(rows, open(out, "w"), indent=1, default=float)
    for tag in ("1stage", "2stage"):
        v = np.array([r[f"{tag}_px"] for r in rows if r.get("refined")], float)
        g = np.array([r[f"{tag}_good_fit"] for r in rows if r.get("refined")], bool)
        print(f"{tag}: n {len(v)}, median {np.median(v):.2f} px, < 5 px {int((v < 5).sum())}, < 10 px {int((v < 10).sum())}, "
              f"realtrack 'good' fit {int(g.sum())}, good fit and > 10 px {int((g & (v > 10)).sum())}")


if __name__ == "__main__":
    main()
