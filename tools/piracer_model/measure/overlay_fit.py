"""Draw the fitted wheel rims + deck landmarks on the photos (1/4 res) to check the car fit by eye."""
import os, sys
import cv2, numpy as np, yaml
from common import SCRATCH, intrinsics, load_photo, deck_triangles, render_mask
from fit_car import wheel_rims, wheel_hub, project_car, WHEELS, W_IMG, H_IMG

fit = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "out", "fit.yaml")))
prm = {k: v["value"] for k, v in fit["params"].items()}; K = intrinsics(W_IMG, H_IMG, fit["f_px"])
tris = deck_triangles()
for s in sys.argv[1:] or fit["poses"]:
    pose = np.array(fit["poses"][s]["rvec"] + fit["poses"][s]["tvec"]); img = load_photo(s, 4)
    m = render_mask(tris, pose[:3], pose[3:], K, (H_IMG, W_IMG), 4)
    e = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0; img[e] = (0, 255, 0)
    for w in WHEELS:
        pts = project_car(wheel_rims(w, prm), pose, prm, K) / 4
        for i in range(2):
            ring = pts[i * 90:(i + 1) * 90].astype(np.int32)
            cv2.polylines(img, [ring], True, (0, 200, 255) if i == 0 else (255, 120, 0), 2)
        h = project_car(wheel_hub(w, prm)[None], pose, prm, K)[0] / 4
        cv2.circle(img, tuple(h.astype(int)), 6, (0, 0, 255), 2); cv2.putText(img, w, tuple(h.astype(int) + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    # ground-plane grid (car frame, 20 mm) for sanity
    for gx in range(-60, 241, 20):
        p = project_car(np.array([[gx, -120, 0], [gx, 120, 0]], float), pose, prm, K) / 4
        cv2.line(img, tuple(p[0].astype(int)), tuple(p[1].astype(int)), (120, 120, 120), 1)
    for gy in range(-120, 121, 20):
        p = project_car(np.array([[-60, gy, 0], [240, gy, 0]], float), pose, prm, K) / 4
        cv2.line(img, tuple(p[0].astype(int)), tuple(p[1].astype(int)), (120, 120, 120), 1)
    cv2.imwrite(os.path.join(SCRATCH, f"overlay_fit_{s}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85]); print("wrote", s)
