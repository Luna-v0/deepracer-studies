"""The design as a top-down raster template, direct image registration of a frame to it (ECC,
homography), and the warp of frames into the template frame ("the recreated track").

Template coordinates: a north-up top view of the design frame (x right, y up) at `res` metres per
pixel; template pixel (u, v) <-> floor (x, y) = (x0 + u*res, y1 - v*res).
"""
from __future__ import annotations

import cv2
import numpy as np

from . import features as feat
from .geometry import Camera, camera_from_homography, focal_from_homography
from .trackmodel import TrackSpec, quarter_point


class Template:
    def __init__(self, spec: TrackSpec, res: float = 0.004, extent=(-2.35, 1.45, -0.45, 2.35)):
        self.spec = spec
        self.res = res
        self.x0, self.x1, self.y0, self.y1 = extent
        self.W = int(round((self.x1 - self.x0) / res))
        self.H = int(round((self.y1 - self.y0) / res))
        # floor (m) -> template px
        self.T = np.array([[1 / res, 0, -self.x0 / res], [0, -1 / res, self.y1 / res], [0, 0, 1.0]])
        self.Tinv = np.linalg.inv(self.T)

    def to_px(self, xy: np.ndarray) -> np.ndarray:
        xy = np.atleast_2d(xy)
        return np.column_stack([(xy[:, 0] - self.x0) / self.res, (self.y1 - xy[:, 1]) / self.res])

    def _band(self, d0: float, d1: float, s0=None, s1=0.0, n=600) -> np.ndarray:
        sp = self.spec
        s0 = sp.s_min if s0 is None else s0
        s = np.linspace(s0, s1, n)
        poly = np.vstack([quarter_point(s, sp.R, d0, sp.straight), quarter_point(s[::-1], sp.R, d1, sp.straight)])
        return self.to_px(poly)

    def render(self, mirror: bool = True) -> dict:
        """Masks of the design: asphalt, white lines, dashes (+ the colour preview). With
        `mirror`, the U-bend continues past the apex (the mirrored quarter), for display."""
        sp = self.spec
        masks = {k: np.zeros((self.H, self.W), np.uint8) for k in ("asphalt", "white", "dash")}
        s_hi = 0.6 if mirror else 0.0

        def band(mask, d0, d1, s0=None, s1=0.0):
            cv2.fillPoly(mask, [self._band(d0, d1, s0, s1).round().astype(np.int32)], 255, cv2.LINE_AA)

        band(masks["asphalt"], -sp.road / 2, sp.road / 2, s1=s_hi)
        for side in (-1, 1):
            band(masks["white"], side * sp.road / 2, side * (sp.road / 2 + sp.line_width), s1=s_hi)
        p = sp.dash_period()
        dash = p * sp.dash_nominal / (sp.dash_nominal + sp.gap_nominal)
        for c in sp.dash_centres_s():
            band(masks["dash"], -sp.dash_width / 2, sp.dash_width / 2, c - dash / 2, c + dash / 2)
        if mirror:
            for c in -sp.dash_centres_s()[:2]:
                band(masks["dash"], -sp.dash_width / 2, sp.dash_width / 2, c - dash / 2, c + dash / 2)
        rgb = np.zeros((self.H, self.W, 3), np.uint8)
        rgb[:] = (92, 138, 92)
        rgb[masks["asphalt"] > 0] = (51, 43, 41)[::-1]
        rgb[masks["white"] > 0] = (235, 235, 235)
        rgb[masks["dash"] > 0] = (26, 166, 242)
        masks["bgr"] = rgb
        return masks

    def appearance(self, masks: dict) -> np.ndarray:
        """The single-channel image ECC aligns: lines bright, dashes mid, asphalt dark."""
        img = np.full((self.H, self.W), 0.45, np.float32)
        img[masks["asphalt"] > 0] = 0.1
        img[masks["dash"] > 0] = 0.7
        img[masks["white"] > 0] = 1.0
        return img


def frame_appearance(img_bgr: np.ndarray) -> np.ndarray:
    """The same appearance coding from a camera image (no geometry): white ridges 1, yellow 0.7,
    road 0.1, rest 0.45."""
    road = feat.road_mask(img_bgr)
    white = feat.white_ridges(img_bgr)
    yel = feat.yellow_mask(img_bgr)
    out = np.full(img_bgr.shape[:2], 0.45, np.float32)
    out[road > 0] = 0.1
    cnts, _ = cv2.findContours(road, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = road.copy()
    cv2.drawContours(filled, cnts, -1, 255, -1)
    out[(yel > 0) & (filled > 0)] = 0.7
    near = cv2.dilate(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    out[(white > 0) & (near > 0)] = 1.0
    return out


def img2floor(cam: Camera) -> np.ndarray:
    H = np.linalg.inv(cam.H_floor(0.0))
    return H / H[2, 2]


def ecc_refine(img_bgr: np.ndarray, cam: Camera, tpl: Template, masks: dict | None = None,
               levels: int = 3, iters: int = 120) -> dict:
    """Refine the image->floor homography by maximising the enhanced correlation coefficient
    between the template appearance and the frame appearance warped into the template frame
    (coarse-to-fine). Only the tile's neighbourhood is used (a mask), so walls/desk are ignored."""
    masks = masks or tpl.render(mirror=False)
    if img_bgr.shape[1] != cam.width:
        cam = cam.scaled(img_bgr.shape[1] / cam.width)
    A_t = tpl.appearance(masks)
    A_f = frame_appearance(img_bgr)
    M0 = tpl.T @ img2floor(cam)                      # frame px -> template px
    roi = cv2.dilate(((masks["asphalt"] > 0) | (masks["white"] > 0)).astype(np.uint8) * 255,
                     cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61)))
    warped = cv2.warpPerspective(A_f, M0, (tpl.W, tpl.H), flags=cv2.INTER_LINEAR, borderValue=0.45)
    valid = cv2.warpPerspective(np.ones(A_f.shape, np.uint8) * 255, M0, (tpl.W, tpl.H), flags=cv2.INTER_NEAREST)
    mask = ((roi > 0) & (valid > 0)).astype(np.uint8)
    W = np.eye(3, dtype=np.float32)
    rho = None
    # coarse-to-fine: estimate at reduced resolution then rescale the homography
    for lev in range(levels - 1, -1, -1):
        s = 0.5 ** lev
        size = (max(16, int(tpl.W * s)), max(16, int(tpl.H * s)))
        t_l = cv2.resize(A_t, size, interpolation=cv2.INTER_AREA)
        w_l = cv2.resize(warped, size, interpolation=cv2.INTER_AREA)
        m_l = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        S = np.diag([s, s, 1.0]).astype(np.float32)
        W_l = (S @ W @ np.linalg.inv(S)).astype(np.float32)
        try:
            rho, W_l = cv2.findTransformECC(t_l, w_l, W_l, cv2.MOTION_HOMOGRAPHY,
                                            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-6),
                                            m_l, 5)
        except cv2.error as ex:
            return dict(ok=False, error=str(ex).splitlines()[-1] if str(ex) else "ECC failed", rho=None)
        W = (np.linalg.inv(S) @ W_l @ S).astype(np.float32)
    M = np.linalg.inv(W.astype(np.float64)) @ M0     # refined frame -> template
    Hf = tpl.Tinv @ M                                # refined image -> floor
    Hf /= Hf[2, 2]
    # camera from the refined homography (focal length re-estimated; fall back to the model's f)
    Hfi = np.linalg.inv(Hf)
    f, fest = focal_from_homography(Hfi, cam.cx, cam.cy)
    f_used = f if (f and 0.5 * cam.f < f < 2 * cam.f) else cam.f
    cam_e = camera_from_homography(Hfi, f_used, cam.cx, cam.cy, cam.width, cam.height)
    # rho before refinement, for reference
    rho0 = _ecc_value(A_t, warped, mask)
    return dict(ok=True, rho=float(rho), rho_initial=rho0, H_img2floor=Hf, camera=cam_e,
                f_from_H=f, f_estimates=fest, correction=W)


def _ecc_value(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    m = mask > 0
    x = a[m] - a[m].mean()
    y = b[m] - b[m].mean()
    return float((x * y).sum() / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))


def warp_to_template(img_bgr: np.ndarray, cam: Camera, tpl: Template) -> np.ndarray:
    if img_bgr.shape[1] != cam.width:
        cam = cam.scaled(img_bgr.shape[1] / cam.width)
    M = tpl.T @ img2floor(cam)
    return cv2.warpPerspective(img_bgr, M, (tpl.W, tpl.H), flags=cv2.INTER_LINEAR, borderValue=(40, 40, 40))


def design_outline(tpl: Template, img: np.ndarray, color=(255, 255, 0), thick: int = 1, mirror=True) -> np.ndarray:
    """Draw the design's white-line edges and dash outlines on a template-frame image."""
    sp = tpl.spec
    s = np.linspace(sp.s_min, 0.6 if mirror else 0.0, 800)
    for d in (sp.road / 2, sp.road / 2 + sp.line_width, -sp.road / 2, -sp.road / 2 - sp.line_width):
        P = tpl.to_px(quarter_point(s, sp.R, d, sp.straight))
        cv2.polylines(img, [P.round().astype(np.int32)], False, color, thick, cv2.LINE_AA)
    return img
