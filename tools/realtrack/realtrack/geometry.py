"""Camera geometry: pinhole camera over a planar floor.

Conventions (used everywhere in realtrack):
- World frame: metres, right-handed, z UP, floor = plane z = 0, fixed to the track (see
  trackmodel.py for where its origin sits). A top-down plot with x to the right and y up is a
  true (non-mirrored) view from above, so a positive heading rotation is counter-clockwise.
- Camera: X_cam = R @ X_world + t; image p = K @ X_cam / z_cam; x right, y DOWN in the image.
- K has square pixels and zero skew; by default the principal point is the image centre and only
  the focal length f (pixels) is estimated. Lens distortion is assumed corrected by the phone
  (checked by the straight-edge test in calibrate.validate()).
- OPTIONAL (off by default, k1 = k2 = 0, principal point as given): radial lens distortion on the
  normalised coordinates, x_d = x_n (1 + k1 r^2 + k2 r^4) with r^2 = x_n^2 + y_n^2 and
  x_n = X_cam / Z_cam; pixel = f x_d + c. k1, k2 do not depend on the image size, so
  Camera.scaled() keeps them. `project` applies the distortion and `rays` / `backproject` invert
  it (Newton), so everything built on them (calibration residuals, LED positions) follows. The
  floor homography `H_floor` and everything that uses it (ECC, selfcal) is the PINHOLE
  (undistorted) camera: use `undistort_px` first for a pixel from a distorted image.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

# Height of the car's tracked LED above the floor, metres. The one place this number lives in
# realtrack: every default (pipeline.Config.h_led, detect.search_mask, accuracy.*, the CLI
# --h-led flags, the sysid report) reads it. The viewing ray through the LED pixel is intersected
# with the plane z = H_LED_M, so the number moves the projected car away from / toward the camera.
# MEASURED by the user 2026-11-09 with a ruler: 9 cm (NOT yet confirmed whether the ruler reading is
# the LED's centre, which is the tracked point, or its top; to be confirmed). The value assumed
# before that, with no measurement, was 0.12 m (H_LED_ASSUMED_BEFORE_MEASUREMENT_M).
H_LED_M = 0.09
H_LED_ASSUMED_BEFORE_MEASUREMENT_M = 0.12   # kept only to read metrics.json written before 2026-11-09 (no h_led_m key) and as a sysid sensitivity height
H_LED_ALT_M = (round(H_LED_M - 0.03, 3), round(H_LED_M + 0.03, 3))   # sysid repeats every fit at these heights (+-3 cm: 0.06, 0.12 = the old assumed value)


def K_matrix(f: float, cx: float, cy: float) -> np.ndarray:
    return np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])


@dataclass
class Camera:
    f: float
    cx: float
    cy: float
    R: np.ndarray  # 3x3 world->camera rotation
    t: np.ndarray  # (3,) world->camera translation
    width: int = 0
    height: int = 0
    extra: dict = field(default_factory=dict)
    k1: float = 0.0   # radial distortion coefficients (normalised coordinates), 0 = none
    k2: float = 0.0

    @property
    def has_distortion(self) -> bool:
        return bool(self.k1 or self.k2)

    def pinhole(self) -> "Camera":
        """The same camera without distortion (k1 = k2 = 0)."""
        return Camera(self.f, self.cx, self.cy, self.R.copy(), self.t.copy(), self.width, self.height,
                      dict(self.extra))

    def _distort(self, xn: np.ndarray, yn: np.ndarray):
        """Ideal normalised coordinates -> distorted normalised coordinates."""
        if not self.has_distortion:
            return xn, yn
        r2 = xn * xn + yn * yn
        g = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
        return xn * g, yn * g

    def _undistort(self, xd: np.ndarray, yd: np.ndarray, iters: int = 30):
        """Distorted normalised coordinates -> ideal ones: solve r (1 + k1 r^2 + k2 r^4) = r_d for
        r by Newton's method (starts at r_d; monotonic for the small k of a phone lens)."""
        if not self.has_distortion:
            return xd, yd
        rd = np.hypot(xd, yd)
        r = rd.copy()
        for _ in range(iters):
            g = r + self.k1 * r ** 3 + self.k2 * r ** 5 - rd
            dg = 1.0 + 3.0 * self.k1 * r ** 2 + 5.0 * self.k2 * r ** 4
            step = g / np.where(np.abs(dg) < 1e-6, 1e-6, dg)
            r = np.maximum(r - step, 0.0)
            if np.max(np.abs(step)) < 1e-13:
                break
        with np.errstate(divide="ignore", invalid="ignore"):
            k = np.where(rd > 0, r / rd, 1.0)
        return xd * k, yd * k

    def undistort_px(self, px: np.ndarray) -> np.ndarray:
        """Pixels of the (distorted) image -> pixels of the ideal pinhole image (same K)."""
        px = np.atleast_2d(np.asarray(px, float))
        xn, yn = self._undistort((px[:, 0] - self.cx) / self.f, (px[:, 1] - self.cy) / self.f)
        return np.column_stack([self.f * xn + self.cx, self.f * yn + self.cy])

    @property
    def K(self) -> np.ndarray:
        return K_matrix(self.f, self.cx, self.cy)

    @property
    def center(self) -> np.ndarray:
        """Camera centre in world coordinates."""
        return -self.R.T @ self.t

    @property
    def height_above_floor(self) -> float:
        return float(self.center[2])

    def H_floor(self, z: float = 0.0) -> np.ndarray:
        """Homography world (x, y, 1) on the plane z = const -> image (homogeneous)."""
        r1, r2, r3 = self.R[:, 0], self.R[:, 1], self.R[:, 2]
        return self.K @ np.column_stack([r1, r2, self.t + z * r3])

    def project(self, X: np.ndarray) -> np.ndarray:
        """World points (N,3) or (N,2) (z=0) -> image pixels (N,2). Points behind the camera
        come back as NaN."""
        X = np.atleast_2d(np.asarray(X, float))
        if X.shape[1] == 2:
            X = np.column_stack([X, np.zeros(len(X))])
        Xc = X @ self.R.T + self.t
        z = Xc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            xd, yd = self._distort(Xc[:, 0] / z, Xc[:, 1] / z)
            u = self.f * xd + self.cx
            v = self.f * yd + self.cy
        bad = z <= 1e-9
        u[bad] = np.nan
        v[bad] = np.nan
        return np.column_stack([u, v])

    def rays(self, px: np.ndarray) -> np.ndarray:
        """Image pixels (N,2) -> unit ray directions in world coordinates (N,3)."""
        px = np.atleast_2d(np.asarray(px, float))
        xn, yn = self._undistort((px[:, 0] - self.cx) / self.f, (px[:, 1] - self.cy) / self.f)
        d_cam = np.column_stack([xn, yn, np.ones(len(px))])
        d = d_cam @ self.R  # == (R.T @ d_cam.T).T
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def backproject(self, px: np.ndarray, z: float = 0.0) -> np.ndarray:
        """Image pixels (N,2) -> world (x, y) where the viewing ray meets the plane z = const.
        Rays that never reach the plane (pointing above the horizon) return NaN."""
        C = self.center
        d = self.rays(px)
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = (z - C[2]) / d[:, 2]
        lam[lam <= 0] = np.nan
        return C[None, :2] + lam[:, None] * d[:, :2]

    # -- (de)serialisation ------------------------------------------------------------
    def to_dict(self) -> dict:
        rvec, _ = cv2.Rodrigues(self.R)
        d = dict(f=float(self.f), cx=float(self.cx), cy=float(self.cy),
                 rvec=[float(v) for v in rvec.ravel()], tvec=[float(v) for v in self.t],
                 width=int(self.width), height=int(self.height),
                 center_world=[float(v) for v in self.center],
                 height_above_floor_m=self.height_above_floor)
        if self.has_distortion:  # absent = no distortion, so calibrations without it are unchanged
            d.update(k1=float(self.k1), k2=float(self.k2))
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Camera":
        R, _ = cv2.Rodrigues(np.asarray(d["rvec"], float).reshape(3, 1))
        return cls(float(d["f"]), float(d["cx"]), float(d["cy"]), R, np.asarray(d["tvec"], float),
                   int(d.get("width", 0)), int(d.get("height", 0)),
                   k1=float(d.get("k1") or 0.0), k2=float(d.get("k2") or 0.0))

    def scaled(self, s: float) -> "Camera":
        """Same camera for an image resized by factor s (e.g. 1920 -> 3840 is s = 2)."""
        return Camera(self.f * s, self.cx * s, self.cy * s, self.R.copy(), self.t.copy(),
                      int(round(self.width * s)), int(round(self.height * s)), k1=self.k1, k2=self.k2)

    def params(self) -> np.ndarray:
        rvec, _ = cv2.Rodrigues(self.R)
        return np.concatenate([[self.f], rvec.ravel(), self.t])

    @classmethod
    def from_params(cls, p: np.ndarray, cx: float, cy: float, width: int = 0, height: int = 0,
                    k1: float = 0.0, k2: float = 0.0):
        R, _ = cv2.Rodrigues(np.asarray(p[1:4], float).reshape(3, 1))
        return cls(float(p[0]), cx, cy, R, np.asarray(p[4:7], float), width, height, k1=float(k1), k2=float(k2))


def led_parallax_shift(cam: Camera, xy_floor: np.ndarray, h: float) -> np.ndarray:
    """Horizontal error (metres, per point) made by intersecting the LED ray with the floor
    instead of the plane z = h: |X_floor - X_h| = |X_floor - C_xy| * h / C_z."""
    C = cam.center
    return np.linalg.norm(np.atleast_2d(xy_floor) - C[None, :2], axis=1) * h / C[2]


# --------------------------------------------------------------------------------------
# Homography helpers
# --------------------------------------------------------------------------------------


def line_through(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.cross(np.r_[p, 1.0], np.r_[q, 1.0])


def intersect(l1: np.ndarray, l2: np.ndarray) -> np.ndarray:
    x = np.cross(l1, l2)
    return x[:2] / x[2]


def fit_line_tls(pts: np.ndarray) -> np.ndarray:
    """Total-least-squares line through 2D points, as homogeneous (a, b, c), a^2 + b^2 = 1."""
    pts = np.asarray(pts, float)
    m = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - m)
    n = vt[1]  # normal = direction of least variance
    return np.array([n[0], n[1], -n @ m])


def homography_dlt(world_xy: np.ndarray, img_xy: np.ndarray) -> np.ndarray:
    """World plane (N,2) -> image (N,2) homography, N >= 4 (normalised DLT via OpenCV)."""
    H, _ = cv2.findHomography(np.asarray(world_xy, np.float64), np.asarray(img_xy, np.float64), 0)
    if H is None:
        raise ValueError("degenerate point set for a homography")
    return H


def apply_h(H: np.ndarray, xy: np.ndarray) -> np.ndarray:
    xy = np.atleast_2d(np.asarray(xy, float))
    p = np.column_stack([xy, np.ones(len(xy))]) @ H.T
    return p[:, :2] / p[:, 2:3]


def focal_from_homography(H: np.ndarray, cx: float, cy: float) -> tuple[float | None, dict]:
    """Focal length (px) implied by a floor homography for a camera with square pixels and a
    known principal point (Zhang's two constraints: r1 . r2 = 0 and |r1| = |r2|). Returns the
    least-squares combination and both individual estimates (their spread is a sanity check)."""
    T = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]])
    h = T @ H
    h = h / np.linalg.norm(h[:, 0])
    (h11, h12, _), (h21, h22, _), (h31, h32, _) = h
    # Unknown w = 1/f^2: equations a_i * w + b_i = 0
    a1, b1 = h11 * h12 + h21 * h22, h31 * h32                      # orthogonality
    a2, b2 = (h11**2 + h21**2) - (h12**2 + h22**2), h31**2 - h32**2  # equal norm
    est = {}
    for name, a, b in (("orthogonality", a1, b1), ("equal_norm", a2, b2)):
        w = -b / a if abs(a) > 1e-12 else np.nan
        est[name] = float(1 / np.sqrt(w)) if w > 0 else None
    A = np.array([a1, a2])
    B = np.array([b1, b2])
    w = -float(A @ B) / float(A @ A) if A @ A > 0 else np.nan
    f = float(1 / np.sqrt(w)) if w > 0 else None
    return f, est


def camera_from_homography(H: np.ndarray, f: float, cx: float, cy: float, width=0, height=0) -> Camera:
    """Decompose a world-plane->image homography into a Camera, given f. Chooses the sign so
    the plane lies in front of the camera; the caller checks that the camera ends up ABOVE the
    floor (a mirrored labelling of the world puts it below)."""
    Kinv = np.linalg.inv(K_matrix(f, cx, cy))
    M = Kinv @ H
    lam = 2.0 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    M = M * lam
    if M[2, 2] < 0:  # t_z must be positive (world origin in front of the camera)
        M = -M
    r1, r2, t = M[:, 0], M[:, 1], M[:, 2]
    R = np.column_stack([r1, r2, np.cross(r1, r2)])
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = U @ np.diag([1, 1, -1]) @ Vt
    return Camera(float(f), float(cx), float(cy), R, t, width, height)
