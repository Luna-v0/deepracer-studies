"""Lens models for the PiRacer camera-view test (no Genesis here, numpy only).

Camera frame used everywhere: x right, y down, z forward (along the optical axis).
Output images are 640 x 480 (4:3, the size the car's camera node delivers before the
cv2.INTER_AREA resize to the policy's 160 x 120).

Every model has two directions:
    rays(u, v)        output pixel (float, pixel centres at i + 0.5) -> direction (X, Y, Z), Z > 0
    project(X, Y, Z)  direction -> output pixel (u, v) and a validity flag

Models (all centred principal point, no tangential or higher distortion):
    pin120x80   the designers' keep-out pyramid as an image: horizontal +-60 deg and vertical +-40 deg
                at the image edge MIDPOINTS, rectilinear (straight lines stay straight). The 120:80
                angle ratio is not 4:3, so the pixels are anamorphic (fx = 320/tan60, fy = 240/tan40);
                this is the exact shape the bodies were checked against, nothing more.
    fish120x80  equidistant ("f-theta") fisheye with the same +-60 / +-40 deg at the edge midpoints
                (angle from the axis grows linearly with the distance from the image centre, scaled
                separately along x and y). The corners then sit at 72 deg off axis. ASSUMPTION: the real
                lens is not identified, so this is only "a wide lens stretches things toward the corners".
    cm2_62x49   rectilinear, square pixels, horizontal 62.2 deg (the Raspberry Pi Camera Module 2 /
                IMX219 stock lens; vertical comes out at 48.4 deg, the datasheet says 48.8). The
                upstream car software supports Module 2 and Module 3 only and the model's camera PCB is a
                Module 2, so this is the most probable real lens. ASSUMPTION: the fitted module is not
                recorded anywhere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

W, H = 640, 480


@dataclass(frozen=True)
class Lens:
    name: str
    label: str
    kind: str           # "rect" (rectilinear) or "equi" (equidistant, anamorphic)
    fx: float = 0.0     # rect: pixels per unit tan
    fy: float = 0.0
    ax: float = 0.0     # equi: half-angle (rad) at the left/right edge midpoints
    ay: float = 0.0     # equi: half-angle (rad) at the top/bottom edge midpoints
    source: str = "wide"    # which Genesis source render covers the lens ("wide" or "narrow")

    # ------------------------------------------------------------------ pixel -> ray
    def rays(self, u: np.ndarray, v: np.ndarray):
        """Pixel (u, v) -> direction (X, Y, Z) with Z = 1 (rect) or unit length (equi)."""
        x = (u - W / 2) / (W / 2)      # -1..1 along the width
        y = (v - H / 2) / (H / 2)
        if self.kind == "rect":
            return (u - W / 2) / self.fx, (v - H / 2) / self.fy, np.ones_like(u)
        a, b = x * self.ax, y * self.ay
        th = np.hypot(a, b)
        s = np.where(th > 1e-12, np.sin(th) / np.maximum(th, 1e-12), 1.0)
        return a * s, b * s, np.cos(th)

    # ------------------------------------------------------------------ ray -> pixel
    def project(self, X, Y, Z):
        """Direction -> (u, v, valid): valid means Z > 0 and the pixel lies inside the image."""
        X, Y, Z = (np.asarray(t, float) for t in (X, Y, Z))
        if self.kind == "rect":
            with np.errstate(divide="ignore", invalid="ignore"):
                u = W / 2 + self.fx * X / Z
                v = H / 2 + self.fy * Y / Z
            ok = (Z > 1e-9) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            return u, v, ok
        n = np.sqrt(X * X + Y * Y + Z * Z)
        th = np.arccos(np.clip(Z / np.maximum(n, 1e-12), -1, 1))
        phi = np.arctan2(Y, X)
        a, b = th * np.cos(phi), th * np.sin(phi)
        u = W / 2 + a / self.ax * (W / 2)
        v = H / 2 + b / self.ay * (H / 2)
        ok = (Z > 1e-9) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        return u, v, ok

    # ------------------------------------------------------------------ angles for reporting
    def vangle_deg(self, v):
        """Vertical angle below the optical axis (deg) of image row v along the centre column."""
        v = np.asarray(v, float)
        if self.kind == "rect":
            return np.degrees(np.arctan((v - H / 2) / self.fy))
        return (v - H / 2) / (H / 2) * math.degrees(self.ay)

    def hangle_deg(self, u):
        u = np.asarray(u, float)
        if self.kind == "rect":
            return np.degrees(np.arctan((u - W / 2) / self.fx))
        return (u - W / 2) / (W / 2) * math.degrees(self.ax)

    def fov_deg(self):
        """(horizontal, vertical) field of view at the edge midpoints."""
        return 2 * float(self.hangle_deg(W)), 2 * float(self.vangle_deg(H))


LENSES = {
    "pin120x80": Lens("pin120x80", "pinhole 120x80 (design pyramid)", "rect",
                      fx=(W / 2) / math.tan(math.radians(60)), fy=(H / 2) / math.tan(math.radians(40))),
    "fish120x80": Lens("fish120x80", "equidistant fisheye 120x80 (assumed)", "equi",
                       ax=math.radians(60), ay=math.radians(40)),
    "cm2_62x49": Lens("cm2_62x49", "Pi Camera Module 2, stock lens (assumed)", "rect",
                      fx=(W / 2) / math.tan(math.radians(31.1)), fy=(W / 2) / math.tan(math.radians(31.1)),
                      source="narrow"),
}


def camera_basis(pitch_deg: float):
    """Vehicle-frame unit vectors of the camera axes for a camera pitched down by pitch_deg.

    Returns (right, down, forward); vehicle frame is x forward, y left, z up.
    """
    p = math.radians(pitch_deg)
    fwd = np.array([math.cos(p), 0.0, -math.sin(p)])
    down = np.array([-math.sin(p), 0.0, -math.cos(p)])
    right = np.array([0.0, -1.0, 0.0])
    return right, down, fwd


def cam_to_vehicle(X, Y, Z, pitch_deg: float):
    r, d, f = camera_basis(pitch_deg)
    X, Y, Z = (np.asarray(t, float) for t in (X, Y, Z))
    return (X * r[0] + Y * d[0] + Z * f[0],
            X * r[1] + Y * d[1] + Z * f[1],
            X * r[2] + Y * d[2] + Z * f[2])


def vehicle_to_cam(dx, dy, dz, pitch_deg: float):
    r, d, f = camera_basis(pitch_deg)
    dx, dy, dz = (np.asarray(t, float) for t in (dx, dy, dz))
    return (dx * r[0] + dy * r[1] + dz * r[2],
            dx * d[0] + dy * d[1] + dz * d[2],
            dx * f[0] + dy * f[1] + dz * f[2])
