"""One small encoder-decoder trunk, three designs as heads.

B (picked): dense heads at stride 2 -> 5-class segmentation + per track (x, y, log b): the
           track-plane coordinates of every pixel with a Laplace scale b (uncertainty). A geometric
           solver turns them into a camera (solve.py).
A:         global head -> per track a camera (log focal, 6D rotation, centre, k1), trained with a
           reprojection loss of fixed track points (projection written in torch).
C:         global head -> per track the car's (LED's) track-plane position.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import synth as S
from . import tracks as T

NT = len(T.TRACK_NAMES)
MEAN, STD = 0.45, 0.25


def conv_bn(ci, co, s=1):
    return nn.Sequential(nn.Conv2d(ci, co, 3, s, 1, bias=False), nn.BatchNorm2d(co), nn.SiLU(inplace=True))


class Stage(nn.Module):
    def __init__(self, ci, co, s):
        super().__init__()
        self.a = conv_bn(ci, co, s)
        self.b = conv_bn(co, co)
        self.c = conv_bn(co, co)

    def forward(self, x):
        x = self.a(x)
        return x + self.c(self.b(x))


class Up(nn.Module):
    def __init__(self, ci, cs, co):
        super().__init__()
        self.a = conv_bn(ci + cs, co)
        self.b = conv_bn(co, co)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.b(self.a(torch.cat([x, skip], 1)))


class Net(nn.Module):
    def __init__(self, design: str = "B", width: float = 1.0):
        super().__init__()
        self.design = design
        c = [int(round(v * width)) for v in (32, 48, 96, 160, 256)]
        self.s0 = Stage(3, c[0], 2)      # 128
        self.s1 = Stage(c[0], c[1], 2)   # 64
        self.s2 = Stage(c[1], c[2], 2)   # 32
        self.s3 = Stage(c[2], c[3], 2)   # 16
        self.s4 = Stage(c[3], c[4], 2)   # 8
        if design == "B":
            self.u3 = Up(c[4], c[3], c[3])
            self.u2 = Up(c[3], c[2], c[2])
            self.u1 = Up(c[2], c[1], 64)
            self.u0 = Up(64, c[0], 48)
            self.seg = nn.Conv2d(48, 5, 1)
            self.coord = nn.Conv2d(48, 3 * NT, 1)
        else:
            self.g = nn.Sequential(conv_bn(c[4], 128), nn.AdaptiveAvgPool2d(4), nn.Flatten(),
                                   nn.Linear(128 * 16, 512), nn.SiLU(inplace=True), nn.Linear(512, 512), nn.SiLU(inplace=True))
            nout = 11 if design == "A" else 2
            self.out = nn.Linear(512, nout * NT)
            nn.init.zeros_(self.out.weight)
            with torch.no_grad():
                b = self.out.bias.view(NT, nout)
                b.zero_()
                if design == "A":
                    # start every camera at f = 0.9 LREF, looking straight down from 1.6 m
                    b[:, 1:7] = torch.tensor([1.0, 0, 0, 0, -1.0, 0])   # r1 = +x, r2 = -y  -> r3 = -z (down)
                    b[:, 9] = 0.0

    def forward(self, x):
        x = (x - MEAN) / STD
        f0 = self.s0(x)
        f1 = self.s1(f0)
        f2 = self.s2(f1)
        f3 = self.s3(f2)
        f4 = self.s4(f3)
        if self.design == "B":
            y = self.u0(self.u1(self.u2(self.u3(f4, f3), f2), f1), f0)
            return dict(seg=self.seg(y), coord=self.coord(y).view(y.shape[0], NT, 3, *y.shape[-2:]))
        o = self.out(self.g(f4))
        return dict(glob=o.view(o.shape[0], NT, -1))


# ----------------------------------------------------------------------------- B loss
SEG_W = torch.tensor([1.0, 1.0, 1.0, 3.0, 3.0])
COORD_W = torch.tensor([0.0, 0.5, 1.0, 1.0, 1.0])     # per class
OVAL = T.TRACK_NAMES.index("oval")


def loss_B(out, batch, logb_min=-7.0, logb_max=3.0):
    seg = out["seg"].float()
    tgt = batch["seg"]
    ce = F.cross_entropy(seg, tgt, weight=SEG_W.to(seg.device))
    tid = batch["track"]
    co = out["coord"].float()[torch.arange(len(tid)), tid]          # (B, 3, h, w)
    mu, s = co[:, :2], co[:, 2].clamp(logb_min, logb_max)
    xy = batch["xy"]
    valid = torch.isfinite(xy[:, 0])
    w = COORD_W.to(seg.device)[tgt] * valid
    xy0 = torch.nan_to_num(xy)

    def nll(target):
        e = (mu - target).abs().sum(1)
        return ((e / s.exp() + 2 * s) * w).sum((1, 2)) / w.sum((1, 2)).clamp_min(1.0), (e * w).sum((1, 2)) / w.sum((1, 2)).clamp_min(1.0)

    n_id, e_id = nll(xy0)
    n_rot, e_rot = nll(-xy0)                                          # 180 deg about the oval's centre == negation
    is_oval = tid == OVAL
    use_rot = is_oval & (n_rot < n_id)
    n = torch.where(use_rot, n_rot, n_id)
    e = torch.where(use_rot, e_rot, e_id)
    has = w.sum((1, 2)) > 0
    ln = (n * has).sum() / has.sum().clamp_min(1)
    return ce + ln, dict(ce=float(ce), nll=float(ln), l1_norm=float((e * has).sum() / has.sum().clamp_min(1)))


# ----------------------------------------------------------------------------- A: torch camera
def _loss_points(n=256, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for name in T.TRACK_NAMES:
        L = T.get(name)
        P = np.vstack([L.eval_pts, L.road_pts])
        out.append(P[rng.choice(len(P), n, replace=len(P) < n)])
    return torch.tensor(np.stack(out), dtype=torch.float32)          # (NT, n, 2)


LOSS_PTS = _loss_points()
NORM_C = torch.tensor([T.get(n).centre for n in T.TRACK_NAMES], dtype=torch.float32)
NORM_S = torch.tensor([T.get(n).scale for n in T.TRACK_NAMES], dtype=torch.float32)


def rodrigues(rvec):
    th = rvec.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    k = rvec / th
    K = torch.zeros(*rvec.shape[:-1], 3, 3, device=rvec.device, dtype=rvec.dtype)
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    I = torch.eye(3, device=rvec.device, dtype=rvec.dtype).expand_as(K)
    s, c = th.sin()[..., None], th.cos()[..., None]
    return I + s * K + (1 - c) * (K @ K)


def project_t(P, f, cx, cy, R, t, k1, k2):
    """P (B, n, 2) on z = 0 -> pixels (B, n, 2) and depth (B, n). R (B,3,3), t (B,3)."""
    X = torch.cat([P, torch.zeros_like(P[..., :1])], -1)
    Xc = X @ R.transpose(1, 2) + t[:, None]
    z = Xc[..., 2]
    zc = z.clamp_min(0.05)
    xn, yn = Xc[..., 0] / zc, Xc[..., 1] / zc
    r2 = xn * xn + yn * yn
    g = 1 + k1[:, None] * r2 + k2[:, None] * r2 * r2
    return torch.stack([f[:, None] * xn * g + cx[:, None], f[:, None] * yn * g + cy[:, None]], -1), z


def gt_camera_t(cam):
    """Stored camera vectors (B, 13) -> torch camera tuple."""
    R = rodrigues(cam[:, 3:6])
    return cam[:, 0], cam[:, 1], cam[:, 2], R, cam[:, 6:9], cam[:, 9], cam[:, 10]


def pred_camera_t(glob, tid, Wv, Hv):
    """A head output (B, NT, 11) -> torch camera tuple (principal point at the image centre)."""
    o = glob[torch.arange(len(tid)), tid]
    f = S.LREF * 0.9 * torch.exp(o[:, 0].clamp(-2, 2))
    a, b = o[:, 1:4], o[:, 4:7]
    r1 = F.normalize(a, dim=-1)
    r2 = F.normalize(b - (r1 * b).sum(-1, keepdim=True) * r1, dim=-1)
    r3 = torch.cross(r1, r2, dim=-1)
    R = torch.stack([r1, r2, r3], 1)                                   # rows = camera axes in world
    cxy = o[:, 7:9] * NORM_S.to(o.device)[tid, None] + NORM_C.to(o.device)[tid]
    cz = 1.6 + o[:, 9]
    C = torch.cat([cxy, cz[:, None]], -1)
    t = -(R @ C[..., None])[..., 0]
    k1 = 0.1 * torch.tanh(o[:, 10]) * 3
    return f, Wv / 2, Hv / 2, R, t, k1, torch.zeros_like(k1)


def loss_A(out, batch):
    cam = batch["cam"]
    tid = batch["track"]
    Wv, Hv = cam[:, 11], cam[:, 12]
    P = LOSS_PTS.to(cam.device)[tid]                                   # (B, n, 2)
    g = gt_camera_t(cam)
    pg, zg = project_t(P, *g)
    m = (zg > 0.05) & (pg[..., 0] > -0.25 * Wv[:, None]) & (pg[..., 0] < 1.25 * Wv[:, None]) & \
        (pg[..., 1] > -0.25 * Hv[:, None]) & (pg[..., 1] < 1.25 * Hv[:, None])
    p = pred_camera_t(out["glob"].float(), tid, Wv, Hv)

    def rl(Pp):
        pp, zp = project_t(Pp, *p)
        e = ((pp - pg).abs().sum(-1) / S.LREF).clamp(max=0.5)
        e = e + 10 * F.relu(0.05 - zp)
        return (e * m).sum(1) / m.sum(1).clamp_min(1)

    l_id = rl(P)
    Prot = torch.stack([2 * T.get("oval").centre[0] - P[..., 0], -P[..., 1]], -1)
    l_rot = rl(Prot)
    is_oval = tid == OVAL
    l = torch.where(is_oval, torch.minimum(l_id, l_rot), l_id)
    # rotation-invariant direct terms (log focal, height) help the first steps
    ld = (torch.log(p[0] / g[0]).abs() + (-(p[3].transpose(1, 2) @ p[4][..., None])[:, 2, 0] - (-(g[3].transpose(1, 2) @ g[4][..., None])[:, 2, 0])).abs())
    loss = l.mean() + 0.1 * ld.mean()
    return loss, dict(reproj_norm=float(l.mean()), direct=float(ld.mean()))


def loss_C(out, batch):
    tid = batch["track"]
    o = out["glob"].float()[torch.arange(len(tid)), tid]
    ok = batch["car_ok"].float()
    e = (o - batch["car"]).abs().sum(-1) * NORM_S.to(o.device)[tid]    # metres (L1)
    loss = (e * ok).sum() / ok.sum().clamp_min(1)
    return loss, dict(car_l1_m=float(loss))


LOSSES = dict(A=loss_A, B=loss_B, C=loss_C)


def n_params(m):
    return sum(p.numel() for p in m.parameters())
