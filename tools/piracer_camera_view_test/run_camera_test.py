#!/usr/bin/env python
"""Camera-view test: what the PiRacer camera sees with each candidate body, rendered in Genesis.

Run with the genesis repo's interpreter (read-only use; this script writes only inside its own folder):

    PYTHONDONTWRITEBYTECODE=1 /home/lunav0/.SecretProjects/deepracer-genesis/.venv/bin/python run_camera_test.py --variant astra
    PYTHONDONTWRITEBYTECODE=1 /home/lunav0/.SecretProjects/deepracer-genesis/.venv/bin/python run_camera_test.py --variant fable

Method (see README.md): Genesis (rasterizer, GPU) renders very wide square pinhole source images, then lens.py remaps
them into each lens model.
  * track pass : the user's stadium track (+ ground plane), camera at the car's lens pose on a straight / at a corner entry
  * body pass  : car model v3 (without the camera's own parts) + the candidate body, camera at the same lens pose, world =
                 vehicle frame. Because the body is bolted to the car, this pass does not depend on where the car is: the
                 body mask is the same on every track position.
  * mask       : pixels whose nearest surface is the body entity (Genesis entity-level segmentation).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lens as L  # noqa: E402

TOOLS = Path("/home/lunav0/.SecretProjects/deepracer-studies/tools")
MODEL = TOOLS / "piracer_bodywork_fable" / "model"

# ---------------------------------------------------------------------------------------------- source renders
SRC = {"wide": dict(N=3072, T=3.2), "narrow": dict(N=2048, T=1.0)}   # square pinhole, half-extent T = tan(half FOV)
SS = 2                                                                # supersampling of the 640x480 output

POSES = {   # rear-axle (base_link) position on the stadium track, heading +x (CCW track: travel is +x on the bottom straight)
    "straight": dict(x=0.60, y=-1.17, yaw=0.0),   # on the 2.5 m bottom straight, the U-bend 1.9 m ahead of the lens
    "corner": dict(x=1.85, y=-1.17, yaw=0.0),     # lens 0.42 m before the arc starts (x = 2.5), the left-hand U-bend ahead
}

BODY_RGB = (0.80, 0.10, 0.12)    # arbitrary: a dark red body (the real colour does not matter for the mask)
CAR_RGB = (0.62, 0.62, 0.68)

VARIANTS = {   # camera pose from model/<set>/piracer_params.yaml, car mesh converted by prep_models.py
    "astra": dict(cam=(0.228839, 0.0, 0.133145), pitch=15.9692, car="car_astra.obj", note="model default (lens 133 mm)"),
    "fable": dict(cam=(0.2185, 0.0, 0.119), pitch=15.9, car="car_fable.obj", note="Fable set (lens 119 mm)"),
}


def concepts(variant: str) -> dict[str, dict]:
    """Discover the candidate bodies that exist now (re-scanned at every run). id -> dict(path, designer, label)."""
    fb = TOOLS / "piracer_bodywork_fable" / "out_bodywork"
    op = TOOLS / "piracer_bodywork_opus" / "out_bodywork" / "car_look_v1"
    asr = TOOLS / "piracer_bodywork_astra" / "out_bodywork" / "car_look_v1"
    out: dict[str, dict] = {"bare": dict(path=None, designer="-", label="bare car (no body)")}
    if variant == "astra":
        out["styled_v1"] = dict(path=fb / "styled_v1" / "bodywork_on_car_mm.stl", designer="Fable", label="clean shell styled_v1")
    else:
        out["styled_v1"] = dict(path=fb / "styled_v1" / "variant_fable" / "bodywork_on_car_mm.stl", designer="Fable", label="clean shell styled_v1")
    for c in ("C1", "C2", "C3", "H1", "H2", "H3"):
        f = f"{c}_on_car_mm.stl" if variant == "astra" else f"{c}_on_car_mm_fable.stl"
        out[f"opus_{c}"] = dict(path=op / c / f, designer="Opus", label=f"Opus {c}")
    for c in ("C1", "C2", "H1", "H2"):
        p = fb / "car_look_v1" / c / ("bodywork_on_car_mm.stl" if variant == "astra" else "variant_fable/bodywork_on_car_mm.stl")
        out[f"fable_{c}"] = dict(path=p, designer="Fable", label=f"Fable {c}")
    if variant == "astra":     # Astra only exports the default (astra) car's on-car STL
        for c in ("C3", "C4", "H3", "H4"):
            out[f"astra_{c}"] = dict(path=asr / c / "bodywork_on_car_mm.stl", designer="Astra", label=f"Astra {c}")
    return {k: v for k, v in out.items() if v["path"] is None or Path(v["path"]).exists()}


# ---------------------------------------------------------------------------------------------- Genesis passes
def _scene(gs, ambient, bg):
    return gs.Scene(show_viewer=False,
                    vis_options=gs.options.VisOptions(shadow=False, ambient_light=ambient, background_color=bg,
                                                      segmentation_level="entity"),
                    renderer=gs.renderers.Rasterizer())


def render_pass(gs, kind: str, source: str, cam_pos, pitch_deg, yaw_deg=0.0, car_obj=None, body_stl=None, near=None, far=None):
    """One Genesis render: returns (rgb uint8 NxNx3, seg uint8 NxN, ent) with seg 0 = nothing, ent = {seg value: name}."""
    N, T = SRC[source]["N"], SRC[source]["T"]
    fov = 2 * math.degrees(math.atan(T))
    pitch = math.radians(pitch_deg)
    yaw = math.radians(yaw_deg)
    fwd = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), -math.sin(pitch)])
    pos = np.asarray(cam_pos, float)
    if kind == "track":
        scene = _scene(gs, (0.35, 0.35, 0.35), (0.55, 0.72, 0.9))
        scene.add_entity(gs.morphs.Plane(pos=(0, 0, -0.001)), surface=gs.surfaces.Rough(color=(0.36, 0.54, 0.36, 1.0)))
        scene.add_entity(gs.morphs.Mesh(file=str(HERE / "track" / "lara_stadium.obj"), fixed=True, collision=False))
        near_, far_ = near or 0.02, far or 40.0
    else:
        scene = _scene(gs, (0.55, 0.55, 0.55), (0.0, 0.0, 0.0))
        scene.add_entity(gs.morphs.Mesh(file=str(car_obj), fixed=True, collision=False),
                         surface=gs.surfaces.Default(color=CAR_RGB, double_sided=True))
        if body_stl is not None:
            scene.add_entity(gs.morphs.Mesh(file=str(body_stl), scale=0.001, fixed=True, collision=False),
                             surface=gs.surfaces.Default(color=BODY_RGB, double_sided=True))
        near_, far_ = near or 0.0005, far or 5.0
    cam = scene.add_camera(res=(N, N), pos=tuple(pos), lookat=tuple(pos + fwd), up=(0, 0, 1), fov=fov, near=near_, far=far_, GUI=False)
    scene.build()
    rgb, _, seg, _ = cam.render(rgb=True, depth=False, segmentation=True)
    ent = {int(k): int(v) for k, v in scene.visualizer.segmentation_idx_dict.items()}
    rgb = np.asarray(rgb, np.uint8).copy()
    seg = np.asarray(seg).astype(np.int64)
    del cam
    scene.destroy()
    gc.collect()
    return rgb, seg, ent


# ---------------------------------------------------------------------------------------------- remapping
def build_maps(lens: L.Lens):
    """Sampling maps (float32, supersampled 640*SS x 480*SS) from the lens model into its source render."""
    n = SRC[lens.source]["N"]
    T = SRC[lens.source]["T"]
    fs = (n / 2) / T
    ii, jj = np.meshgrid((np.arange(L.W * SS) + 0.5) / SS, (np.arange(L.H * SS) + 0.5) / SS)
    X, Y, Z = lens.rays(ii, jj)
    mx = (n / 2 + fs * X / Z - 0.5).astype(np.float32)
    my = (n / 2 + fs * Y / Z - 0.5).astype(np.float32)
    assert mx.min() >= 0 and mx.max() <= n - 1 and my.min() >= 0 and my.max() <= n - 1, (lens.name, mx.min(), mx.max(), my.min(), my.max())
    return mx, my


def samp(img, maps, nearest=False):
    return cv2.remap(img, maps[0], maps[1], cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def down(img):
    return cv2.resize(img, (L.W, L.H), interpolation=cv2.INTER_AREA)


def composite(track_s, car_rgb_s, seg_s):
    """Supersampled composite: Genesis body/car pixels over the track render (flat ground: the car is always in front)."""
    m = (seg_s > 0)[..., None]
    return np.where(m, car_rgb_s, track_s)


# ---------------------------------------------------------------------------------------------- metrics
def _lines(rgb):
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    white = (np.minimum(np.minimum(r, g), b) > 165)
    yellow = (r > 170) & (g > 100) & (b < 90) & (r - b > 90)
    return white, yellow


def band_deg(lens, mask):
    """Hood-band size: contiguous body rows from the bottom edge, in degrees of the lens's vertical angle (per column)."""
    inv = ~mask
    run = np.where(inv.any(0), np.argmax(inv[::-1, :], axis=0), L.H)       # rows from the bottom that are body, per column
    top = L.H - run
    deg = lens.vangle_deg(L.H) - lens.vangle_deg(top)
    deg = np.where(run > 0, deg, 0.0)
    c = L.W // 2
    return float(deg[c - 1:c + 1].mean()), float(deg.max()), int(run[c - 1:c + 1].max()), int(run.max())


def image_metrics(lens, pitch, cov, mask, car_mask):
    """cov: float coverage 480x640 of the body; mask: bool (cov >= .5); car_mask: bool of the car parts' own pixels."""
    out = {}
    out["body_pct"] = 100.0 * mask.mean()
    out["body_pct_soft"] = 100.0 * cov.mean()
    out["lower_third_pct"] = 100.0 * mask[2 * L.H // 3:].mean()
    out["bottom10_pct_640"] = 100.0 * mask[-10:].mean()
    cov160 = cv2.resize(cov.astype(np.float32), (160, 120), interpolation=cv2.INTER_AREA)
    m160 = cov160 >= 0.5
    out["policy160_body_pct"] = 100.0 * m160.mean()
    out["policy160_lower_third_pct"] = 100.0 * m160[80:].mean()
    out["policy160_bottom10_pct"] = 100.0 * m160[-10:].mean()
    rows = np.where(mask.any(1))[0]
    if len(rows):
        r0, r1 = int(rows[0]), int(rows[-1])
        c0 = int(np.where(mask[r0])[0][0]); c1 = int(np.where(mask[r1])[0][0])
        out.update(row_top=r0, row_bottom=r1)
        # elevation above the horizontal of the rays through the top-most / bottom-most body pixels (vehicle frame, deg)
        for tag, (rr, cc) in (("top", (r0, c0)), ("bottom", (r1, c1))):
            X, Y, Z = lens.rays(np.array([cc + 0.5]), np.array([rr + 0.5]))
            vx, vy, vz = L.cam_to_vehicle(X, Y, Z, pitch)
            out[f"elev_{tag}_deg"] = float(np.degrees(np.arctan2(vz, np.hypot(vx, vy)))[0])
        out["angle_below_axis_top_centre_deg"] = float(lens.vangle_deg(r0))
    else:
        out.update(row_top=None, row_bottom=None, elev_top_deg=None, elev_bottom_deg=None, angle_below_axis_top_centre_deg=None)
    cc = mask[:, L.W // 2 - 1:L.W // 2 + 1].any(1)
    rr = np.where(cc)[0]
    if len(rr):
        out["centre_top_row"] = int(rr[0]); out["centre_bottom_row"] = int(rr[-1])
        a_top = float(lens.vangle_deg(rr[0]))           # deg below the optical axis (top edge of the body in the centre column)
        out["centre_top_below_axis_deg"] = a_top
        out["centre_top_elevation_deg"] = -(a_top + pitch)      # w.r.t. the horizontal, + up
    else:
        out["centre_top_row"] = out["centre_bottom_row"] = out["centre_top_below_axis_deg"] = out["centre_top_elevation_deg"] = None
    bc, bm, rc, rm = band_deg(lens, mask)
    out.update(hood_band_deg_centre=bc, hood_band_deg_max=bm, hood_band_rows_centre=rc, hood_band_rows_max=rm)
    out["touch_left"] = bool(mask[:, 0].any()); out["touch_right"] = bool(mask[:, -1].any()); out["touch_top"] = bool(mask[0].any())
    out["left_edge_cover_pct"] = 100.0 * mask[:, 0].mean(); out["right_edge_cover_pct"] = 100.0 * mask[:, -1].mean()
    out["top_edge_cover_pct"] = 100.0 * mask[0].mean()
    nlab, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out["regions_ge_20px"] = int((stats[1:, cv2.CC_STAT_AREA] >= 20).sum())
    # the body's bounding columns (to see pillars): leftmost / rightmost body column
    cols = np.where(mask.any(0))[0]
    out["col_min"] = int(cols[0]) if len(cols) else None
    out["col_max"] = int(cols[-1]) if len(cols) else None
    # fraction of the upper 2/3 of the image that is body (the sky/track part that matters for lane keeping)
    out["upper_two_thirds_pct"] = 100.0 * mask[:2 * L.H // 3].mean()
    out["upper_half_pct"] = 100.0 * mask[:L.H // 2].mean()      # corner patches of a wide lens (the hood band is in the lower part)
    out["car_self_pct"] = 100.0 * car_mask.mean()
    return out


def clearance_metrics(seg_wide, seg_body):
    """Lens-independent: how far from the optical axis the body starts, from the wide pinhole source (tan-space rays)."""
    n, T = SRC["wide"]["N"], SRC["wide"]["T"]
    fs = (n / 2) / T
    b = (seg_wide == seg_body)
    out = {}
    if not b.any():
        return dict(cone_clear_deg=None, down_deg=None, up_deg=None, left_deg=None, right_deg=None, any_body_in_146cone=False)
    ys, xs = np.nonzero(b)
    X = (xs + 0.5 - n / 2) / fs
    Y = (ys + 0.5 - n / 2) / fs
    out["any_body_in_146cone"] = True
    out["cone_clear_deg"] = float(np.degrees(np.arctan(np.hypot(X, Y).min())))      # half-angle of the largest circular cone free of body
    c = slice(n // 2 - 2, n // 2 + 2)
    col = b[:, c].any(1)
    down_rows = np.where(col[n // 2:])[0]
    up_rows = np.where(col[:n // 2])[0]
    row = b[c, :].any(0)
    right_cols = np.where(row[n // 2:])[0]
    left_cols = np.where(row[:n // 2])[0]
    out["down_deg"] = float(np.degrees(np.arctan(down_rows[0] / fs))) if len(down_rows) else None
    out["up_deg"] = float(np.degrees(np.arctan((n // 2 - up_rows[-1]) / fs))) if len(up_rows) else None
    out["right_deg"] = float(np.degrees(np.arctan(right_cols[0] / fs))) if len(right_cols) else None
    out["left_deg"] = float(np.degrees(np.arctan((n // 2 - left_cols[-1]) / fs))) if len(left_cols) else None
    return out


def ground_metrics(lens, cam, pitch, mask, car_mask, nobody):
    """Flat-ground cells ahead of the lens: how much of the nearest track the body hides (vehicle frame, mm grid of 2 mm)."""
    cx, cy, cz = cam
    xs = np.arange(cx, cx + 0.60, 0.002)
    ys = np.arange(-0.40, 0.40001, 0.002)
    gx, gy = np.meshgrid(xs, ys)
    X, Y, Z = L.vehicle_to_cam(gx - cx, gy - cy, -cz + 0 * gx, pitch)
    u, v, ok = lens.project(X, Y, Z)
    ui = np.clip(u.astype(int), 0, L.W - 1)
    vi = np.clip(v.astype(int), 0, L.H - 1)
    body_hit = ok & mask[vi, ui]
    car_hit = ok & car_mask[vi, ui] & ~mask[vi, ui]
    vis_no = ok & ~car_mask[vi, ui]                       # visible without the body (the car's own parts still block)
    vis_with = ok & ~car_mask[vi, ui] & ~mask[vi, ui]
    hidden = vis_no & ~vis_with
    white, yellow = _lines(nobody)
    wl = ok & white[vi, ui] & ~car_mask[vi, ui]
    yl = ok & yellow[vi, ui] & ~car_mask[vi, ui]
    cell = (0.002 * 100) ** 2        # cm2
    res = dict(
        zone_cm="0-60 ahead of the lens x +-40 lateral",
        visible_nobody_cm2=float(vis_no.sum() * cell),
        visible_with_cm2=float(vis_with.sum() * cell),
        hidden_cm2=float(hidden.sum() * cell),
        hidden_pct_of_visible=float(100.0 * hidden.sum() / max(1, vis_no.sum())),
        white_line_cm2_nobody=float((wl & vis_no).sum() * cell),
        yellow_line_cm2_nobody=float((yl & vis_no).sum() * cell),
        white_line_hidden_cm2=float((wl & hidden).sum() * cell),
        yellow_line_hidden_cm2=float((yl & hidden).sum() * cell),
    )
    lines = wl | yl
    res["lines_hidden_pct"] = float(100.0 * (lines & hidden).sum() / max(1, (lines & vis_no).sum()))

    def first_x(vis, rowsel):
        cols = np.where(vis[rowsel].any(0))[0] if vis[rowsel].ndim > 1 else np.where(vis[rowsel])[0]
        return float((xs[cols[0]] - cx) * 1000) if len(cols) else None
    cy_rows = np.where(np.abs(ys) < 0.0011)[0]            # centre line y ~ 0
    res["nearest_visible_ground_centre_mm_nobody"] = first_x(vis_no, cy_rows)
    res["nearest_visible_ground_centre_mm_with"] = first_x(vis_with, cy_rows)
    # nearest visible ground anywhere in the zone (in mm ahead of the lens)
    def near_any(vis):
        cols = np.where(vis.any(0))[0]
        return float((xs[cols[0]] - cx) * 1000) if len(cols) else None
    res["nearest_visible_ground_any_mm_nobody"] = near_any(vis_no)
    res["nearest_visible_ground_any_mm_with"] = near_any(vis_with)
    # nearest visible white border line (lateral +-0.33..0.37) with / without the body
    side = (np.abs(ys) > 0.30)[:, None] & np.ones_like(vis_no)
    for tag, vis in (("nobody", vis_no), ("with", vis_with)):
        w = wl & vis & side
        cols = np.where(w.any(0))[0]
        res[f"nearest_visible_border_line_mm_{tag}"] = float((xs[cols[0]] - cx) * 1000) if len(cols) else None
    return res


# ---------------------------------------------------------------------------------------------- main
def _jd(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def save(path, rgb):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if rgb.ndim == 3 else rgb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="astra", choices=list(VARIANTS))
    ap.add_argument("--only", default="", help="comma separated concept ids (debug)")
    ap.add_argument("--lenses", default=",".join(L.LENSES))
    ap.add_argument("--pitch-delta", type=float, default=0.0, help="sensitivity: add this many degrees (+ = further down) to the camera pitch")
    a = ap.parse_args()
    var = dict(VARIANTS[a.variant])
    var["pitch"] = var["pitch"] + a.pitch_delta
    lenses = [L.LENSES[k] for k in a.lenses.split(",")]
    psuf = f"_pitch{a.pitch_delta:+g}" if a.pitch_delta else ""
    suffix = ("" if a.variant == "astra" else f"_{a.variant}Car") + psuf
    outroot = HERE / ("renders" + suffix)
    log = open(HERE / f"run_{a.variant}{psuf}.log", "w")

    def P(*s):
        msg = " ".join(str(x) for x in s)
        print(msg, flush=True)
        log.write(msg + "\n"); log.flush()

    import genesis as gs
    gs.init(backend=gs.gpu, logging_level="error")
    P("variant", a.variant, var, "lenses", [l.name for l in lenses], time.strftime("%H:%M:%S"))
    cam = np.array(var["cam"])
    pitch = var["pitch"]
    car_obj = HERE / "models" / var["car"]

    maps = {l.name: build_maps(l) for l in lenses}

    # ---------------- track passes (one per pose and source) ------------------------------------------------------
    track = {}
    for pose, pz in POSES.items():
        w = np.array([pz["x"], pz["y"], 0.0]) + np.array([cam[0] * math.cos(pz["yaw"]), cam[0] * math.sin(pz["yaw"]), cam[2]])
        for source in ("wide", "narrow"):
            if not any(l.source == source for l in lenses):
                continue
            t0 = time.time()
            rgb, seg, ent = render_pass(gs, "track", source, w, pitch, math.degrees(pz["yaw"]))
            track[(pose, source)] = rgb
            P(f"track pass {pose}/{source} {rgb.shape} in {time.time() - t0:.1f}s")
    # ---------------- concepts --------------------------------------------------------------------------------------
    cons = concepts(a.variant)
    if a.only:
        keep = set(a.only.split(",")) | {"bare"}
        cons = {k: v for k, v in cons.items() if k in keep}
    P("concepts:", list(cons))
    metrics: dict = {"variant": a.variant, "camera_mm": (cam * 1000).tolist(), "pitch_deg": pitch, "poses": POSES, "concepts": {}}
    bare = {}      # per lens: dict(seg_s, rgb_s) of the car alone, supersampled
    for cid, c in cons.items():
        t0 = time.time()
        body = c["path"]
        rendered = {}
        for source in sorted({l.source for l in lenses}):
            rgb, seg, ent = render_pass(gs, "body", source, cam, pitch, 0.0, car_obj=car_obj, body_stl=body)
            rendered[source] = (rgb, seg, ent)
        ent = rendered[lenses[0].source][2]
        inv = {v: k for k, v in ent.items()}
        seg_car = inv.get(0, 1)
        seg_body = inv.get(1, 2) if body is not None else None
        P(f"[{cid}] genesis passes in {time.time() - t0:.1f}s; seg ids {ent}")
        mrec = {"label": c["label"], "designer": c["designer"], "stl": None if body is None else str(body), "lens": {},
                "stl_mtime": None if body is None else time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(body)))}
        if body is not None:
            mrec["clearance"] = clearance_metrics(rendered["wide"][1], seg_body)
        else:
            mrec["clearance_car_parts"] = clearance_metrics(rendered["wide"][1], seg_car)
        for l in lenses:
            rgb, seg, _ = rendered[l.source]
            mp = maps[l.name]
            rgb_s = samp(rgb, mp)
            seg_s = samp(seg.astype(np.uint8), mp, nearest=True)
            car_cov = down((seg_s == seg_car).astype(np.float32))
            car_mask = car_cov >= 0.5
            if cid == "bare":
                bare[l.name] = dict(rgb_s=rgb_s, seg_s=(seg_s == seg_car).astype(np.uint8))
            cov = down((seg_s == seg_body).astype(np.float32)) if body is not None else np.zeros((L.H, L.W), np.float32)
            mask = cov >= 0.5
            # the "nobody" frame: track + car parts only (the bare-car pass)
            sub = outroot / l.name
            lm = {}
            views = {}
            nobodies = {}
            for pose in POSES:
                tr = track[(pose, l.source)]
                tr_s = samp(tr, mp)
                nob = down(composite(tr_s, bare[l.name]["rgb_s"], bare[l.name]["seg_s"]).astype(np.float32)).round().astype(np.uint8)
                if body is None:
                    view = nob
                else:
                    view = down(composite(tr_s, rgb_s, seg_s).astype(np.float32)).round().astype(np.uint8)
                views[pose], nobodies[pose] = view, nob
                save(sub / f"{cid}_{pose}_view.png", view)
                save(sub / f"{cid}_{pose}_nobody.png", nob)
                mimg = (mask.astype(np.uint8) * 255)
                save(sub / f"{cid}_{pose}_mask.png", mimg)
                d = np.abs(view.astype(int) - nob.astype(int)).max(-1)
                save(sub / f"{cid}_{pose}_diff.png", np.clip(d * 3, 0, 255).astype(np.uint8))
                v160 = cv2.resize(view, (160, 120), interpolation=cv2.INTER_AREA)
                save(sub / "policy160" / f"{cid}_{pose}_view160.png", v160)
            save(sub / "car_self" / f"{cid}_carparts_mask.png", (car_mask.astype(np.uint8) * 255))
            im = image_metrics(l, pitch, cov, mask, car_mask)
            im["poses"] = {pose: ground_metrics(l, cam, pitch, mask, car_mask, nobodies[pose]) for pose in POSES}
            # lane lines hidden in the IMAGE (what the policy would have seen as lane marking)
            for pose in POSES:
                white, yellow = _lines(nobodies[pose])
                lines = (white | yellow)
                im["poses"][pose]["line_pixels_hidden_pct_image"] = float(100.0 * (lines & mask).sum() / max(1, lines.sum()))
                im["poses"][pose]["nobody_line_pixels"] = int(lines.sum())
            mrec["lens"][l.name] = im
        metrics["concepts"][cid] = mrec
        P(f"[{cid}] done in {time.time() - t0:.1f}s; "
          + "; ".join(f"{k}: body {v['body_pct']:.2f}% band {v['hood_band_deg_centre']:.1f}deg" for k, v in mrec["lens"].items()))
        del rendered
        gc.collect()
    (HERE / f"metrics_{a.variant}{psuf}.json").write_text(json.dumps(metrics, indent=1, default=_jd))
    P("wrote", HERE / f"metrics_{a.variant}{psuf}.json", time.strftime("%H:%M:%S"))


if __name__ == "__main__":
    main()
