"""Per-video processing and session ingest.

    realtrack ingest <video_dir>  ->  <out>/<YYYY-MM-DD>/<video>/  per video:
        frames.parquet + frames.csv   one row per video frame (schema in README.md)
        attempts.csv                  one row per attempt (placed -> driving -> picked up)
        metrics.json                  calibration, label/run match, alignment, latency, attempts
        topdown.png, sd.png, check.png, recreated.png, calib_overlay.jpg
    and <out>/leaderboard.{csv,md} rebuilt from every metrics.json under <out>.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import time
import traceback
from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd
import yaml

from . import attempts as att
from . import calibrate as cal
from . import detect, ecc, footprint, kinematics, ocr, placement, sections, selfcal, telemetry
from .footprint import BODY_LENGTH_M, WIDTH_OVER_WHEELS_M
from .geometry import H_LED_M
from .trackmodel import Centreline, TrackSpec
from .video import background_median, iter_frames, probe

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class Config:
    out: str = os.path.join(HERE, "runs")
    calib_dir: str = os.path.join(HERE, "calib")
    telemetry: str | None = None          # dir with R*/ run folders and RUNS.md (lcc ~/Deepracer/stats/runs)
    models_json: str | None = None        # lcc ~/Deepracer/models/models.json
    overrides: str = os.path.join(HERE, "overrides.yaml")
    h_led: float = H_LED_M                # LED height above the floor (m): geometry.H_LED_M, 0.09 = the user's ruler measurement of 2026-11-09 (was assumed 0.12)
    camera_id: str = "phone"              # hook for more cameras later
    distortion: str = "none"              # OPTIONAL lens model in the per-video fit: none | k1 | k1k2
    free_pp: bool = False                 # OPTIONAL: fit the principal point too (default: image centre)
    ref_offset_long_m: float = 0.0        # reference point = LED + this along the heading (m); 0 = the LED
    ref_offset_lat_m: float = 0.0         # ... + this to the left of the heading (m)
    footprint: bool = False               # OPTIONAL footprint on/off-track test (footprint.py): adds columns, same decisions
    footprint_length_m: float = BODY_LENGTH_M          # URDF body shell (not measured on the lab car)
    footprint_width_m: float = WIDTH_OVER_WHEELS_M     # URDF, over the wheels
    footprint_anchor: str = "auto"        # rear | centre | auto (centre when a reference offset is set)
    footprint_limit: object = "outer"     # outer (|d| 0.37, outer edge of the white line) | centre (0.35) | metres
    footprint_points: str = "corners"     # corners | wheels
    footprint_max_hold_s: float | None = None  # hold the last valid heading at most this long (None = for the rest of the attempt)
    departure_rule: str = "led"           # led (default) | footprint: which departures the scores (bend clean, ...) use
    section_width_m: float = 0.5          # width of the sections of s (sections.csv)
    section_min_frames: int = 8           # moving frames a full-width section needs to be 'covered'
    section_min_speed_mps: float = 0.10   # sections.csv statistics use frames faster than this (0 = all valid frames)
    min_duration_s: float = 3.0
    redo: bool = False
    log: object = field(default=print)


CARRY_SPEED = 2.2  # m/s; faster = carried by hand (see analyse)
OCC_FRAC_R1 = 0.30  # occlusion thresholds on the foreground fractions near the LED (see analyse)
OCC_FRAC_R2 = 0.30
OCC_SKIN_R1 = 0.03
QUALITY_GOOD = dict(border_median_px=1.5, border_inlier_frac_3px=0.70, dash_inliers_4px=3, road_iou=0.50)
QUALITY_FAIR = dict(border_median_px=3.0, border_inlier_frac_3px=0.50, dash_inliers_4px=2, road_iou=0.40)


def fit_opts(cfg: "Config") -> dict | None:
    """The optional extras of the per-video fit chosen by Config.distortion / Config.free_pp
    (None = the default pinhole fit, unchanged)."""
    if cfg.distortion not in ("none", "k1", "k1k2"):
        raise ValueError(f"distortion must be none, k1 or k1k2, not {cfg.distortion!r}")
    if cfg.distortion == "none" and not cfg.free_pp:
        return None
    return dict(fit_k1=cfg.distortion in ("k1", "k1k2"), fit_k2=cfg.distortion == "k1k2", free_pp=bool(cfg.free_pp))


def fit_quality(st: dict) -> str:
    """good / fair / failed from the registration residuals. The white lines carry the fit; the
    dash test counts dashes that land on a design dash (a person or a yellow tape measure in the
    background median makes fake 'dashes', so a median over all of them would refuse good fits);
    the road IoU only catches gross failures (people in the background lower it)."""
    def ok(th):
        return (st.get("border_median_px") is not None and st["border_median_px"] <= th["border_median_px"]
                and st["border_inlier_frac_3px"] >= th["border_inlier_frac_3px"]
                and st.get("dash_inliers_4px", 0) >= th["dash_inliers_4px"]
                and not (st.get("road_iou") is not None and st["road_iou"] == st["road_iou"]
                         and st["road_iou"] < th["road_iou"]))
    return "good" if ok(QUALITY_GOOD) else ("fair" if ok(QUALITY_FAIR) else "failed")


def load_overrides(path: str) -> dict:
    """overrides.yaml keyed by video stem. YAML reads an unquoted 20261017_114940 as the integer
    20261017114940; such keys are turned back into the stem."""
    if not (path and os.path.exists(path)):
        return {}
    d = yaml.safe_load(open(path)) or {}
    out = {}
    for k, v in d.items():
        k = str(k)
        if k.isdigit() and len(k) == 14:
            k = k[:8] + "_" + k[8:]
        out[k] = v or {}
    return out


def _jsonable(o):
    return cal._jsonable(o)


# --------------------------------------------------------------------------------------
# Calibration per video
# --------------------------------------------------------------------------------------


def calibrate_video(bg: np.ndarray, cfg: Config, spec: TrackSpec, video_name: str, out_dir: str) -> dict:
    """Register this video's background to the design (re-fit per video). Known placements give
    the initial guesses; the background-to-background movement test says which placement (if any)
    this video shares, and a new good registration becomes a new placement."""
    rw = bg.shape[1]
    landscape = bg.shape[1] >= bg.shape[0]
    # placements of the other orientation (portrait vs landscape) are neither inits nor the same placement
    known = [k for k in cal.load_all(cfg.calib_dir)
             if not (k.camera.width and k.camera.height and (k.camera.width >= k.camera.height) != landscape)]
    inits, moved = [], []
    road = None
    for k in known:
        ref_path = os.path.join(cfg.calib_dir, k.ref_image)
        cam_k = k.camera.scaled(rw / k.camera.width) if k.camera.width else k.camera
        inits.append(cam_k)
        if os.path.exists(ref_path):
            ref = cv2.imread(ref_path)
            if road is None:
                try:
                    road = cv2.resize(cal.feat.road_mask(bg), (bg.shape[1], bg.shape[0]))
                except RuntimeError:
                    road = None
            mv = placement.movement_px(ref, bg, road)
            moved.append(dict(placement=k.placement_id, **mv))
    same = [m for m in moved if m.get("ok") and not m["moved"]]
    same.sort(key=lambda m: m["median_px"])
    if same:  # try the matching placement first
        j = [k.placement_id for k in known].index(same[0]["placement"])
        inits.insert(0, inits.pop(j))
    fo = fit_opts(cfg)
    cam, F, st, extra = cal.register(bg, spec, init_cams=inits, log=lambda *a: None, fit_opts=fo)
    q = fit_quality(st)
    res = dict(quality=q, residuals=st, camera=cam.to_dict(), mode=extra["mode"], fit=extra["fit"],
               movement_vs_placements=moved, same_placement=same[0]["placement"] if same else None)
    if fo:
        res["distortion"] = extra.get("distortion")
    if same:
        k = known[[kk.placement_id for kk in known].index(same[0]["placement"])]
        res["agreement_with_placement"] = cal.compare_cameras(k.camera.scaled(rw / k.camera.width), cam, spec.R, spec)
    # cross-checks: free-radius fit (as-built radius), ECC to the design template, constant width
    try:
        camR, R_free, infoR = cal.refine(cam, spec.R, spec, F.border_px, F.dash_centroids, fix_R=False)
        res["free_radius"] = dict(R_m=R_free, design_R_m=spec.R, shift=cal.compare_cameras(cam, camR, spec.R, spec))
    except Exception as ex:  # noqa: BLE001
        res["free_radius"] = dict(error=str(ex))
    tpl = ecc.Template(spec)
    try:
        e = ecc.ecc_refine(bg, cam.pinhole(), tpl, tpl.render(mirror=False))  # homography: no distortion model
        if e["ok"]:
            st_e = cal.residual_stats(e["camera"], spec.R, spec, F)
            res["ecc"] = dict(rho_initial=e["rho_initial"], rho=e["rho"], f_from_H=e["f_from_H"],
                              residuals=st_e, diff_vs_model=cal.compare_cameras(cam, e["camera"], spec.R, spec))
        else:
            res["ecc"] = dict(error=e.get("error"))
    except Exception as ex:  # noqa: BLE001
        res["ecc"] = dict(error=str(ex))
    try:
        sc = selfcal.fit(F, W=2 * spec.e, log=lambda *a: None)
        cl = selfcal.recovered_centreline(sc)
        res["selfcal"] = dict(width=sc["width_residual"], conditioning=dict(cond=sc["conditioning"]["cond"]),
                              heading_span_deg=sc["heading_span_deg"], warnings=sc["warnings"],
                              vs_design=selfcal.compare_to_design(cl, spec))
    except Exception as ex:  # noqa: BLE001
        res["selfcal"] = dict(error=str(ex))
    if q != "failed":
        try:
            res["validation"] = cal.validate(cam, spec.R, spec, F, fit_opts=fo)
        except Exception as ex:  # noqa: BLE001
            res["validation"] = dict(error=str(ex))
    # new placement?
    if q == "good" and not same:
        pid = f"p{video_name}"
        c = cal.new_calibration(pid, cam, spec, f"auto: design registration ({extra['mode']})", video_name, st,
                                res.get("validation", {}), notes=[f"camera_id={cfg.camera_id}"])
        os.makedirs(cfg.calib_dir, exist_ok=True)
        cv2.imwrite(os.path.join(cfg.calib_dir, c.ref_image), cv2.resize(bg, (960, int(round(bg.shape[0] * 960 / bg.shape[1])))),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        c.save(cfg.calib_dir)
        res["new_placement"] = pid
    res["placement"] = res.get("new_placement") or res.get("same_placement")
    cv2.imwrite(os.path.join(out_dir, "calib_overlay.jpg"), cal.model_overlay(bg, cam, spec))
    return res, cam, F


def forced_placement(bg: np.ndarray, cfg: Config, spec: TrackSpec, placement_id: str, out_dir: str):
    """overrides.yaml `placement: <id>`: use a known placement's camera as is, for a video whose own
    line features fail (e.g. the road mask leaks over a dim white line) although the camera did not
    move. The dash centroids of this background are matched to that camera's projected design
    dashes as the check (quality 'forced' when >= 3 dashes land within 4 px, else 'failed')."""
    k = next((c for c in cal.load_all(cfg.calib_dir) if c.placement_id == placement_id), None)
    if k is None:
        raise RuntimeError(f"override placement {placement_id} not in {cfg.calib_dir}")
    cam = k.camera.scaled(bg.shape[1] / k.camera.width)
    F = cal.feat.extract(bg)
    st = cal.residual_stats(cam, spec.R, spec, F)
    q = "forced" if st.get("dash_inliers_4px", 0) >= 3 else "failed"
    res = dict(quality=q, residuals=st, camera=cam.to_dict(), mode=f"forced: placement {placement_id} (overrides.yaml)",
               fit=None, placement=placement_id, same_placement=placement_id,
               note="the camera of a known placement, not re-fitted; residuals are this video's features against it")
    if q != "failed":
        try:
            res["validation"] = cal.validate(cam, spec.R, spec, F)
        except Exception as ex:  # noqa: BLE001
            res["validation"] = dict(error=str(ex))
    cv2.imwrite(os.path.join(out_dir, "calib_overlay.jpg"), cal.model_overlay(bg, cam, spec))
    return res, cam, F


# --------------------------------------------------------------------------------------
# One video
# --------------------------------------------------------------------------------------


def process_video(video: str, cfg: Config, spec: TrackSpec | None = None, runs=None, names=None) -> dict:
    spec = spec or TrackSpec()
    t_start = time.time()
    stem = os.path.splitext(os.path.basename(video))[0]
    ovr0 = load_overrides(cfg.overrides).get(stem, {})
    if ovr0.get("skip"):
        from .video import start_time_from_name
        st0 = start_time_from_name(video)
        od = os.path.join(cfg.out, st0.strftime("%Y-%m-%d") if st0 else "undated", stem)
        os.makedirs(od, exist_ok=True)
        summary = dict(video=video, name=stem, status="skipped", reason=f"override: {ovr0['skip']}")
        json.dump(summary, open(os.path.join(od, "metrics.json"), "w"), indent=2)
        return summary
    meta = probe(video)
    date = meta.start_time.strftime("%Y-%m-%d") if meta.start_time else "undated"
    out_dir = os.path.join(cfg.out, date, meta.name)
    os.makedirs(out_dir, exist_ok=True)
    summary = dict(video=video, name=meta.name, session=date, start_time=meta.start_time.isoformat() if meta.start_time else None,
                   duration_s=meta.duration_s, resolution=[meta.width, meta.height], n_frames=meta.n_frames,
                   camera_id=cfg.camera_id, h_led_m=cfg.h_led)
    mpath = os.path.join(out_dir, "metrics.json")
    if meta.duration_s < cfg.min_duration_s:
        summary.update(status="skipped", reason=f"too short ({meta.duration_s:.1f} s)")
        json.dump(_jsonable(summary), open(mpath, "w"), indent=2)
        return summary
    ovr = load_overrides(cfg.overrides).get(meta.name, {})
    if ovr.get("skip"):
        summary.update(status="skipped", reason=f"override: {ovr.get('skip')}")
        json.dump(_jsonable(summary), open(mpath, "w"), indent=2)
        return summary
    bg_path = os.path.join(out_dir, "background.png")
    rw = cal.ref_width(meta.width, meta.height)
    if os.path.exists(bg_path) and not cfg.redo:
        bg = cv2.imread(bg_path)
        if bg.shape[1] != rw:  # cached at another scale (portrait clips before 2026-10-20)
            bg = cv2.resize(bg, (rw, int(round(bg.shape[0] * rw / bg.shape[1]))), interpolation=cv2.INTER_AREA)
            cv2.imwrite(bg_path, bg)
    else:
        bg = background_median(video, 41, rw)
        cv2.imwrite(bg_path, bg)
    # 1. calibration
    if ovr.get("placement"):
        calres, cam_ref, F = forced_placement(bg, cfg, spec, ovr["placement"], out_dir)
    else:
        calres, cam_ref, F = calibrate_video(bg, cfg, spec, meta.name, out_dir)
    summary["calibration"] = calres
    if calres["quality"] == "failed":
        summary.update(status="calibration_failed",
                       reason="the design does not register to this video (see calib_overlay.jpg); refusing to score")
        json.dump(_jsonable(summary), open(mpath, "w"), indent=2)
        cfg.log(f"[{meta.name}] calibration FAILED ({calres['residuals']})")
        return summary
    cam_full = cam_ref.scaled(meta.width / cam_ref.width)
    # 2. label (OCR) + kit run + telemetry
    label = ocr.read_label(bg, None, names or ocr.load_model_names(cfg.models_json),
                           save_crop=os.path.join(out_dir, "ocr_crop.png"), road=F.road)
    summary["ocr"] = {k: v for k, v in label.items() if k != "quad"}
    run_row, why = telemetry.find_run(runs or [], meta.start_time, meta.duration_s,
                                      ovr.get("model") or label.get("model"), ovr.get("throttle") or label.get("throttle"))
    if "run" in ovr:
        run_row = next((r for r in (runs or []) if r["run"] == ovr["run"]), None) if ovr["run"] else None
        why = "override" + ("" if ovr["run"] else ": unlogged run")
    summary["run_match"] = dict(run=run_row["run"] if run_row else None, why=why,
                                runs_md=({k: (v.isoformat() if isinstance(v, _dt.datetime) else v) for k, v in run_row.items()} if run_row else None))
    _label(summary, ovr, run_row, cfg)
    # 3. LED tracking pass
    det_w = detect.det_width(meta.width, meta.height)
    scale_full = meta.width / det_w
    det_h = int(round(meta.height / scale_full))
    cam_det = cam_ref.scaled(det_w / cam_ref.width)
    bg_small = cv2.resize(bg, (det_w, det_h), interpolation=cv2.INTER_AREA)
    smask = detect.search_mask(cam_det, spec.R, (det_h, det_w), (spec.s_min - 0.12, 0.12), 0.85, cfg.h_led)
    sblue = detect.static_blue(bg_small)
    gate = 4.0 * cam_det.f  # px/s: 4 m/s seen from 1 m (generous; only picks between blue blobs)
    def radius_fn(xs, ys, cam=cam_det, h=cfg.h_led):
        """One car length (0.30 m) in detection pixels at the LED's position."""
        X = cam.backproject(np.array([[xs, ys]]), z=h)[0]
        if not np.isfinite(X).all():
            return 45.0
        P = cam.project(np.array([[X[0] - 0.3, X[1], 0.0], [X[0] + 0.3, X[1], 0.0], [X[0], X[1] - 0.3, 0.0],
                                  [X[0], X[1] + 0.3, 0.0]]))
        if not np.isfinite(P).all():
            return 90.0
        return float(0.25 * (np.linalg.norm(P[0] - P[1]) + np.linalg.norm(P[2] - P[3])))

    recs = detect.track_pass(iter_frames(video), bg_small, smask, gate, scale_full, exclude=sblue, radius_fn=radius_fn)
    raw = pd.DataFrame(dict(frame=[r["frame"] for r in recs], t_video_s=[r["t"] for r in recs],
                            led_u_px=[r.get("u", np.nan) for r in recs], led_v_px=[r.get("v", np.nan) for r in recs],
                            detected=[r["det"] for r in recs], jump=[r["jump"] for r in recs],
                            fg_near_px=[r.get("fg_near", 0) for r in recs], r_car_px=[r.get("r_car", np.nan) for r in recs],
                            fg_r05_px=[r.get("fg_r05", 0) for r in recs], fg_r10_px=[r.get("fg_r10", 0) for r in recs],
                            fg_r20_px=[r.get("fg_r20", 0) for r in recs], skin_r10_px=[r.get("skin_r10", 0) for r in recs],
                            n_candidates=[r["n_cand"] for r in recs]))
    raw.to_parquet(os.path.join(out_dir, "raw_detections.parquet"), index=False)
    frames, summary = analyse(raw, summary, cam_ref, meta.width, meta.height, meta.duration_s, spec, cfg, run_row, ovr)
    summary["processing_s"] = round(time.time() - t_start, 1)
    write_outputs(out_dir, summary, frames, sections.attempt_sections(frames, summary, spec, cfg.section_width_m,
                                                                      cfg.section_min_frames, cfg.section_min_speed_mps))
    cam_full = cam_ref.scaled(meta.width / cam_ref.width)
    model = summary.get("model")
    throttle = summary.get("throttle")
    align = summary.get("alignment", {})
    # 9. figures
    try:
        from . import plots
        plots.all_figures(out_dir, video, meta, summary, frames, spec, cam_full, bg, cfg)
    except Exception:  # noqa: BLE001
        cfg.log(f"[{meta.name}] figure error:\n{traceback.format_exc()}")
    drive = [a for a in summary["attempts"] if a["drive"]]
    cfg.log(f"[{meta.name}] ok: {len(drive)} drive attempts, {summary['visible_driving_s']:.1f} s visible driving, "
            f"calib {calres['quality']} ({calres['residuals']['border_median_px']:.2f} px), model={model} thr={throttle}, "
            f"align={align.get('method')} ({summary['processing_s']} s)")
    return summary


def car_footprint_px(cam_det, xy: np.ndarray, size=(0.30, 0.30, 0.16)) -> np.ndarray:
    """Expected image area (detection resolution) of the car at each floor position: a
    size[0] x size[1] x size[2] m box (any heading: square footprint) projected through the camera.
    This sets the 'hand on the car' threshold per frame. (The 2026-10-17 tracker took the 25th
    percentile of the foreground blob instead, which is the PERSON when a hand is on the car most
    of the time, e.g. R31 here: p25 = 10 900 px against ~1 500 px for the car alone.)"""
    L, W, H = size
    out = np.full(len(xy), np.nan)
    corners = np.array([[sx * L / 2, sy * W / 2, z] for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, H)])
    for i, (x, y) in enumerate(xy):
        if not np.isfinite([x, y]).all():
            continue
        P = cam_det.project(corners + np.array([x, y, 0.0]))
        if not np.isfinite(P).all():
            continue
        out[i] = cv2.contourArea(cv2.convexHull(P.astype(np.float32)))
    return out


def reference_point(xy: np.ndarray, heading: np.ndarray, off_long: float = 0.0, off_lat: float = 0.0) -> np.ndarray:
    """Car reference point from the LED position: the LED marks the REAR of the car, so the point
    `off_long` metres ahead of it along the heading and `off_lat` metres to the left of the heading
    (both default 0 = the LED itself). The heading is the direction of the LED's smoothed velocity,
    NaN below kinematics.MIN_SPEED (0.15 m/s): where it is undefined the LED position is kept."""
    out = np.array(xy, float, copy=True)
    if off_long == 0.0 and off_lat == 0.0:
        return out
    ok = np.isfinite(heading) & np.isfinite(out).all(axis=1)
    c, s_ = np.cos(heading[ok]), np.sin(heading[ok])
    out[ok, 0] += off_long * c - off_lat * s_
    out[ok, 1] += off_long * s_ + off_lat * c
    return out


def ref_offset_for(cfg: "Config", ovr: dict) -> dict:
    """The reference-point offset of one run: overrides.yaml (`ref_offset_long_m`, `ref_offset_lat_m`,
    optional `ref_offset_source` text such as 'measured 2026-11-12' or 'ASSUMED') over Config."""
    lo = float(ovr.get("ref_offset_long_m", cfg.ref_offset_long_m) or 0.0)
    la = float(ovr.get("ref_offset_lat_m", cfg.ref_offset_lat_m) or 0.0)
    src = ovr.get("ref_offset_source") or ("none: the reference point is the LED" if lo == 0 and la == 0
                                           else "set by the caller (state whether measured or assumed)")
    return dict(long_m=lo, lat_m=la, source=src,
                note="reference point = LED + long_m along the heading + lat_m to its left (heading from the LED velocity, "
                     "undefined below 0.15 m/s: the LED position is kept there)")


def analyse(raw: pd.DataFrame, summary: dict, cam_ref, width: int, height: int, duration_s: float, spec: TrackSpec,
            cfg: Config, run_row: dict | None, ovr: dict):
    """Everything after the decode pass: occlusion, metric position, (s, d), attempts, kinematics,
    telemetry alignment, commands per frame, latency, scores. Pure function of the raw detections
    (so `realtrack rescore` re-runs it without decoding)."""
    cam_full = cam_ref.scaled(width / cam_ref.width)
    cam_det = cam_ref.scaled(detect.det_width(width, height) / cam_ref.width)
    n = len(raw)
    t = raw["t_video_s"].to_numpy(float)
    u = raw["led_u_px"].to_numpy(float)
    v = raw["led_v_px"].to_numpy(float)
    detd = raw["detected"].to_numpy(bool)
    jump = raw["jump"].to_numpy(bool)
    fg = raw["fg_near_px"].to_numpy(float)
    px = np.column_stack([u, v])
    xy = np.full((n, 2), np.nan)
    xy0 = np.full((n, 2), np.nan)
    okp = np.isfinite(px).all(1)
    xy[okp] = cam_full.backproject(px[okp], z=cfg.h_led)
    summary["h_led_m"] = cfg.h_led      # the height these positions are at (a rescore with another --h-led must say so: sysid reads it)
    xy0[okp] = cam_full.backproject(px[okp], z=0.0)
    # occlusion = a hand on the car. Measured per frame in a disk of 1 car length (0.30 m) and of 2
    # car lengths around the LED: the foreground fraction (pixels unlike the car-free background)
    # and the fraction of new skin-coloured pixels. Labelled on R24 / R29 / R32 (2026-10-17, 30
    # frames): car alone fg_r1 0.13-0.24, fg_r2 0.03-0.24, skin_r1 0.000-0.026; operator walking
    # next to the car fg_r1 0.12-0.24, fg_r2 0.11-0.18, skin 0.002-0.015; hand on the car fg_r1
    # 0.18-0.44, fg_r2 0.15-0.31, skin 0.007-0.089. Rule: skin_r1 > 0.03 or fg_r1 > 0.30 or
    # fg_r2 > 0.30 (8 of 10 hand frames, 2 of 20 others flagged).
    car_px = car_footprint_px(cam_det, xy)
    if "fg_r10_px" in raw:
        rc = np.maximum(raw["r_car_px"].to_numpy(float), 2.0)
        f1 = raw["fg_r10_px"].to_numpy(float) / (np.pi * rc ** 2)
        f2 = raw["fg_r20_px"].to_numpy(float) / (np.pi * (2 * rc) ** 2)
        sk = (raw["skin_r10_px"].to_numpy(float) / (np.pi * rc ** 2)) if "skin_r10_px" in raw else np.zeros(n)
        frac = f2
        occluded = detd & ((np.nan_to_num(f1, nan=1.0) > OCC_FRAC_R1) | (np.nan_to_num(f2, nan=1.0) > OCC_FRAC_R2)
                           | (np.nan_to_num(sk, nan=0.0) > OCC_SKIN_R1))
        method = (f"hand on the car: within 1 car length (0.30 m) of the LED skin fraction > {OCC_SKIN_R1} or "
                  f"foreground fraction > {OCC_FRAC_R1}, or within 2 car lengths foreground > {OCC_FRAC_R2}")
    else:  # outputs written before 2026-10-18 17:30: the 2026-10-17 tracker's rule
        f1 = np.full(n, np.nan)
        frac = np.full(n, np.nan)
        base = float(np.percentile(fg[detd], 25)) if detd.any() else 1500.0
        occluded = detd & (fg > min(max(3.5 * base, base + 1200), 8000))
        method = "2026-10-17 tracker rule (blob next to the LED > 3.5 x its 25th percentile, <= 8000 px)"
    summary["occlusion"] = dict(method=method, occluded_frac_of_detections=float(occluded.sum() / max(1, detd.sum())),
                                fg_frac_p10=float(np.nanpercentile(frac[detd], 10)) if detd.any() and np.isfinite(frac).any() else None)
    cl = Centreline.from_quarter(spec.R, spec.straight)
    s, d, _ = cl.project(xy)
    # the tile is walled in (foam walls at the far end of the straight, the desk/wall at the apex
    # end): a position past either end is a car carried above the floor (it projects too far
    # away at z = h_led), never a driving car
    in_area = np.isfinite(s) & (np.abs(d) < 0.9) & (s > spec.s_min - 0.08) & (s < 0.08)
    valid = detd & ~occluded & ~jump & in_area
    vi = np.flatnonzero(valid)
    if len(vi) > 2:
        dd = np.linalg.norm(np.diff(xy[vi], axis=0), axis=1) / np.maximum(np.diff(t[vi]), 1e-3)
        bad = np.zeros(len(vi), bool)
        bad[1:] |= dd > 4.0
        valid[vi[bad]] = False
    parallax = np.full(n, np.nan)
    parallax[okp] = np.linalg.norm(xy0[okp] - xy[okp], axis=1)
    keys = ("x_s", "y_s", "speed_raw", "heading_raw", "yaw_rate_raw", "curvature_raw",
            "speed", "heading", "yaw_rate", "curvature", "accel_long", "accel_lat", "jerk")

    def _kin(valid):
        ranges = att.split(t, valid)
        kin = {k: np.full(n, np.nan) for k in keys}
        attempt_id = np.full(n, -1)
        for k, (i0, i1) in enumerate(ranges):
            attempt_id[i0:i1 + 1] = k
            idx = np.arange(i0, i1 + 1)
            idx = idx[valid[idx]]
            kk = kinematics.kinematics(t[idx], xy[idx, 0], xy[idx, 1])
            for key, arr in kk.items():
                kin[key][idx] = arr
        return ranges, kin, attempt_id

    ranges, kin, attempt_id = _kin(valid)
    # carried by hand close to the floor: faster than the car drives here (2026-10-17: the speed
    # distribution of valid frames falls off at 1.75 m/s; the > 2.2 m/s tail is straight lines
    # across the infield or toward the walls). Drop those frames +-0.2 s and recompute.
    fast = valid & (np.nan_to_num(kin["speed"]) > CARRY_SPEED)
    carried = np.zeros(n, bool)
    for i in np.flatnonzero(fast):
        carried |= np.abs(t - t[i]) <= 0.2
    carried &= detd
    if carried.any():
        valid = valid & ~carried
        ranges, kin, attempt_id = _kin(valid)
    # telemetry alignment, commands, latency
    align = dict(method="none")
    t_car = np.full(n, np.nan)
    steer = np.full(n, np.nan)
    thr_cmd = np.full(n, np.nan)
    age = np.full(n, np.nan)
    latency = {}
    run = (telemetry.load_run(run_row.get("dir") or os.path.join(cfg.telemetry, run_row["run"]), cfg.telemetry)
           if (run_row and cfg.telemetry) else None)
    if run is not None:
        offset = None
        manual = ovr.get("align_video_t")
        st = summary.get("start_time")
        off_wall = telemetry.wall_clock_offset(run, _dt.datetime.fromisoformat(st) if st else None)
        wall_src = (run.get("wall_clock") or {}).get("source", "servo.csv fetch mtime - session - fetch delay")
        if manual is not None:
            offset, align = float(manual), dict(method="manual override (video t of the first command)")
        elif run.get("kind") == "maneuver":
            # the first command is the start of a 0.5 s throttle ramp, not a GO from rest at a
            # driving throttle: the motion onset is not an anchor for it
            offset = off_wall
            align = (dict(method=f"wall clock: {wall_src} (+-1 s); maneuver, no GO anchor") if off_wall is not None
                     else dict(method="none", reason="maneuver without a wall clock"))
        else:
            t_on, info = telemetry.motion_onset(t, xy[:, 0], xy[:, 1], valid)
            if t_on is not None and (off_wall is None or abs(t_on - off_wall) <= telemetry.GO_TOL_S):
                offset = t_on
                align = dict(method="GO anchor: first command <-> visible start from rest", **info)
            elif off_wall is not None:
                offset = off_wall
                align = dict(method=f"wall clock: {wall_src} (+-1 s)", rejected_go_anchor=t_on, go_info=info)
            elif t_on is not None:
                offset = t_on
                align = dict(method="GO anchor (unchecked: no wall clock)", **info)
            else:
                align = dict(method="none", reason=info)
        if off_wall is not None:
            align["wall_clock_video_t_of_first_command"] = off_wall
            if run.get("wall_clock"):
                align["wall_clock"] = run["wall_clock"]
        align["log_format"] = run.get("log_format")
        if offset is not None:
            tc = (run["t_ns"] - run["t_ns"][0]) / 1e9
            align.update(video_t_of_first_command=offset, session_s=float(tc[-1]),
                         video_t_of_last_command=offset + float(tc[-1]),
                         session_covered_by_video=bool(offset >= -0.5 and offset + tc[-1] <= duration_s + 0.5))
            t_car = t - offset
            steer, thr_cmd, age = telemetry.command_at(run, t_car)
            align["fine"] = bool(align["method"].startswith(("GO anchor:", "manual")))
            good = valid & np.isfinite(steer) & (np.nan_to_num(kin["speed"]) > 0.2)
            if not align["fine"]:
                good &= False  # +-1 s alignment: no latency estimate, no (command, response) pairs
            latency["steer_to_curvature"] = telemetry.xcorr_lag(t[good], kin["curvature"][good], run, offset, attempt_id[good])
            latency["steer_to_yaw_rate"] = telemetry.xcorr_lag(t[good], kin["yaw_rate"][good], run, offset, attempt_id[good])
            latency["throttle_to_speed"] = _throttle_lag(t[good], kin["speed"][good], run, offset, attempt_id[good])
            for kname in list(latency):
                latency[kname].pop("curve_lags", None)
            dt = np.r_[np.diff(t), np.median(np.diff(t))]
            sc = latency["steer_to_curvature"]
            sign = sc.get("sign", 1) if sc.get("ok") else 1
            pairs = good & np.isfinite(kin["curvature"])
            latency["clean_pairs_s"] = dict(
                total=float(dt[pairs].sum()), steer_left=float(dt[pairs & (sign * steer > 0.1)].sum()),
                steer_right=float(dt[pairs & (sign * steer < -0.1)].sum()),
                steer_centre=float(dt[pairs & (np.abs(steer) <= 0.1)].sum()),
                note="valid frames with a command, speed > 0.2 m/s and a curvature, in runs with a fine (GO) "
                     "alignment; left = the command sign that turns the car left (curvature > 0), taken from the "
                     "correlation sign")
    summary["alignment"] = align
    summary["latency"] = latency
    ro = ref_offset_for(cfg, ovr)
    summary["ref_offset"] = ro
    xy_ref = reference_point(xy, kin["heading"], ro["long_m"], ro["lat_m"])
    if cfg.departure_rule not in ("led", "footprint"):
        raise ValueError(f"departure_rule must be led or footprint, not {cfg.departure_rule!r}")
    fpr = None
    if cfg.footprint or cfg.departure_rule == "footprint":
        fpc = footprint.Footprint(cfg.footprint_length_m, cfg.footprint_width_m, cfg.footprint_anchor, cfg.footprint_limit,
                                  cfg.footprint_points)
        fpr = footprint.evaluate(xy_ref, kin["heading"], valid, attempt_id, spec, fpc,
                                 ref_offset_set=bool(ro["long_m"] or ro["lat_m"]),
                                 max_hold_s=cfg.footprint_max_hold_s, t=t)
        front, rear = fpc.extents(bool(ro["long_m"] or ro["lat_m"]))
        summary["footprint"] = dict(fpc.to_dict(), limit_m=fpr["limit"], front_m=front, rear_m=rear,
                                    rule=cfg.departure_rule, dimensions_from="URDF/mesh assets of the DeepRacer Evo (footprint.py), not measured on the lab car")
    summary["departure_rule"] = cfg.departure_rule
    if ro["long_m"] == 0.0 and ro["lat_m"] == 0.0:
        s_ref, d_ref = s, d
    else:
        s_ref, d_ref, _ = cl.project(xy_ref)
    frames = pd.DataFrame(dict(
        frame=raw["frame"].to_numpy(), t_video_s=t, t_car_s=t_car, led_u_px=u, led_v_px=v,
        detected=detd, occluded=occluded, jump=jump, carried=carried, valid=valid, attempt=attempt_id,
        fg_near_px=fg, fg_frac_r1=f1, fg_frac_r2=frac, skin_frac_r1=sk if "fg_r10_px" in raw else np.full(n, np.nan),
        car_footprint_px=car_px, x_m=xy[:, 0], y_m=xy[:, 1], x_floor_m=xy0[:, 0], y_floor_m=xy0[:, 1],
        parallax_m=parallax, s_m=s, d_m=d,
        x_ref_m=xy_ref[:, 0], y_ref_m=xy_ref[:, 1], s_ref_m=s_ref, d_ref_m=d_ref,
        ref_offset_applied=np.isfinite(kin["heading"]) & ((ro["long_m"] != 0.0) | (ro["lat_m"] != 0.0)),
        on_track=valid & ~(fpr["off"] if (fpr is not None and cfg.departure_rule == "footprint") else (np.abs(d_ref) > spec.off_track_d)),
        off_track=valid & (fpr["off"] if (fpr is not None and cfg.departure_rule == "footprint") else (np.abs(d_ref) > spec.off_track_d)),
        x_smooth_m=kin["x_s"], y_smooth_m=kin["y_s"], heading_rad=kin["heading"], heading_raw_rad=kin["heading_raw"],
        speed_mps=kin["speed"], speed_raw_mps=kin["speed_raw"], yaw_rate_radps=kin["yaw_rate"],
        yaw_rate_raw_radps=kin["yaw_rate_raw"], curvature_1pm=kin["curvature"], curvature_raw_1pm=kin["curvature_raw"],
        accel_long_mps2=kin["accel_long"], accel_lat_mps2=kin["accel_lat"], jerk_mps3=kin["jerk"],
        steer_cmd=steer, throttle_cmd=thr_cmd, cmd_age_s=age))
    if fpr is not None:
        frames["footprint_heading_rad"] = fpr["heading"]
        frames["footprint_heading_src"] = fpr["src"]            # 0 none, 1 from the LED velocity, 2 held (last valid)
        frames["footprint_off"] = fpr["off"]
        frames["footprint_max_abs_d_m"] = fpr["max_abs_d"]
        frames["footprint_min_abs_d_m"] = fpr["min_abs_d"]
        frames["footprint_worst_corner"] = footprint.worst_name(fpr["worst"])
        frames["footprint_worst_d_m"] = fpr["worst_d"]
    lag = latency.get("steer_to_curvature", {})
    frames["steer_cmd_lagged"] = (telemetry.command_at(run, t_car - lag["lag_s"])[0]
                                  if (run is not None and lag.get("ok")) else np.nan)
    summary = score_video(summary, frames, spec, duration_s)
    return frames, summary


def score_video(summary: dict, frames: pd.DataFrame, spec: TrackSpec, duration_s: float) -> dict:
    """Attempts and their scores from the per-frame table (no video decoding: `realtrack rescore`)."""
    t = frames["t_video_s"].to_numpy()
    valid = frames["valid"].to_numpy()
    # position of the car's reference point (== the LED unless a reference offset is set); frame tables
    # written before the offset existed have no *_ref_* columns: the LED
    ref = "_ref" if "d_ref_m" in frames else ""
    s = frames[f"s{ref}_m"].to_numpy()
    d = frames[f"d{ref}_m"].to_numpy()
    occluded = frames["occluded"].to_numpy()
    jump = frames["jump"].to_numpy()
    detd = frames["detected"].to_numpy()
    ranges = att.split(t, valid)
    fr = dict(t=t, valid=valid, s=s, d=d, x=frames[f"x{ref}_m"].to_numpy(), y=frames[f"y{ref}_m"].to_numpy(),
              speed=frames["speed_mps"].to_numpy(), curvature=frames["curvature_1pm"].to_numpy(),
              jerk=frames["jerk_mps3"].to_numpy(), steer_cmd=frames["steer_cmd"].to_numpy())
    if "footprint_off" in frames:
        fr.update(fp_off=frames["footprint_off"].to_numpy(bool), fp_src=frames["footprint_heading_src"].to_numpy(int),
                  fp_max=frames["footprint_max_abs_d_m"].to_numpy(float), fp_min=frames["footprint_min_abs_d_m"].to_numpy(float),
                  fp_worst_d=frames["footprint_worst_d_m"].to_numpy(float))
    rule = summary.get("departure_rule", "led")
    rows = []
    for k, (i0, i1) in enumerate(ranges):
        a = att.score_attempt(fr, i0, i1, spec, float(t[-1]), rule)
        a["attempt"] = k
        a["start_reason"], a["end_reason"] = _reasons(k, ranges, t, detd, occluded, jump, valid, s, spec, duration_s)
        rows.append(a)
    summary["attempts"] = rows
    drive = [a for a in rows if a["drive"]]
    summary["n_attempts"] = len(rows)
    summary["n_drive_attempts"] = len(drive)
    summary["visible_driving_s"] = float(sum(a["moving_s"] for a in drive))
    summary["valid_frac"] = float(valid.mean())
    par = frames["parallax_m"].to_numpy()
    summary["parallax_if_ignored_m"] = dict(median=float(np.nanmedian(par[valid])) if valid.any() else None,
                                            max=float(np.nanmax(par[valid])) if valid.any() else None,
                                            h_led_m=summary.get("h_led_m"))
    summary["status"] = "ok"
    return summary


def write_outputs(out_dir: str, summary: dict, frames: pd.DataFrame | None = None,
                  sections_df: pd.DataFrame | None = None) -> None:
    if sections_df is not None:
        sections_df.to_csv(os.path.join(out_dir, "sections.csv"), index=False, float_format="%.5g")
    if frames is not None:
        frames.to_parquet(os.path.join(out_dir, "frames.parquet"), index=False)
        frames.to_csv(os.path.join(out_dir, "frames.csv"), index=False, float_format="%.5g")
    rows = summary.get("attempts", [])
    pd.DataFrame([{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in a.items()} for a in rows]).to_csv(
        os.path.join(out_dir, "attempts.csv"), index=False)
    json.dump(_jsonable(summary), open(os.path.join(out_dir, "metrics.json"), "w"), indent=2)


def rescore(out_dir: str, cfg: Config, figures: bool = True) -> dict:
    """Re-run the analysis (everything after the decode pass) from the saved raw detections."""
    from .geometry import Camera
    spec = TrackSpec()
    summary = json.load(open(os.path.join(out_dir, "metrics.json")))
    if summary.get("status") != "ok":
        return summary
    rp = os.path.join(out_dir, "raw_detections.parquet")
    raw = pd.read_parquet(rp) if os.path.exists(rp) else pd.read_parquet(os.path.join(out_dir, "frames.parquet"))
    cam = Camera.from_dict(summary["calibration"]["camera"])
    meta = probe(summary["video"])
    ovr = load_overrides(cfg.overrides).get(meta.name, {})
    runs = telemetry.all_runs(cfg.telemetry)
    run_id = ovr["run"] if "run" in ovr else (summary.get("run_match") or {}).get("run")
    run_row = next((r for r in runs if r["run"] == run_id), None) if run_id else None
    _label(summary, ovr, run_row, cfg)
    frames, summary = analyse(raw, summary, cam, meta.width, meta.height, meta.duration_s, spec, cfg, run_row, ovr)
    write_outputs(out_dir, summary, frames, sections.attempt_sections(frames, summary, spec, cfg.section_width_m,
                                                                      cfg.section_min_frames, cfg.section_min_speed_mps))
    if figures:
        from . import plots
        plots.all_figures(out_dir, summary["video"], meta, summary, frames, spec, cam.scaled(meta.width / cam.width), None, cfg)
    return summary


def _label(summary: dict, ovr: dict, run_row: dict | None, cfg: Config) -> None:
    """model / throttle / source: override > RUNS.md row > OCR."""
    ocr_r = summary.get("ocr") or {}
    if run_row:
        summary["run_match"] = dict(summary.get("run_match") or {}, run=run_row["run"])
    elif "run" in ovr and ovr["run"] is None:
        summary["run_match"] = dict(summary.get("run_match") or {}, run=None, why="override: unlogged")
    model = ovr.get("model") or (run_row["model_short"] if run_row else None) or ocr_r.get("model")
    throttle = ovr.get("throttle") or (run_row["throttle"] if run_row else None) or ocr_r.get("throttle")
    summary["model"] = ocr.canonical_model(model, cfg.models_json)
    summary["throttle"] = throttle
    summary["label_source"] = ("override" if ovr.get("model") else ("RUNS.md" if run_row else
                               ("ocr" if ocr_r.get("model") else None)))


def _throttle_lag(t, speed, run, offset, groups):
    """Lag maximising corr(throttle_cmd(t - tau), speed(t)) (same estimator as steering)."""
    run_t = dict(run)
    run_t["steer"] = run["throttle"]
    out = telemetry.xcorr_lag(t, speed, run_t, offset, groups)
    return out


def _reasons(k, ranges, t, detd, occluded, jump, valid, s, spec, duration):
    i0, i1 = ranges[k]
    pre = slice(max(0, i0 - 15), i0)
    post = slice(i1 + 1, min(len(t), i1 + 16))
    if t[i0] < 0.5:
        start = "video_start"
    elif occluded[pre].any() or jump[pre].any():
        start = "placed (hand in view before)"
    else:
        start = "appeared"
    if t[i1] > duration - 0.5:
        end = "video_end"
    elif occluded[post].any() or jump[post].any():
        end = "picked_up (hand on the car)"
    elif np.isfinite(s[i1]) and (s[i1] < spec.s_min + 0.25 or s[i1] > -0.10):
        end = "reached a tile end (wall / table)"
    elif not detd[post].any():
        end = "lost (left the view or LED hidden)"
    else:
        end = "invalid detections"
    return start, end


# --------------------------------------------------------------------------------------
# Ingest a session folder
# --------------------------------------------------------------------------------------


def ingest(video_dir: str, cfg: Config, only: list[str] | None = None) -> list[dict]:
    spec = TrackSpec()
    runs = telemetry.all_runs(cfg.telemetry)
    names = ocr.load_model_names(cfg.models_json)
    vids = sorted(f for f in os.listdir(video_dir) if f.lower().endswith(".mp4"))
    if only:
        vids = [v for v in vids if any(o in v for o in only)]
    out = []
    for v in vids:
        path = os.path.join(video_dir, v)
        try:
            out.append(process_video(path, cfg, spec, runs, names))
        except Exception as ex:  # noqa: BLE001
            cfg.log(f"[{v}] ERROR {ex}\n{traceback.format_exc()}")
            out.append(dict(video=path, name=os.path.splitext(v)[0], status="error", reason=str(ex)))
    return out
