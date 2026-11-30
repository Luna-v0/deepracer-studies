"""Marked-pose accuracy test of the LED -> track projection (independent of the calibration's own fit).

Lab protocol (summary; the full sheet is in README.md): tape marks at KNOWN (s, d) on the mat, the LED
held exactly above each mark at the LED height, a few seconds of video per mark, for several camera
placements. This module

  * `standard_marks()`   the 12 marks of the protocol: (s, d), design-frame (x, y), tape-from-corner
                         (r, bearing) for the arc, and the printed feature to reference them to;
  * `evaluate()`         per mark the median LED pixel -> the ground point (plane z = h_led) -> the error
                         against the known mark, in the design frame, in (s, d), and along / across the
                         camera's line of sight; summaries per region; the LED height the data imply;
  * `acceptance()`       the proposed pass / fail criteria;
  * `simulate()` / `run_synthetic()`  the same analysis on SYNTHETIC data: known poses through a known
                         camera, pixel noise, a placement error of the LED above its mark, a camera
                         fitted from the design with the pipeline's own `calibrate.refine`, optional
                         unmodelled lens distortion / wrong LED height -- the self-test of the analysis
                         and the noise floor of the method;
  * `cli()`              `realtrack accuracy --synthetic` or
                         `realtrack accuracy --marks marks.csv --frames frames.parquet --calib metrics.json`.

marks.csv columns: mark, s_m, d_m (or x_m, y_m: design frame), t0_s, t1_s (video time window in which the
LED sits on the mark), optional h_led_m (measured LED height for that mark) and note.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import pandas as pd

from . import calibrate as cal
from .geometry import H_LED_M, Camera
from .trackmodel import Centreline, TrackSpec, quarter_point

# Proposed acceptance criteria (metres). Not measured: chosen against how the metrics are used
# (departure limit |d| 0.27 m; mean |d| of the models 3-6 cm; differences between models of 1-2 cm to be resolved).
DEFAULT_CRITERIA = dict(
    d_bias_m=0.010,        # |mean signed d error| over all marks
    d_rms_m=0.015,         # rms d error
    d_max_m=0.025,         # worst d error (~10 % of the departure limit)
    s_rms_m=0.025,         # rms s error (s is the along-track coordinate: often along the line of sight)
    s_max_m=0.040,
    xy_p95_m=0.030,        # 95th percentile of the ground-point error
    radial_slope=0.010,    # |slope| of the along-sight error against the distance to the camera (m per m)
    repeat_sd_m=0.005,     # frame-to-frame scatter of one mark (LED detection noise on the ground), per mark
)

# A representative camera: the calibration of the 2026-10-17 11:38 placement (calib/p20261017_113815.json),
# 1920 x 1080 reference image, camera 1.65 m above the floor, 2.6 m beyond the U-bend looking along the straight.
DEFAULT_CAMERA = dict(f=1370.069, cx=960.0, cy=540.0, rvec=[1.557195503579579, -1.7702132884056778, 0.9000608637932206],
                      tvec=[0.6718010603960375, -0.24796599329698465, 3.1653256066888535], width=1920, height=1080)


def default_camera() -> Camera:
    return Camera.from_dict(DEFAULT_CAMERA)


# --------------------------------------------------------------------------------------
# The marks
# --------------------------------------------------------------------------------------

# stations: j * (dash period / 2) from the apex (j odd = a dash centre, j even = a gap centre), so every mark
# is referenced to a PRINTED feature along s; d in {0, +0.20, -0.20} m (+ = toward the infield)
STANDARD_STATIONS = [1, 2, 4, 5, 7, 8, 9, 11, 12, 13, 14, 15]
STANDARD_D = [0.0, 0.20, -0.20, 0.0, 0.20, -0.20, 0.0, 0.20, -0.20, 0.0, 0.20, -0.20]


def standard_marks(spec: TrackSpec | None = None) -> pd.DataFrame:
    """The 12 marks of the protocol: seven on the arc, five on the straight, each lateral offset (centreline,
    +0.20, -0.20 m) four times, spread over the visible tile. Columns: mark, s_m, d_m, x_m, y_m (design frame,
    metres, `trackmodel.quarter_point`), part, station (j), nearest_dash_centre_s_m, along_from_dash_m (the mark's s
    minus that dash centre), arc_r_m / arc_bearing_deg (tape from the corner C: radius R - d, bearing from +x,
    arc marks only), x_from_far_wall_m (straight marks: distance from the far-wall end of the tile along the lines)."""
    spec = spec or TrackSpec()
    p = spec.dash_period()
    s = -np.array(STANDARD_STATIONS) * p / 2
    d = np.array(STANDARD_D)
    xy = quarter_point(s, spec.R, d, spec.straight)
    dash = spec.dash_centres_s()
    rows = []
    for i, (si, di, (x, y)) in enumerate(zip(s, d, xy)):
        k = int(np.argmin(np.abs(dash - si)))
        arc = si >= -spec.arc_len
        rows.append(dict(
            mark=f"M{i + 1:02d}", s_m=float(si), d_m=float(di), x_m=float(x), y_m=float(y),
            part="arc" if arc else "straight", station=STANDARD_STATIONS[i], nearest_dash_centre_s_m=float(dash[k]),
            along_from_dash_m=float(si - dash[k]),
            arc_r_m=float(math.hypot(x, y)) if arc else np.nan,
            arc_bearing_deg=float(math.degrees(math.atan2(y, x))) if arc else np.nan,
            x_from_far_wall_m=np.nan if arc else float(spec.straight - x)))
    return pd.DataFrame(rows)


def marks_markdown(df: pd.DataFrame) -> str:
    L = ["| mark | part | s (m) | d (m) | x (m) | y (m) | nearest dash centre s | along from it (m) | arc: r from C, bearing | straight: from far wall (m) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        arc = f"{r['arc_r_m']:.3f} m, {r['arc_bearing_deg']:.1f} deg" if r["part"] == "arc" else "-"
        sw = f"{r['x_from_far_wall_m']:.3f}" if r["part"] == "straight" else "-"
        L.append(f"| {r['mark']} | {r['part']} | {r['s_m']:+.3f} | {r['d_m']:+.2f} | {r['x_m']:+.3f} | {r['y_m']:+.3f} | "
                 f"{r['nearest_dash_centre_s_m']:+.3f} | {r['along_from_dash_m']:+.3f} | {arc} | {sw} |")
    return "\n".join(L)


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------


def _marks_xy(marks: pd.DataFrame, spec: TrackSpec) -> np.ndarray:
    if {"x_m", "y_m"} <= set(marks.columns) and marks["x_m"].notna().all():
        return marks[["x_m", "y_m"]].to_numpy(float)
    return quarter_point(marks["s_m"].to_numpy(float), spec.R, marks["d_m"].to_numpy(float), spec.straight)


def evaluate(px: pd.DataFrame, marks: pd.DataFrame, cam: Camera, h_led: float = H_LED_M, spec: TrackSpec | None = None) -> pd.DataFrame:
    """Per-mark error of the projection. px: one row per frame with `mark`, `u`, `v` (pixels at the camera's
    resolution). marks: `mark` and (s_m, d_m) or (x_m, y_m), optional `h_led_m`. Returns one row per mark:
    n, the median pixel, the ground point of the median pixel at z = h_led, and its error against the mark:
    ex, ey (design frame, m), es, ed (track coordinates), e_range (along the line of sight, + = farther than the
    mark) and e_cross (across it), the frame-to-frame scatter on the ground and the distance to the camera."""
    spec = spec or TrackSpec()
    cl = Centreline.from_quarter(spec.R, spec.straight)
    C = cam.center
    xy_true = _marks_xy(marks, spec)
    rows = []
    for (_, m), xt in zip(marks.iterrows(), xy_true):
        sub = px[px["mark"] == m["mark"]]
        sub = sub[np.isfinite(sub["u"]) & np.isfinite(sub["v"])]
        if not len(sub):
            continue
        h = float(m["h_led_m"]) if "h_led_m" in m and np.isfinite(m.get("h_led_m", np.nan)) else h_led
        uv = np.array([np.median(sub["u"]), np.median(sub["v"])])
        xh = cam.backproject(uv[None, :], z=h)[0]
        per_frame = cam.backproject(sub[["u", "v"]].to_numpy(float), z=h)
        s_t, d_t, _ = cl.project(xt[None, :])
        s_h, d_h, _ = cl.project(xh[None, :])
        e = xh - xt
        los = (xt - C[:2]) / np.linalg.norm(xt - C[:2])
        cross = np.array([-los[1], los[0]])
        rows.append(dict(
            mark=m["mark"], n=int(len(sub)), u_px=uv[0], v_px=uv[1], x_true_m=xt[0], y_true_m=xt[1], x_hat_m=xh[0], y_hat_m=xh[1],
            ex_m=e[0], ey_m=e[1], err_m=float(np.hypot(*e)), es_m=float(s_h[0] - s_t[0]), ed_m=float(d_h[0] - d_t[0]),
            e_range_m=float(e @ los), e_cross_m=float(e @ cross),
            scatter_m=float(np.sqrt(np.nanvar(per_frame[:, 0]) + np.nanvar(per_frame[:, 1]))) if len(sub) > 1 else np.nan,
            dist_cam_m=float(np.linalg.norm(xt - C[:2])), s_m=float(s_t[0]), d_m=float(d_t[0]),
            part="arc" if s_t[0] >= -spec.arc_len else "straight"))
    return pd.DataFrame(rows)


def _stats(df: pd.DataFrame) -> dict:
    if not len(df):
        return dict(n=0)
    return dict(n=int(len(df)), err_mean_m=float(df["err_m"].mean()), err_median_m=float(df["err_m"].median()),
                err_p95_m=float(np.percentile(df["err_m"], 95)), err_max_m=float(df["err_m"].max()),
                d_mean_m=float(df["ed_m"].mean()), d_rms_m=float(np.sqrt(np.mean(df["ed_m"] ** 2))), d_max_m=float(df["ed_m"].abs().max()),
                s_mean_m=float(df["es_m"].mean()), s_rms_m=float(np.sqrt(np.mean(df["es_m"] ** 2))), s_max_m=float(df["es_m"].abs().max()),
                range_mean_m=float(df["e_range_m"].mean()), cross_mean_m=float(df["e_cross_m"].mean()),
                range_rms_m=float(np.sqrt(np.mean(df["e_range_m"] ** 2))), cross_rms_m=float(np.sqrt(np.mean(df["e_cross_m"] ** 2))))


def summarise(per_mark: pd.DataFrame, cam: Camera, h_led: float = H_LED_M) -> dict:
    """Statistics over all marks and per region (near / far third by distance to the camera, arc / straight, d group),
    the slope of the along-sight error against the distance and the LED height it implies."""
    out = dict(all=_stats(per_mark))
    if len(per_mark) >= 3:
        lo, hi = np.percentile(per_mark["dist_cam_m"], [100 / 3, 200 / 3])
        out["near_third"] = _stats(per_mark[per_mark["dist_cam_m"] <= lo])
        out["far_third"] = _stats(per_mark[per_mark["dist_cam_m"] >= hi])
        out["distance_range_m"] = [float(per_mark["dist_cam_m"].min()), float(per_mark["dist_cam_m"].max())]
    out["arc"] = _stats(per_mark[per_mark["part"] == "arc"])
    out["straight"] = _stats(per_mark[per_mark["part"] == "straight"])
    for name, sel in (("d_centre", per_mark["d_m"].abs() < 0.1), ("d_inner", per_mark["d_m"] >= 0.1), ("d_outer", per_mark["d_m"] <= -0.1)):
        out[name] = _stats(per_mark[sel])
    if len(per_mark) >= 4:
        D, E = per_mark["dist_cam_m"].to_numpy(), per_mark["e_range_m"].to_numpy()
        slope = float(D @ E / (D @ D))                    # through the origin: a height error scales with the distance
        Cz = cam.center[2]
        out["range_error_slope_per_m"] = slope
        out["implied_h_led_m"] = float((h_led + slope * Cz) / (1 + slope))
        out["implied_h_led_note"] = ("if the along-sight error grows linearly with the distance from the camera, the LED was at this "
                                     "height (compare the ruler measurement): range error = D (h_true - h_assumed) / (C_z - h_true)")
        out["scatter_median_m"] = float(np.nanmedian(per_mark["scatter_m"])) if per_mark["scatter_m"].notna().any() else None
        out["scatter_max_m"] = float(np.nanmax(per_mark["scatter_m"])) if per_mark["scatter_m"].notna().any() else None
    return out


def acceptance(summary: dict, criteria: dict | None = None) -> dict:
    c = dict(DEFAULT_CRITERIA, **(criteria or {}))
    a = summary["all"]
    checks = {
        "d_bias": (abs(a["d_mean_m"]), c["d_bias_m"]), "d_rms": (a["d_rms_m"], c["d_rms_m"]), "d_max": (a["d_max_m"], c["d_max_m"]),
        "s_rms": (a["s_rms_m"], c["s_rms_m"]), "s_max": (a["s_max_m"], c["s_max_m"]), "xy_p95": (a["err_p95_m"], c["xy_p95_m"]),
    }
    if "range_error_slope_per_m" in summary:
        checks["range_slope"] = (abs(summary["range_error_slope_per_m"]), c["radial_slope"])
    if summary.get("scatter_max_m") is not None:
        checks["repeat_sd"] = (summary["scatter_max_m"], c["repeat_sd_m"])
    res = {k: dict(value=float(v), limit=float(lim), ok=bool(v <= lim)) for k, (v, lim) in checks.items()}
    res["pass"] = bool(all(r["ok"] for r in res.values()))
    return res


# --------------------------------------------------------------------------------------
# Synthetic self-test
# --------------------------------------------------------------------------------------


def _design_features(cam: Camera, spec: TrackSpec, noise_px: float, rng):
    """Border-line pixels and dash centroids of the design as seen by `cam` (what the detector would give)."""
    s = np.linspace(spec.s_min, 0.0, 1500)
    border = np.vstack([cam.project(quarter_point(s, spec.R, d, spec.straight)) for d in (spec.e, -spec.e)])
    ok = (border[:, 0] > 0) & (border[:, 0] < cam.width) & (border[:, 1] > 0) & (border[:, 1] < cam.height)
    border = border[ok] + rng.normal(0, noise_px, (int(ok.sum()), 2))
    dash = cam.project(quarter_point(spec.dash_centres_s(), spec.R, 0.0, spec.straight))
    return border, dash + rng.normal(0, noise_px, dash.shape)


def fit_camera_from_design(cam_true: Camera, spec: TrackSpec | None = None, noise_px: float = 0.5, seed: int = 0,
                           fit_k1: bool = False, start_error: bool = True) -> Camera:
    """The camera the pipeline would get for this view: the design registered (calibrate.refine) to synthetic line /
    dash features rendered through `cam_true` (distortion included) with pixel noise, started from a perturbed camera
    (5 % focal length, ~1 deg, a few cm) as the real fit is started from a coarse search."""
    spec = spec or TrackSpec()
    rng = np.random.default_rng(seed)
    border, dash = _design_features(cam_true, spec, noise_px, rng)
    p = cam_true.params()
    if start_error:
        p[0] *= 1.05
        p[1:4] += np.radians([1.0, -0.8, 0.5])
        p[4:7] += [0.03, -0.02, 0.04]
    start = Camera.from_params(p, cam_true.cx, cam_true.cy, cam_true.width, cam_true.height)
    cam, _, _ = cal.refine(start, spec.R, spec, border, dash, fit_k1=fit_k1)
    return cam


def simulate(cam_true: Camera, marks: pd.DataFrame, h_led_true: float = H_LED_M, noise_px: float = 0.3, n_frames: int = 90,
             place_sd_m: float = 0.003, seed: int = 0, spec: TrackSpec | None = None) -> pd.DataFrame:
    """Per-frame LED pixels of the LED sitting on each mark: the LED is `place_sd_m` (1 sd, per axis) away from the
    mark's nominal position (how well the plumb line / target puts it above the tape), at height `h_led_true`, seen by
    `cam_true`, with `noise_px` of centroid noise per frame."""
    spec = spec or TrackSpec()
    rng = np.random.default_rng(seed)
    xy = _marks_xy(marks, spec)
    rows = []
    for (_, m), x in zip(marks.iterrows(), xy):
        xl = x + rng.normal(0, place_sd_m, 2)
        uv = cam_true.project(np.array([[xl[0], xl[1], h_led_true]]))[0]
        U = uv[0] + rng.normal(0, noise_px, n_frames)
        V = uv[1] + rng.normal(0, noise_px, n_frames)
        rows.append(pd.DataFrame(dict(mark=m["mark"], u=U, v=V)))
    return pd.concat(rows, ignore_index=True)


SCENARIOS = {
    "ideal": dict(k1=0.0, h_true=H_LED_M, h_assumed=H_LED_M, fit_k1=False),
    "lens k1=-0.06 not modelled": dict(k1=-0.06, h_true=H_LED_M, h_assumed=H_LED_M, fit_k1=False),
    "lens k1=+0.07 not modelled": dict(k1=0.07, h_true=H_LED_M, h_assumed=H_LED_M, fit_k1=False),
    "lens k1=+0.07, k1 fitted": dict(k1=0.07, h_true=H_LED_M, h_assumed=H_LED_M, fit_k1=True),
    "LED 2 cm lower than assumed": dict(k1=0.0, h_true=H_LED_M - 0.02, h_assumed=H_LED_M, fit_k1=False),
    "LED 2 cm higher than assumed": dict(k1=0.0, h_true=H_LED_M + 0.02, h_assumed=H_LED_M, fit_k1=False),
}


def run_synthetic(cam_true: Camera | None = None, marks: pd.DataFrame | None = None, scenarios: dict | None = None,
                  noise_px: float = 0.3, feature_noise_px: float = 0.5, n_frames: int = 90, place_sd_m: float = 0.003,
                  seed: int = 0, criteria: dict | None = None) -> dict:
    """Run the analysis on synthetic data for each scenario: truth camera (with the scenario's lens distortion), a camera
    fitted from the design as the pipeline does, LED frames on the standard marks, `evaluate` / `summarise` /
    `acceptance`. Returns {scenario: dict(summary, acceptance, per_mark, camera_fit, truth)}."""
    spec = TrackSpec()
    base = cam_true or default_camera()
    marks = marks if marks is not None else standard_marks(spec)
    out = {}
    for name, sc in (scenarios or SCENARIOS).items():
        truth = Camera(base.f, base.cx, base.cy, base.R.copy(), base.t.copy(), base.width, base.height, k1=sc["k1"])
        fit = fit_camera_from_design(truth, spec, feature_noise_px, seed, fit_k1=sc["fit_k1"])
        px = simulate(truth, marks, sc["h_true"], noise_px, n_frames, place_sd_m, seed + 1, spec)
        pm = evaluate(px, marks, fit, sc["h_assumed"], spec)
        summ = summarise(pm, fit, sc["h_assumed"])
        out[name] = dict(summary=summ, acceptance=acceptance(summ, criteria), per_mark=pm, camera_fit=fit.to_dict(),
                         truth=dict(sc, camera_height_m=truth.height_above_floor))
    return out


def synthetic_markdown(res: dict) -> str:
    L = ["| scenario | d bias cm | d rms cm | d max cm | s rms cm | s max cm | err p95 cm | range-error slope | implied LED height m | pass |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in res.items():
        a, s = r["summary"]["all"], r["summary"]
        L.append(f"| {name} | {a['d_mean_m'] * 100:+.2f} | {a['d_rms_m'] * 100:.2f} | {a['d_max_m'] * 100:.2f} | {a['s_rms_m'] * 100:.2f} | "
                 f"{a['s_max_m'] * 100:.2f} | {a['err_p95_m'] * 100:.2f} | {s.get('range_error_slope_per_m', float('nan')):+.4f} | "
                 f"{s.get('implied_h_led_m', float('nan')):.3f} | {'yes' if r['acceptance']['pass'] else 'no'} |")
    return "\n".join(L)


# --------------------------------------------------------------------------------------
# Real data
# --------------------------------------------------------------------------------------


def load_camera(path: str, width: int | None = None) -> tuple[Camera, int | None]:
    """The camera of a video: metrics.json (calibration.camera, scaled to the video's resolution) or a calib/*.json /
    camera json (reference-size camera, scaled to `width` if given). Returns (camera, video width)."""
    d = json.load(open(path))
    if "calibration" in d:
        cam = Camera.from_dict(d["calibration"]["camera"])
        w = int(d["resolution"][0])
        return cam.scaled(w / cam.width), w
    cam = Camera.from_dict(d.get("camera", d))
    if width:
        cam = cam.scaled(width / cam.width)
    return cam, width


def pixels_from_frames(frames_path: str, marks: pd.DataFrame) -> pd.DataFrame:
    """The LED pixels in each mark's [t0_s, t1_s] window: frames.parquet / raw_detections.parquet / frames.csv. Frames
    flagged invalid (hand on the car, jump) are dropped when the table has the flag, else the detected ones are used."""
    f = pd.read_parquet(frames_path) if frames_path.endswith(".parquet") else pd.read_csv(frames_path)
    ok = f["detected"].astype(bool) if "detected" in f else pd.Series(True, index=f.index)
    if "occluded" in f:
        ok &= ~f["occluded"].astype(bool)
    if "jump" in f:
        ok &= ~f["jump"].astype(bool)
    f = f[ok]
    rows = []
    for _, m in marks.iterrows():
        sel = f[(f["t_video_s"] >= m["t0_s"]) & (f["t_video_s"] <= m["t1_s"])]
        rows.append(pd.DataFrame(dict(mark=m["mark"], u=sel["led_u_px"].to_numpy(), v=sel["led_v_px"].to_numpy())))
    return pd.concat(rows, ignore_index=True)


def evaluate_session(marks_csv: str, frames_path: str, calib_path: str, h_led: float = H_LED_M, width: int | None = None,
                     criteria: dict | None = None) -> dict:
    marks = pd.read_csv(marks_csv)
    cam, _ = load_camera(calib_path, width)
    px = pixels_from_frames(frames_path, marks)
    pm = evaluate(px, marks, cam, h_led)
    summ = summarise(pm, cam, h_led)
    return dict(per_mark=pm, summary=summ, acceptance=acceptance(summ, criteria), camera_height_m=float(cam.center[2]))


def per_mark_markdown(pm: pd.DataFrame) -> str:
    L = ["| mark | n | dist to camera m | err cm | ed cm | es cm | along sight cm | across cm | scatter cm |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in pm.iterrows():
        L.append(f"| {r['mark']} | {r['n']} | {r['dist_cam_m']:.2f} | {r['err_m'] * 100:.2f} | {r['ed_m'] * 100:+.2f} | {r['es_m'] * 100:+.2f} | "
                 f"{r['e_range_m'] * 100:+.2f} | {r['e_cross_m'] * 100:+.2f} | {r['scatter_m'] * 100:.2f} |")
    return "\n".join(L)


def cli(a) -> None:
    out_dir = a.out_dir
    if a.synthetic:
        res = run_synthetic(noise_px=a.noise_px, seed=a.seed)
        md = ["# Synthetic accuracy self-test", "",
              f"Truth camera: calibration of the 2026-10-17 11:38 placement (height {default_camera().height_above_floor:.2f} m); "
              f"12 standard marks; {a.noise_px} px LED noise, 90 frames per mark, 3 mm placement error per axis; camera fitted from "
              f"the design with calibrate.refine on features with 0.5 px noise. Proposed criteria: {DEFAULT_CRITERIA}", "",
              synthetic_markdown(res), "", "## Marks", "", marks_markdown(standard_marks())]
        print("\n".join(md))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            open(os.path.join(out_dir, "accuracy_synthetic.md"), "w").write("\n".join(md))
        return
    if not (a.marks and a.frames and a.calib):
        raise SystemExit("accuracy: give --synthetic, or --marks marks.csv --frames frames.parquet --calib metrics.json")
    r = evaluate_session(a.marks, a.frames, a.calib, a.h_led)
    s = r["summary"]
    print(per_mark_markdown(r["per_mark"]))
    print(json.dumps(cal._jsonable(dict(summary=s, acceptance=r["acceptance"])), indent=2))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        r["per_mark"].to_csv(os.path.join(out_dir, "accuracy_per_mark.csv"), index=False)
        json.dump(cal._jsonable(dict(summary=s, acceptance=r["acceptance"])), open(os.path.join(out_dir, "accuracy_summary.json"), "w"), indent=2)
