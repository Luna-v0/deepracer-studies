"""Sensitivity checks on processed videos, from the cached outputs (no video decoding, no re-tracking).

    realtrack check-distortion <video ...>   re-fit the camera from the cached background.png with the
        optional lens model (k1, k1 + k2, principal point) and compare with the pinhole fit: fit
        residuals, the straight-edge / lane-width / hold-out checks, and what the change does to the
        LED's (s, d) and to the per-attempt metrics (the cached raw_detections.parquet is projected
        again through each camera).
    realtrack check-offset <video ...>       the same for the LED -> car-centre offset (ASSUMED values).

Both write <out-dir>/distortion_check.{json,md} / offset_check.{json,md} (default runs/checks/).
The search mask of the tracking pass was built from the pinhole camera; it is generous (a band of
0.85 m + 25 px around the track), so the detections are taken as they are.
"""
from __future__ import annotations

import copy
import glob
import json
import math
import os

import cv2
import numpy as np
import pandas as pd

from . import calibrate as cal
from . import features as feat
from . import pipeline
from .geometry import Camera
from .trackmodel import TrackSpec

VARIANTS = {
    "pinhole": {},
    "pinhole-regated": {"_regate": True},  # the pinhole model refitted on the gated pixels (separates the gating from the lens terms)
    "k1": dict(fit_k1=True),
    "k1+k2": dict(fit_k1=True, fit_k2=True),
    "pp": dict(free_pp=True),
    "k1+pp": dict(fit_k1=True, free_pp=True),
    "k1+k2+pp": dict(fit_k1=True, fit_k2=True, free_pp=True),
}


def find_video_dir(runs_dir: str, name: str) -> str:
    hits = glob.glob(os.path.join(runs_dir, "*", name, "metrics.json"))
    if not hits:
        raise FileNotFoundError(f"no processed video {name} under {runs_dir}")
    return os.path.dirname(hits[0])


def load_video(runs_dir: str, name: str) -> dict:
    d = find_video_dir(runs_dir, name)
    summary = json.load(open(os.path.join(d, "metrics.json")))
    return dict(dir=d, name=name, summary=summary, raw=pd.read_parquet(os.path.join(d, "raw_detections.parquet")),
                bg=cv2.imread(os.path.join(d, "background.png")), cam=Camera.from_dict(summary["calibration"]["camera"]))


def project_frames(v: dict, cam: Camera, spec: TrackSpec, cfg: pipeline.Config | None = None):
    """The frame table and attempt scores of video `v` with its raw detections projected through `cam`
    (no telemetry: speed, jerk, departures, attempts only)."""
    cfg = cfg or pipeline.Config(telemetry=None)
    s = v["summary"]
    return pipeline.analyse(v["raw"], copy.deepcopy(s), cam, s["resolution"][0], s["resolution"][1], s["duration_s"],
                            spec, cfg, None, {})


# --------------------------------------------------------------------------------------
# Distortion
# --------------------------------------------------------------------------------------


def _fit_row(name, cam, R, info, st, val, cam0, spec, w, h):
    sd = info.get("param_sd", {}) if info else {}
    at_bound = []
    if abs(cam.k1) >= cal.K_BOUND - 0.01 or abs(cam.k2) >= cal.K_BOUND - 0.01:
        at_bound.append("k")
    if abs(cam.cx - cam0.cx) >= cal.PP_BOUND_FRAC * w - 1.0 or abs(cam.cy - cam0.cy) >= cal.PP_BOUND_FRAC * h - 1.0:
        at_bound.append("pp")
    ws = (val or {}).get("width_summary", {})
    ho = (val or {}).get("holdout_inner_line", {})
    stt = (val or {}).get("straightness", {})
    cmp = cal.compare_cameras(cam0, cam, R, spec)
    return dict(
        variant=name, k1=cam.k1, k2=cam.k2, dcx_px=cam.cx - cam0.cx, dcy_px=cam.cy - cam0.cy, f_px=cam.f,
        cam_height_m=cam.height_above_floor, sd=sd, cond=(info or {}).get("cond"), at_bound=at_bound,
        border_median_px=st["border_median_px"], border_p90_px=st["border_p90_px"],
        border_inlier_frac_3px=st["border_inlier_frac_3px"], dash_median_px=st["dash_median_px"],
        dash_max_px=st["dash_max_px"], dash_inliers_4px=st["dash_inliers_4px"],
        cost=(info or {}).get("cost"),
        lane_centres_near_m=ws.get("line_centres_near_m"), lane_centres_far_m=ws.get("line_centres_far_m"),
        lane_edges_near_m=ws.get("outer_edges_near_m"), lane_edges_far_m=ws.get("outer_edges_far_m"),
        straight_inner_rms_mm=(stt.get("straight_inner") or {}).get("rms_mm"),
        straight_outer_rms_mm=(stt.get("straight_outer") or {}).get("rms_mm"),
        holdout_inner_d_m=ho.get("measured_d_median_m"), holdout_near_m=ho.get("near_d_median_m"),
        holdout_far_m=ho.get("far_d_median_m"), holdout_max_shift_cm=(ho.get("max_shift_m") or 0.0) * 100,
        vs_pinhole_tile_mean_cm=cmp["mean_m"] * 100, vs_pinhole_tile_max_cm=cmp["max_m"] * 100)


def _segments(v, fr_base, cam_base, spec, sel):
    """Boolean masks of the frames in `sel`: near / far from the camera (lowest / highest third of the
    LED's ground distance to the camera) and image-inner / image-outer (lowest / highest third of the
    LED's distance from the image centre, as a fraction of the half-diagonal: the LED never gets
    farther than ~0.6 of it, the tile sits in the middle of the frame)."""
    C = cam_base.center
    dist = np.hypot(fr_base["x_m"].to_numpy() - C[0], fr_base["y_m"].to_numpy() - C[1])
    W, H = v["summary"]["resolution"]
    rn = np.hypot(fr_base["led_u_px"].to_numpy() / W - 0.5, fr_base["led_v_px"].to_numpy() / H - 0.5) / math.hypot(0.5, 0.5)
    if sel.sum() < 6:
        return {}, dist, rn
    lo, hi = np.nanpercentile(dist[sel], [100 / 3, 200 / 3])
    rlo, rhi = np.nanpercentile(rn[sel], [100 / 3, 200 / 3])
    seg = {"all": sel, "near": sel & (dist <= lo), "far": sel & (dist >= hi),
           "img-inner": sel & (rn <= rlo), "img-outer": sel & (rn >= rhi)}
    return seg, dist, rn


def _delta_stats(fr_a, fr_b, mask):
    n = int(mask.sum())
    if n == 0:
        return dict(n=0)
    dd = (fr_b["d_m"].to_numpy() - fr_a["d_m"].to_numpy())[mask]
    ds = (fr_b["s_m"].to_numpy() - fr_a["s_m"].to_numpy())[mask]
    dxy = np.hypot(fr_b["x_m"].to_numpy() - fr_a["x_m"].to_numpy(), fr_b["y_m"].to_numpy() - fr_a["y_m"].to_numpy())[mask]
    return dict(n=n, d_mean_signed_cm=float(np.mean(dd) * 100), d_abs_mean_cm=float(np.mean(np.abs(dd)) * 100),
                d_abs_max_cm=float(np.max(np.abs(dd)) * 100), s_abs_mean_cm=float(np.mean(np.abs(ds)) * 100),
                s_abs_max_cm=float(np.max(np.abs(ds)) * 100), xy_mean_cm=float(np.mean(dxy) * 100),
                xy_max_cm=float(np.max(dxy) * 100))


def _attempt_metrics(summary, ids=None):
    out = {}
    for a in summary["attempts"]:
        if a["drive"] and (ids is None or a["attempt"] in ids):
            out[a["attempt"]] = {k: a.get(k) for k in ("t0", "t1", "speed_mean_mps", "abs_d_mean_m", "abs_d_max_m", "jerk_rms_mps3",
                                                      "n_departures", "bend_clean", "completion", "d_at_corner_apex_m",
                                                      "direction", "s_min", "s_max")}
    return out


def led_effect(v, fr_base, sm_base, fr_var, sm_var, cam_base, spec):
    """Frame-by-frame and per-attempt difference between two projections of the same detections."""
    both = fr_base["valid"].to_numpy() & fr_var["valid"].to_numpy()
    drive_ids = {a["attempt"] for a in sm_base["attempts"] if a["drive"]}
    clean_ids = {a["attempt"] for a in sm_base["attempts"] if a.get("bend_clean")}
    in_drive = fr_base["attempt"].isin(drive_ids).to_numpy() & both
    in_clean = fr_base["attempt"].isin(clean_ids).to_numpy() & both
    out = dict(n_valid_base=int(fr_base["valid"].sum()), n_valid_var=int(fr_var["valid"].sum()), n_valid_both=int(both.sum()))
    for label, sel in (("drive_frames", in_drive), ("clean_pass_frames", in_clean)):
        seg, dist, rn = _segments(v, fr_base, cam_base, spec, sel)
        o = {k: _delta_stats(fr_base, fr_var, m) for k, m in seg.items()}
        if seg:
            o["near_far_distance_m"] = [float(np.nanpercentile(dist[sel], 100 / 3)), float(np.nanpercentile(dist[sel], 200 / 3))]
            o["image_radius_range"] = [float(np.nanmin(rn[sel])), float(np.nanmax(rn[sel]))]
        out[label] = o
    ab, av = _attempt_metrics(sm_base), _attempt_metrics(sm_var)
    rows = []
    for k, b in ab.items():
        cand = [(abs(a["t0"] - b["t0"]), j) for j, a in av.items()]
        j = min(cand)[1] if cand else None
        if j is None:
            continue
        a = av[j]
        rows.append(dict(attempt=k, clean=k in clean_ids, direction=b["direction"],
                         speed_mean_base=b["speed_mean_mps"], speed_mean_var=a["speed_mean_mps"],
                         abs_d_mean_base_cm=b["abs_d_mean_m"] * 100, abs_d_mean_var_cm=a["abs_d_mean_m"] * 100,
                         abs_d_max_base_cm=b["abs_d_max_m"] * 100, abs_d_max_var_cm=a["abs_d_max_m"] * 100,
                         jerk_rms_base=b["jerk_rms_mps3"], jerk_rms_var=a["jerk_rms_mps3"],
                         n_dep_base=b["n_departures"], n_dep_var=a["n_departures"],
                         bend_clean_base=b["bend_clean"], bend_clean_var=a["bend_clean"]))
    out["attempts"] = rows
    return out


def cross_residuals(v_fit_cam: Camera, v_other: dict, spec: TrackSpec) -> dict:
    """Residuals (px) of ANOTHER video's features (same placement) against a fitted camera, no refit."""
    F = feat.extract(v_other["bg"])
    st = cal.residual_stats(v_fit_cam, spec.R, spec, F)
    return {k: st[k] for k in ("border_median_px", "border_p90_px", "dash_median_px", "dash_inliers_4px")}


def distortion_check(v: dict, spec: TrackSpec, variants: dict | None = None, gate: bool = True,
                     effect_for=("k1", "k1+k2", "pp", "k1+pp", "k1+k2+pp")) -> dict:
    variants = variants or VARIANTS
    bg, cam0 = v["bg"], v["cam"]
    F = feat.extract(bg)
    w, h = cam0.width, cam0.height
    fits, cams = [], {}
    border = cal.inlier_border(cam0, spec.R, spec, F.border_px) if gate else F.border_px
    for name, kw in variants.items():
        if name == "pinhole":
            cam, R, info = cam0, spec.R, None
        else:
            kw = {k: v_ for k, v_ in kw.items() if not k.startswith("_")}
            cam, R, info = cal.refine(cam0, spec.R, spec, border, F.dash_centroids, **kw)
        st = cal.residual_stats(cam, R, spec, F)
        val = cal.validate(cam, R, spec, F, holdout_refit=True, fit_opts=kw or None)
        cams[name] = cam
        fits.append(_fit_row(name, cam, R, info, st, val, cam0, spec, w, h))
    fr0, sm0 = project_frames(v, cam0, spec)
    effects = {}
    for name in variants:
        if name == "pinhole" or name not in effect_for:
            continue
        fr1, sm1 = project_frames(v, cams[name], spec)
        effects[name] = led_effect(v, fr0, sm0, fr1, sm1, cam0, spec)
    return dict(video=v["name"], placement=v["summary"]["calibration"].get("placement"),
                resolution=v["summary"]["resolution"], fits=fits, effects=effects,
                n_border_px=int(len(F.border_px)), n_border_inliers=int(len(border)), n_dash=int(len(F.dash_centroids)),
                clean_attempts=[a["attempt"] for a in sm0["attempts"] if a.get("bend_clean")],
                _cams={k: c for k, c in cams.items()})


def _f(x, nd=2):
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def distortion_md(res: list[dict]) -> str:
    L = ["# Lens distortion check", "",
         "Camera re-fitted from each video's cached background with the optional lens model; pinhole = the camera "
         "the pipeline uses today. k1, k2: radial coefficients on normalised coordinates (x_d = x_n (1 + k1 r^2 + k2 r^4); "
         "k1 > 0 pincushion, < 0 barrel). dcx, dcy: principal point minus the image centre, px (at 1920 wide). "
         "`bound` marks a parameter pinned at its limit (|k| 0.5, pp 5 % of the image): it is not identified. The extended "
         "fits use the border pixels within 6 px of the pinhole fit (the others are not lines of the tile); the residual "
         "columns are measured on all pixels (median) so they compare with the pipeline's own numbers.", ""]
    for r in res:
        L += [f"## {r['video']}  (placement {r['placement']}, {r['resolution'][0]}x{r['resolution'][1]})", "",
              "| fit | k1 | k2 | dcx | dcy | f | border med px | border p90 | dash med px | dash max | lane centres near/far m | "
              "straight rms mm in/out | hold-out inner d m (near/far) | tile shift vs pinhole mean/max cm | at bound |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for f in r["fits"]:
            sd = f["sd"]
            L.append(f"| {f['variant']} | {f['k1']:+.3f} ({_f(sd.get('k1'), 3)}) | {f['k2']:+.3f} | {f['dcx_px']:+.0f} | {f['dcy_px']:+.0f} | "
                     f"{f['f_px']:.0f} | {_f(f['border_median_px'])} | {_f(f['border_p90_px'])} | {_f(f['dash_median_px'])} | "
                     f"{_f(f['dash_max_px'])} | {_f(f['lane_centres_near_m'], 4)} / {_f(f['lane_centres_far_m'], 4)} | "
                     f"{_f(f['straight_inner_rms_mm'], 1)} / {_f(f['straight_outer_rms_mm'], 1)} | "
                     f"{_f(f['holdout_inner_d_m'], 4)} ({_f(f['holdout_near_m'], 4)}/{_f(f['holdout_far_m'], 4)}) | "
                     f"{_f(f['vs_pinhole_tile_mean_cm'])} / {_f(f['vs_pinhole_tile_max_cm'])} | {','.join(f['at_bound']) or '-'} |")
        L += ["", "Change of the LED's (s, d) vs the pinhole camera (cm; frames valid in both):", "",
              "| fit | frames | segment | n | mean d signed | mean abs d | max abs d | mean abs s | max abs s | max xy |", "|---|---|---|---|---|---|---|---|---|---|"]
        for name, e in r["effects"].items():
            for label in ("drive_frames", "clean_pass_frames"):
                for seg in ("all", "near", "far", "img-inner", "img-outer"):
                    s = (e.get(label) or {}).get(seg)
                    if not s or not s.get("n"):
                        continue
                    L.append(f"| {name} | {label.split('_')[0]} | {seg} | {s['n']} | {s['d_mean_signed_cm']:+.2f} | {s['d_abs_mean_cm']:.2f} | "
                             f"{s['d_abs_max_cm']:.2f} | {s['s_abs_mean_cm']:.2f} | {s['s_abs_max_cm']:.2f} | {s['xy_max_cm']:.2f} |")
        L += ["", "Per drive attempt (base = pinhole): speed mean m/s, mean |d| cm, jerk rms m/s^3, departures, clean pass:", "",
              "| fit | attempt | clean | speed base -> var | mean abs d base -> var | jerk rms base -> var | departures | bend clean |", "|---|---|---|---|---|---|---|---|"]
        for name, e in r["effects"].items():
            for a in e["attempts"]:
                L.append(f"| {name} | {a['attempt']} | {'yes' if a['clean'] else ''} | {a['speed_mean_base']:.3f} -> {a['speed_mean_var']:.3f} | "
                         f"{a['abs_d_mean_base_cm']:.2f} -> {a['abs_d_mean_var_cm']:.2f} | {_f(a['jerk_rms_base'])} -> {_f(a['jerk_rms_var'])} | "
                         f"{a['n_dep_base']} -> {a['n_dep_var']} | {a['bend_clean_base']} -> {a['bend_clean_var']} |")
        L.append("")
    return "\n".join(L)


def run_distortion_check(videos: list[str], runs_dir: str, out_dir: str | None = None, print_md: bool = True) -> list[dict]:
    spec = TrackSpec()
    out_dir = out_dir or os.path.join(runs_dir, "checks")
    os.makedirs(out_dir, exist_ok=True)
    res = []
    loaded = {}
    for name in videos:
        v = load_video(runs_dir, name)
        loaded[name] = v
        r = distortion_check(v, spec)
        res.append(r)
    # same-placement cross check: a fit on one video against the features of another
    for r in res:
        r["cross_video"] = []
        for o in res:
            if o is r or not r["placement"] or r["placement"] != o["placement"]:
                continue
            row = dict(fit_on=r["video"], tested_on=o["video"])
            for name, cam in r["_cams"].items():
                row[name] = cross_residuals(cam, loaded[o["video"]], spec)
            r["cross_video"].append(row)
    for r in res:
        r.pop("_cams")
    json.dump(cal._jsonable(res), open(os.path.join(out_dir, "distortion_check.json"), "w"), indent=1)
    md = distortion_md(res)
    open(os.path.join(out_dir, "distortion_check.md"), "w").write(md)
    if print_md:
        print(md)
    return res


def distortion_survey(runs_dir: str, spec: TrackSpec | None = None, quality=("good",)) -> list[dict]:
    """k1 (and k1 + k2) fitted to every well-registered video on its own, from its cached background:
    is the coefficient the same in placements that share a lens? One row per video."""
    spec = spec or TrackSpec()
    rows = []
    for mp in sorted(glob.glob(os.path.join(runs_dir, "*", "*", "metrics.json"))):
        m = json.load(open(mp))
        if m.get("status") != "ok" or m["calibration"]["quality"] not in quality:
            continue
        d = os.path.dirname(mp)
        bg = cv2.imread(os.path.join(d, "background.png"))
        cam0 = Camera.from_dict(m["calibration"]["camera"])
        if bg is None or cam0.width != bg.shape[1]:
            continue
        F = feat.extract(bg)
        border = cal.inlier_border(cam0, spec.R, spec, F.border_px)
        st0 = cal.residual_stats(cam0, spec.R, spec, F)
        row = dict(video=m["name"], placement=m["calibration"].get("placement"), resolution=m["resolution"], f_pinhole=cam0.f,
                   border_median_pinhole=st0["border_median_px"], dash_median_pinhole=st0["dash_median_px"],
                   inlier_frac=len(border) / max(1, len(F.border_px)))
        camg, _, _ = cal.refine(cam0, spec.R, spec, border, F.dash_centroids)
        stg = cal.residual_stats(camg, spec.R, spec, F)
        row["pinhole_regated"] = dict(border_median_px=stg["border_median_px"], dash_median_px=stg["dash_median_px"])
        for name, kw in (("k1", dict(fit_k1=True)), ("k1+k2", dict(fit_k1=True, fit_k2=True))):
            cam, R, info = cal.refine(cam0, spec.R, spec, border, F.dash_centroids, **kw)
            st = cal.residual_stats(cam, R, spec, F)
            cmp = cal.compare_cameras(cam0, cam, R, spec)
            row[name] = dict(k1=cam.k1, k2=cam.k2, f=cam.f, border_median_px=st["border_median_px"], dash_median_px=st["dash_median_px"],
                             tile_mean_cm=cmp["mean_m"] * 100, tile_max_cm=cmp["max_m"] * 100,
                             at_bound=bool(abs(cam.k1) >= cal.K_BOUND - 0.01 or abs(cam.k2) >= cal.K_BOUND - 0.01))
        rows.append(row)
    return rows


def run_distortion_survey(runs_dir: str, out_dir: str | None = None, print_md: bool = True) -> list[dict]:
    out_dir = out_dir or os.path.join(runs_dir, "checks")
    os.makedirs(out_dir, exist_ok=True)
    rows = distortion_survey(runs_dir)
    json.dump(cal._jsonable(rows), open(os.path.join(out_dir, "distortion_survey.json"), "w"), indent=1)
    L = ["# k1 fitted video by video (pinhole border-pixel gate 6 px)", "",
         "| video | placement | res | f pinhole | border med px: pinhole / pinhole re-fitted on the gated pixels / k1 | dash med px: pinhole / re-fitted / k1 | k1 | k1+k2: k1, k2 | tile change mean/max cm (k1) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        k = r["k1"]
        kk = r["k1+k2"]
        L.append(f"| {r['video']} | {r['placement']} | {r['resolution'][0]}x{r['resolution'][1]} | {r['f_pinhole']:.0f} | "
                 f"{r['border_median_pinhole']:.2f} / {r['pinhole_regated']['border_median_px']:.2f} / {k['border_median_px']:.2f} | "
                 f"{r['dash_median_pinhole']:.2f} / {r['pinhole_regated']['dash_median_px']:.2f} / {k['dash_median_px']:.2f} | "
                 f"{k['k1']:+.3f}{' (bound)' if k['at_bound'] else ''} | {kk['k1']:+.3f}, {kk['k2']:+.3f}{' (bound)' if kk['at_bound'] else ''} | "
                 f"{k['tile_mean_cm']:.2f} / {k['tile_max_cm']:.2f} |")
    md = "\n".join(L)
    open(os.path.join(out_dir, "distortion_survey.md"), "w").write(md)
    if print_md:
        print(md)
    return rows


def joint_intrinsics(runs_dir: str, videos: list[str], shared=("k1",), spec: TrackSpec | None = None) -> dict:
    """ONE lens model for several placements of the same camera mode: k1 (and k2 / the principal point when asked for)
    shared, the focal length and pose free per placement. One view of the planar track cannot identify the principal
    point (f, pose and pp are 9 unknowns for the 8 numbers of a homography); several views from different poses can.
    `shared` is a subset of ("k1", "k2", "pp")."""
    from scipy.optimize import least_squares
    spec = spec or TrackSpec()
    V = []
    for name in videos:
        v = load_video(runs_dir, name)
        F = feat.extract(v["bg"])
        cam0 = v["cam"]
        V.append(dict(name=name, cam0=cam0, F=F, border=cal.inlier_border(cam0, spec.R, spec, F.border_px)[::2], dash=F.dash_centroids))
    n_sh = int("k1" in shared) + int("k2" in shared) + 2 * int("pp" in shared)
    p0 = np.concatenate([np.zeros(n_sh)] + [np.r_[v["cam0"].params()] for v in V])

    def cams(p):
        sh, i = {}, 0
        for key in ("k1", "k2"):
            if key in shared:
                sh[key], i = p[i], i + 1
        dcx = dcy = 0.0
        if "pp" in shared:
            dcx, dcy, i = p[i], p[i + 1], i + 2
        out = []
        for j, v in enumerate(V):
            q = p[n_sh + 7 * j: n_sh + 7 * (j + 1)]
            out.append(Camera.from_params(q, v["cam0"].cx + dcx, v["cam0"].cy + dcy, v["cam0"].width, v["cam0"].height,
                                          k1=sh.get("k1", 0.0), k2=sh.get("k2", 0.0)))
        return out

    def fun(p):
        r = [cal.model_residuals(c, spec.R, spec, v["border"], v["dash"]) for c, v in zip(cams(p), V)]
        pen = [max(0.0, 0.2 - c.center[2]) * 1e3 for c in cams(p)]
        return np.concatenate(r + [np.array(pen)])

    sol = least_squares(fun, p0, loss="soft_l1", f_scale=3.0, x_scale="jac", max_nfev=200)
    fitted = cams(sol.x)
    rows = []
    for v, c in zip(V, fitted):
        st = cal.residual_stats(c, spec.R, spec, v["F"])
        st0 = cal.residual_stats(v["cam0"], spec.R, spec, v["F"])
        solo, _, _ = cal.refine(v["cam0"], spec.R, spec, v["border"], v["dash"], fit_k1=True)
        sts = cal.residual_stats(solo, spec.R, spec, v["F"])
        cmp = cal.compare_cameras(v["cam0"], c, spec.R, spec)
        rows.append(dict(video=v["name"], f_px=c.f, f_pinhole=v["cam0"].f, height_m=c.height_above_floor,
                         border_median_pinhole=st0["border_median_px"], border_median_joint=st["border_median_px"], border_median_own_k1=sts["border_median_px"],
                         dash_median_pinhole=st0["dash_median_px"], dash_median_joint=st["dash_median_px"], dash_median_own_k1=sts["dash_median_px"],
                         own_k1=solo.k1, tile_change_mean_cm=cmp["mean_m"] * 100, tile_change_max_cm=cmp["max_m"] * 100))
    c0 = fitted[0]
    out = dict(videos=videos, shared=list(shared), k1=c0.k1, k2=c0.k2, dcx_px=c0.cx - V[0]["cam0"].cx, dcy_px=c0.cy - V[0]["cam0"].cy,
               success=bool(sol.success), cost=float(sol.cost), rows=rows)
    try:
        J = sol.jac
        s2 = float(np.median(np.abs(sol.fun)) / 0.6745) ** 2
        sd = np.sqrt(np.clip(np.diag(np.linalg.pinv(J.T @ J) * s2), 0, None))
        out["shared_sd"] = [float(x) for x in sd[:n_sh]]
        out["shared_names"] = [n for n, on in (("k1", "k1" in shared), ("k2", "k2" in shared), ("dcx", "pp" in shared), ("dcy", "pp" in shared)) if on]
    except Exception:  # noqa: BLE001
        pass
    return out


def run_joint(runs_dir: str, videos: list[str], out_dir: str | None = None, print_md: bool = True) -> dict:
    out_dir = out_dir or os.path.join(runs_dir, "checks")
    os.makedirs(out_dir, exist_ok=True)
    res = {}
    L = ["# Joint intrinsics over several placements", "",
         "k1 / pp shared by the placements, f and pose per placement, border pixels within 6 px of each pinhole fit. "
         "`own k1` = the same placement fitted alone.", ""]
    for label, shared in (("k1", ("k1",)), ("k1+k2", ("k1", "k2")), ("pp", ("pp",)), ("k1+pp", ("k1", "pp")), ("k1+k2+pp", ("k1", "k2", "pp"))):
        r = joint_intrinsics(runs_dir, videos, shared)
        res[label] = r
        sd = dict(zip(r.get("shared_names", []), r.get("shared_sd", [])))
        L += [f"## shared {label}: k1 = {r['k1']:+.3f}" + (f" ({sd['k1']:.3f})" if "k1" in sd else "") + f", k2 = {r['k2']:+.3f}, pp offset = ({r['dcx_px']:+.1f}, {r['dcy_px']:+.1f}) px", "",
              "| video | f pinhole -> joint | border med px: pinhole / joint / own k1 | dash med px: pinhole / joint / own k1 | own k1 | tile change mean/max cm |", "|---|---|---|---|---|---|"]
        for x in r["rows"]:
            L.append(f"| {x['video']} | {x['f_pinhole']:.0f} -> {x['f_px']:.0f} | {x['border_median_pinhole']:.2f} / {x['border_median_joint']:.2f} / {x['border_median_own_k1']:.2f} | "
                     f"{x['dash_median_pinhole']:.2f} / {x['dash_median_joint']:.2f} / {x['dash_median_own_k1']:.2f} | {x['own_k1']:+.3f} | {x['tile_change_mean_cm']:.2f} / {x['tile_change_max_cm']:.2f} |")
        L.append("")
    json.dump(cal._jsonable(res), open(os.path.join(out_dir, "distortion_joint.json"), "w"), indent=1)
    md = "\n".join(L)
    open(os.path.join(out_dir, "distortion_joint.md"), "w").write(md)
    if print_md:
        print(md)
    return res


# --------------------------------------------------------------------------------------
# LED -> car-centre offset
# --------------------------------------------------------------------------------------


def offset_check(v: dict, spec: TrackSpec, offsets=(0.10, 0.15), lateral: float = 0.0) -> dict:
    cam = v["cam"]
    fr0, sm0 = project_frames(v, cam, spec)
    valid = fr0["valid"].to_numpy()
    drive_ids = {a["attempt"] for a in sm0["attempts"] if a["drive"]}
    in_drive = fr0["attempt"].isin(drive_ids).to_numpy() & valid
    arc = fr0["s_m"].to_numpy() >= -spec.arc_len
    res = dict(video=v["name"], base=_attempt_metrics(sm0), n_drive_valid_frames=int(in_drive.sum()), offsets={})
    for off in offsets:
        cfg = pipeline.Config(telemetry=None, ref_offset_long_m=off, ref_offset_lat_m=lateral)
        fr1, sm1 = project_frames(v, cam, spec, cfg)
        applied = fr1["ref_offset_applied"].to_numpy()
        d0, d1 = fr0["d_m"].to_numpy(), fr1["d_ref_m"].to_numpy()
        s0, s1 = fr0["s_m"].to_numpy(), fr1["s_ref_m"].to_numpy()
        xy = np.hypot(fr1["x_ref_m"].to_numpy() - fr0["x_m"].to_numpy(), fr1["y_ref_m"].to_numpy() - fr0["y_m"].to_numpy())
        rows = {}
        for label, m in (("all drive frames", in_drive), ("arc", in_drive & arc), ("straight", in_drive & ~arc),
                         ("arc, heading defined", in_drive & arc & applied)):
            if m.sum() == 0:
                continue
            dd, ds = (d1 - d0)[m], (s1 - s0)[m]
            rows[label] = dict(n=int(m.sum()), d_mean_signed_cm=float(np.mean(dd) * 100), d_abs_mean_cm=float(np.mean(np.abs(dd)) * 100),
                               d_abs_max_cm=float(np.max(np.abs(dd)) * 100), s_mean_signed_cm=float(np.mean(ds) * 100),
                               s_abs_max_cm=float(np.max(np.abs(ds)) * 100), xy_mean_cm=float(np.mean(xy[m]) * 100))
        lim = spec.off_track_d
        flips_on = int(np.sum(in_drive & (np.abs(d0) <= lim) & (np.abs(d1) > lim)))
        flips_off = int(np.sum(in_drive & (np.abs(d0) > lim) & (np.abs(d1) <= lim)))
        att = []
        a1 = _attempt_metrics(sm1)
        for k, b in res["base"].items():
            cand = [(abs(a["t0"] - b["t0"]), j) for j, a in a1.items()]
            j = min(cand)[1]
            a = a1[j]
            att.append(dict(attempt=k, direction=b["direction"], abs_d_mean_base_cm=b["abs_d_mean_m"] * 100,
                            abs_d_mean_ref_cm=a["abs_d_mean_m"] * 100, abs_d_max_base_cm=b["abs_d_max_m"] * 100,
                            abs_d_max_ref_cm=a["abs_d_max_m"] * 100, n_dep_base=b["n_departures"], n_dep_ref=a["n_departures"],
                            bend_clean_base=b["bend_clean"], bend_clean_ref=a["bend_clean"],
                            completion_base=b["completion"], completion_ref=a["completion"],
                            d_apex_base_cm=None if b["d_at_corner_apex_m"] is None else b["d_at_corner_apex_m"] * 100,
                            d_apex_ref_cm=None if a["d_at_corner_apex_m"] is None else a["d_at_corner_apex_m"] * 100))
        res["offsets"][f"{off:.2f}"] = dict(
            long_m=off, lat_m=lateral, label="ASSUMED, not measured", frames=rows, flips_into_off_track=flips_on,
            flips_out_of_off_track=flips_off, tangent_estimate_cm=off ** 2 / (2 * spec.R) * 100, attempts=att,
            speed_mean_unchanged=bool(np.allclose(fr0["speed_mps"].fillna(0), fr1["speed_mps"].fillna(0))))
    return res


def offset_md(res: list[dict]) -> str:
    L = ["# LED -> car-centre offset check (ASSUMED offsets, not measured)", "",
         "Reference point = LED + L along the heading (heading from the LED velocity; the LED position is kept where the speed is "
         "below 0.15 m/s). The LED is at the rear of the car, so L > 0 moves the point toward the car centre. "
         "`tangent` = L^2 / (2 R): the change in d if the heading were exactly tangent to a circle of the arc's radius.", ""]
    for r in res:
        L += [f"## {r['video']}  ({r['n_drive_valid_frames']} valid drive frames)", ""]
        for key, o in r["offsets"].items():
            L += [f"### L = {o['long_m']:.2f} m ({o['label']}); tangent estimate {o['tangent_estimate_cm']:.2f} cm; frames flipping into / out of "
                  f"the off-track state: {o['flips_into_off_track']} / {o['flips_out_of_off_track']}", "",
                  "| frames | n | mean d change (signed) cm | mean abs d change cm | max abs d change cm | mean s change cm | max abs s change cm |", "|---|---|---|---|---|---|---|"]
            for lab, s in o["frames"].items():
                L.append(f"| {lab} | {s['n']} | {s['d_mean_signed_cm']:+.2f} | {s['d_abs_mean_cm']:.2f} | {s['d_abs_max_cm']:.2f} | "
                         f"{s['s_mean_signed_cm']:+.2f} | {s['s_abs_max_cm']:.2f} |")
            L += ["", "| attempt | dir | mean abs d cm base -> ref | max abs d cm | departures | bend clean | completion | d at apex cm |", "|---|---|---|---|---|---|---|---|"]
            for a in o["attempts"]:
                ap = "-" if a["d_apex_base_cm"] is None or a["d_apex_ref_cm"] is None else f"{a['d_apex_base_cm']:+.1f} -> {a['d_apex_ref_cm']:+.1f}"
                L.append(f"| {a['attempt']} | {a['direction']} | {a['abs_d_mean_base_cm']:.2f} -> {a['abs_d_mean_ref_cm']:.2f} | "
                         f"{a['abs_d_max_base_cm']:.1f} -> {a['abs_d_max_ref_cm']:.1f} | {a['n_dep_base']} -> {a['n_dep_ref']} | "
                         f"{a['bend_clean_base']} -> {a['bend_clean_ref']} | {a['completion_base']} -> {a['completion_ref']} | {ap} |")
            L.append("")
    return "\n".join(L)


def run_offset_check(videos: list[str], runs_dir: str, offsets=(0.10, 0.15), out_dir: str | None = None, print_md: bool = True):
    spec = TrackSpec()
    out_dir = out_dir or os.path.join(runs_dir, "checks")
    os.makedirs(out_dir, exist_ok=True)
    res = [offset_check(load_video(runs_dir, n), spec, offsets) for n in videos]
    json.dump(cal._jsonable(res), open(os.path.join(out_dir, "offset_check.json"), "w"), indent=1)
    md = offset_md(res)
    open(os.path.join(out_dir, "offset_check.md"), "w").write(md)
    if print_md:
        print(md)
    return res


# --------------------------------------------------------------------------------------
# Footprint on / off-track test vs the LED point rule
# --------------------------------------------------------------------------------------


def _overlap(a0, a1, runs, t):
    return any(t[b] >= a0 and t[a] <= a1 for a, b in runs)


def score_rules(fr: pd.DataFrame, sm: dict, fp, spec: TrackSpec, heading: np.ndarray | None = None,
                ref_offset_set: bool = False, max_hold_s: float | None = None, video: str = "") -> list[dict]:
    """Per DRIVE attempt: the LED point rule (|d| > 0.27 m for >= 0.15 s, as attempts.py) next to the footprint rule `fp`
    (footprint.Footprint) on the same frames. `heading` overrides the frame table's smoothed heading (noise sweeps)."""
    from . import attempts as att
    from . import footprint as fpm
    t = fr["t_video_s"].to_numpy(float)
    valid = fr["valid"].to_numpy(bool)
    attempt = fr["attempt"].to_numpy(int)
    ref = "_ref" if "d_ref_m" in fr else ""
    xy = np.column_stack([fr[f"x{ref}_m"].to_numpy(float), fr[f"y{ref}_m"].to_numpy(float)])
    d = fr[f"d{ref}_m"].to_numpy(float)
    hd = fr["heading_rad"].to_numpy(float) if heading is None else heading
    ev = fpm.evaluate(xy, hd, valid, attempt, spec, fp, ref_offset_set, max_hold_s, t)
    rows = []
    for a in sm["attempts"]:
        if not a["drive"]:
            continue
        sel = np.flatnonzero((attempt == a["attempt"]) & valid)
        tv = t[sel]
        led_runs = att._runs(np.abs(d[sel]) > spec.off_track_d, tv, att.DEP_MIN_S)
        fp_runs = att._runs(ev["off"][sel], tv, att.DEP_MIN_S)
        led_first = float(tv[led_runs[0][0]]) if led_runs else None
        fp_first = float(tv[fp_runs[0][0]]) if fp_runs else None
        rows.append(dict(
            video=video, attempt=a["attempt"], direction=a.get("direction"), n_valid=int(len(sel)),
            led_dep=len(led_runs), fp_dep=len(fp_runs), led_first_t=led_first, fp_first_t=fp_first,
            lead_s=(led_first - fp_first) if (led_first is not None and fp_first is not None) else None,
            led_max_abs_d=float(np.nanmax(np.abs(d[sel]))) if len(sel) else None,
            fp_max_abs_d=float(np.nanmax(ev["max_abs_d"][sel])) if np.isfinite(ev["max_abs_d"][sel]).any() else None,
            fp_off_frames=int(ev["off"][sel].sum()), nohead_frames=int((ev["src"][sel] == 0).sum()),
            held_frames=int((ev["src"][sel] == 2).sum()),
            led_events=[dict(t=float(tv[x]), t_end=float(tv[y]), s=float(fr["s_m"].to_numpy()[sel][x]),
                             d_max=float(d[sel][x:y + 1][np.argmax(np.abs(d[sel][x:y + 1]))]),
                             confirmed=_overlap(tv[x], tv[y], fp_runs, tv)) for x, y in led_runs],
            fp_events=[dict(t=float(tv[x]), t_end=float(tv[y]), s=float(fr["s_m"].to_numpy()[sel][x]),
                            corner=str(fpm.worst_name(ev["worst"][sel][x:y + 1][np.argmax(ev["max_abs_d"][sel][x:y + 1])][None])[0]),
                            max_abs_d=float(np.nanmax(ev["max_abs_d"][sel][x:y + 1])),
                            led_flagged=_overlap(tv[x], tv[y], led_runs, tv)) for x, y in fp_runs]))
    return rows


def summarise_rules(rows: list[dict]) -> dict:
    n = len(rows)
    led = [r for r in rows if r["led_dep"]]
    fpd = [r for r in rows if r["fp_dep"]]
    both = [r for r in rows if r["led_dep"] and r["fp_dep"]]
    leads = np.array([r["lead_s"] for r in both if r["lead_s"] is not None])
    ev_led = [e for r in rows for e in r["led_events"]]
    ev_fp = [e for r in rows for e in r["fp_events"]]
    return dict(
        n_drive_attempts=n, led_departure_attempts=len(led), footprint_departure_attempts=len(fpd), both=len(both),
        led_only=len(led) - len(both), footprint_only=len(fpd) - len(both), status_changes=len(led) + len(fpd) - 2 * len(both),
        n_led_events=len(ev_led), led_events_confirmed=sum(e["confirmed"] for e in ev_led),
        n_footprint_events=len(ev_fp), footprint_events_without_led=sum(not e["led_flagged"] for e in ev_fp),
        lead_s_median=float(np.median(leads)) if len(leads) else None, lead_s_mean=float(np.mean(leads)) if len(leads) else None,
        lead_s_min=float(leads.min()) if len(leads) else None, lead_s_max=float(leads.max()) if len(leads) else None,
        n_lead=int(len(leads)),
        nohead_frame_frac=float(sum(r["nohead_frames"] for r in rows) / max(1, sum(r["n_valid"] for r in rows))),
        held_frame_frac=float(sum(r["held_frames"] for r in rows) / max(1, sum(r["n_valid"] for r in rows))))


def footprint_sweep(cache: list[dict], spec: TrackSpec, n_seeds: int = 20) -> list[dict]:
    """One-at-a-time sensitivity of the attempt-level decisions to the footprint dimensions, the LED position, the tested points,
    the limit, and noise on the heading (Gaussian, per frame, `n_seeds` draws)."""
    from . import footprint as fpm
    base = fpm.Footprint(anchor="rear")
    variants = [("baseline: L 0.324, W 0.196, LED at the rear edge, body corners, outer edge 0.37", base, {}),
                ("length 0.28", fpm.Footprint(length_m=0.28, anchor="rear"), {}),
                ("length 0.36", fpm.Footprint(length_m=0.36, anchor="rear"), {}),
                ("width 0.18", fpm.Footprint(width_m=0.18, anchor="rear"), {}),
                ("width 0.22", fpm.Footprint(width_m=0.22, anchor="rear"), {}),
                ("LED 0.03 m in front of the rear edge", fpm.Footprint(anchor="rear", rear_shift_m=0.03), {}),
                ("LED 0.06 m in front of the rear edge", fpm.Footprint(anchor="rear", rear_shift_m=0.06), {}),
                ("reference point = car centre (anchor centre)", fpm.Footprint(anchor="centre"), dict(ref_offset_set=True)),
                ("outer wheel contact points instead of body corners", fpm.Footprint(anchor="rear", points="wheels"), {}),
                ("limit = line centre 0.35", fpm.Footprint(anchor="rear", limit="centre"), {}),
                ("heading held for at most 0.5 s", base, dict(max_hold_s=0.5)),
                ("no held heading (frames below 0.15 m/s untested)", base, dict(max_hold_s=0.0))]
    out = []
    for name, fp, kw in variants:
        rows = [r for c in cache for r in score_rules(c["fr"], c["sm"], fp, spec, video=c["name"], **kw)]
        out.append(dict(variant=name, **summarise_rules(rows)))
    for sd in (3.0, 6.0, 10.0):
        runs = []
        for seed in range(n_seeds):
            rng = np.random.default_rng(seed)
            rows = []
            for c in cache:
                h = c["fr"]["heading_rad"].to_numpy(float)
                hn = h + np.where(np.isfinite(h), rng.normal(0, np.radians(sd), len(h)), 0.0)
                rows += score_rules(c["fr"], c["sm"], base, spec, heading=hn, video=c["name"])
            runs.append(summarise_rules(rows))
        agg = dict(variant=f"heading noise {sd:.0f} deg (1 sd per frame, {n_seeds} draws): mean [min, max]")
        for k in ("footprint_departure_attempts", "status_changes", "led_events_confirmed", "footprint_only", "led_only"):
            v = np.array([r[k] for r in runs], float)
            agg[k] = f"{v.mean():.1f} [{v.min():.0f}, {v.max():.0f}]"
        leads = np.array([r["lead_s_median"] for r in runs if r["lead_s_median"] is not None])
        agg["lead_s_median"] = f"{np.mean(leads):.2f} [{leads.min():.2f}, {leads.max():.2f}]" if len(leads) else None
        agg["n_drive_attempts"] = runs[0]["n_drive_attempts"]
        agg["n_led_events"] = runs[0]["n_led_events"]
        out.append(agg)
    return out


def footprint_md(res: dict) -> str:
    L = ["# Footprint on / off-track test vs the LED point rule", "",
         "LED rule: |d| of the reference point > 0.27 m for >= 0.15 s (attempts.py). Footprint rule: any corner of the car rectangle "
         f"({res['footprint']['length_m']:.3f} x {res['footprint']['width_m']:.3f} m, body corners, LED at the rear edge) beyond |d| "
         f"{res['footprint']['limit_m']:.2f} (outer edge of the white line) for >= 0.15 s, oriented by the smoothed LED-velocity heading "
         "(the last valid heading is held below 0.15 m/s). Dimensions: URDF / mesh assets of the DeepRacer Evo, not measured on the lab car.", ""]
    s = res["all"]["summary"]
    L += ["## All scored (drive) attempts", "",
          f"- {s['n_drive_attempts']} drive attempts in {res['all']['n_videos']} videos; LED rule flags {s['led_departure_attempts']}, footprint rule "
          f"{s['footprint_departure_attempts']} (both {s['both']}, LED only {s['led_only']}, footprint only {s['footprint_only']}): "
          f"{s['status_changes']} attempts change status.",
          f"- LED departure events: {s['n_led_events']}, confirmed by a footprint departure: {s['led_events_confirmed']}; footprint events: "
          f"{s['n_footprint_events']}, of which without an LED departure: {s['footprint_events_without_led']}.",
          f"- first crossing, footprint earlier than LED, attempts with both (n = {s['n_lead']}): median {s['lead_s_median']}, mean {s['lead_s_mean']}, "
          f"min {s['lead_s_min']}, max {s['lead_s_max']} s.",
          f"- frames with no heading: {s['nohead_frame_frac'] * 100:.1f} %, with a held heading: {s['held_frame_frac'] * 100:.1f} % of the valid frames in drive attempts.", ""]
    L += ["## Attempts where the two rules differ or either flags a departure", "",
          "| video | attempt | dir | LED dep | footprint dep | LED first t | footprint first t | lead s | LED max abs d | footprint max abs d | corner |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["all"]["rows"]:
        if r["led_dep"] or r["fp_dep"]:
            c = r["fp_events"][0]["corner"] if r["fp_events"] else "-"
            f = lambda x, nd=2: "-" if x is None else f"{x:.{nd}f}"
            L.append(f"| {r['video']} | {r['attempt']} | {r['direction']} | {r['led_dep']} | {r['fp_dep']} | {f(r['led_first_t'])} | {f(r['fp_first_t'])} | "
                     f"{f(r['lead_s'])} | {f(r['led_max_abs_d'], 3)} | {f(r['fp_max_abs_d'], 3)} | {c} |")
    L += ["", "## LED departure events and whether the footprint rule confirms them", "",
          "| video | attempt | t | s | d max | footprint confirms |", "|---|---|---|---|---|---|"]
    for r in res["all"]["rows"]:
        for e in r["led_events"]:
            L.append(f"| {r['video']} | {r['attempt']} | {e['t']:.2f} | {e['s']:+.2f} | {e['d_max']:+.3f} | {'yes' if e['confirmed'] else 'NO'} |")
    if res.get("focus"):
        L += ["", "## The four videos R21 R22 R23 R32", "", "| video | drive attempts | LED dep | footprint dep | status changes | footprint max abs d per attempt (LED max) |", "|---|---|---|---|---|---|"]
        for name, f in res["focus"].items():
            ss = f["summary"]
            per = ", ".join(f"{r['fp_max_abs_d']:.3f} ({r['led_max_abs_d']:.3f})" for r in f["rows"])
            L.append(f"| {name} | {ss['n_drive_attempts']} | {ss['led_departure_attempts']} | {ss['footprint_departure_attempts']} | {ss['status_changes']} | {per} |")
    if res.get("sweep"):
        L += ["", "## Sensitivity (all drive attempts)", "",
              "| variant | footprint dep attempts | status changes vs LED | LED events confirmed | footprint only | LED only | median lead s |", "|---|---|---|---|---|---|---|"]
        for v in res["sweep"]:
            ls = v["lead_s_median"]
            ls = ls if isinstance(ls, str) else ("-" if ls is None else f"{ls:.2f}")
            L.append(f"| {v['variant']} | {v['footprint_departure_attempts']} | {v['status_changes']} | {v['led_events_confirmed']} / {v['n_led_events']} | "
                     f"{v['footprint_only']} | {v['led_only']} | {ls} |")
    return "\n".join(L)


def run_footprint_check(videos: list[str] | None, runs_dir: str, out_dir: str | None = None, sweep: bool = True, print_md: bool = True,
                        focus=("20261017_112927", "20261017_113344", "20261017_113815", "20261017_121318")) -> dict:
    from . import footprint as fpm
    spec = TrackSpec()
    out_dir = out_dir or os.path.join(runs_dir, "checks")
    os.makedirs(out_dir, exist_ok=True)
    names = videos or [os.path.basename(os.path.dirname(p)) for p in sorted(glob.glob(os.path.join(runs_dir, "*", "*", "metrics.json")))
                       if json.load(open(p)).get("status") == "ok"]
    base = fpm.Footprint(anchor="rear")
    cache = []
    for n in names:
        v = load_video(runs_dir, n)
        fr, sm = project_frames(v, v["cam"], spec)
        cache.append(dict(name=n, fr=fr, sm=sm))
    rows = [r for c in cache for r in score_rules(c["fr"], c["sm"], base, spec, video=c["name"])]
    res = dict(footprint=dict(base.to_dict(), limit_m=base.limit_m(spec)), all=dict(rows=rows, summary=summarise_rules(rows), n_videos=len(cache)))
    res["focus"] = {c["name"]: dict(rows=[r for r in rows if r["video"] == c["name"]],
                                     summary=summarise_rules([r for r in rows if r["video"] == c["name"]])) for c in cache if c["name"] in focus}
    if sweep:
        res["sweep"] = footprint_sweep(cache, spec)
    json.dump(cal._jsonable(res), open(os.path.join(out_dir, "footprint_check.json"), "w"), indent=1)
    md = footprint_md(res)
    open(os.path.join(out_dir, "footprint_check.md"), "w").write(md)
    if print_md:
        print(md)
    return res
