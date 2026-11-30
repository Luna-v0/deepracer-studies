"""realtrack command line.

    realtrack ingest <video_dir> --telemetry <runs_dir> [--models models.json] [--jobs 3]
    realtrack leaderboard [--out runs/]
    realtrack calibrate <video_or_image> [--clicks file.clicks.json] [--distortion k1|k1k2] [--free-pp]
    realtrack sections [--out runs/] [--section-width 0.5] [--refresh] [--show VIDEO ...]
    realtrack check-distortion <video ...> [--out-dir DIR]        (re-fit with / without lens distortion)
    realtrack check-offset <video ...> --offsets 0.10 0.15        (effect of the LED -> car-centre offset)
    realtrack check-footprint [video ...]                         (footprint on/off-track test vs the LED point rule)
    realtrack accuracy --synthetic | --marks marks.csv --frames frames.parquet --calib calib.json
    realtrack pick <video_or_image> [--out file.clicks.json]
    realtrack twin [--out twin/]
    realtrack sysid --telemetry <runs_dir> [--out runs/] [--h-led-alt 0.06 0.12]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from . import attempts as att
from . import pipeline, sections
from .geometry import H_LED_ALT_M, H_LED_M


def _cfg(a) -> pipeline.Config:
    c = pipeline.Config()
    if a.out:
        c.out = a.out
    if getattr(a, "calib", None):
        c.calib_dir = a.calib
    if getattr(a, "telemetry", None):
        c.telemetry = a.telemetry
    if getattr(a, "models", None):
        c.models_json = a.models
    if getattr(a, "overrides", None):
        c.overrides = a.overrides
    if getattr(a, "h_led", None) is not None:
        c.h_led = a.h_led
    if getattr(a, "distortion", None):
        c.distortion = a.distortion
    if getattr(a, "free_pp", False):
        c.free_pp = True
    if getattr(a, "ref_offset_long", None) is not None:
        c.ref_offset_long_m = a.ref_offset_long
    if getattr(a, "ref_offset_lat", None) is not None:
        c.ref_offset_lat_m = a.ref_offset_lat
    if getattr(a, "footprint", False):
        c.footprint = True
    for flag, field in (("footprint_length", "footprint_length_m"), ("footprint_width", "footprint_width_m"),
                        ("footprint_anchor", "footprint_anchor"), ("footprint_points", "footprint_points"),
                        ("departure_rule", "departure_rule")):
        if getattr(a, flag, None) is not None:
            setattr(c, field, getattr(a, flag))
    if getattr(a, "footprint_max_hold", None) is not None:
        c.footprint_max_hold_s = a.footprint_max_hold
    if getattr(a, "footprint_limit", None) is not None:
        c.footprint_limit = a.footprint_limit if a.footprint_limit in ("outer", "centre") else float(a.footprint_limit)
    if getattr(a, "section_width", None) is not None:
        c.section_width_m = a.section_width
    if getattr(a, "section_min_frames", None) is not None:
        c.section_min_frames = a.section_min_frames
    if getattr(a, "section_min_speed", None) is not None:
        c.section_min_speed_mps = a.section_min_speed
    c.redo = getattr(a, "redo", False)
    return c


def _one(args):
    path, cfg_d = args
    from . import ocr, telemetry
    from .trackmodel import TrackSpec
    cfg = pipeline.Config(**cfg_d)
    runs = telemetry.all_runs(cfg.telemetry)
    try:
        return pipeline.process_video(path, cfg, TrackSpec(), runs, ocr.load_model_names(cfg.models_json))
    except Exception as ex:  # noqa: BLE001
        import traceback
        return dict(video=path, name=os.path.splitext(os.path.basename(path))[0], status="error", reason=str(ex),
                    trace=traceback.format_exc())


def cmd_ingest(a):
    cfg = _cfg(a)
    vids = sorted(glob.glob(os.path.join(a.video_dir, "*.mp4")) + glob.glob(os.path.join(a.video_dir, "*.MP4")))
    if a.only:
        vids = [v for v in vids if any(o in os.path.basename(v) for o in a.only)]
    cfg_d = {k: v for k, v in cfg.__dict__.items() if k != "log"}
    res = []
    if a.jobs > 1:
        # placements are created as videos are registered; run the first video alone so the others
        # can start from its calibration
        if vids:
            res.append(_one((vids[0], cfg_d)))
            print(_line(res[-1]), flush=True)
        with ProcessPoolExecutor(a.jobs) as ex:
            futs = [ex.submit(_one, (v, cfg_d)) for v in vids[1:]]
            for f in as_completed(futs):
                res.append(f.result())
                print(_line(res[-1]), flush=True)
    else:
        for v in vids:
            res.append(_one((v, cfg_d)))
            print(_line(res[-1]), flush=True)
    for r in res:
        if r.get("status") == "error":
            print(r.get("trace", ""), file=sys.stderr)
    build_leaderboard(cfg.out, cfg.models_json, cfg.section_width_m, cfg.section_min_frames, cfg.section_min_speed_mps)
    print(f"leaderboard: {os.path.join(cfg.out, 'leaderboard.md')}")


def _line(r):
    if r.get("status") != "ok":
        return f"{r.get('name')}: {r.get('status')} -- {r.get('reason')}"
    return (f"{r['name']}: {r.get('model')}@{r.get('throttle')} {r.get('n_drive_attempts')} drive attempts, "
            f"{r.get('visible_driving_s', 0):.1f} s, calib {r['calibration']['quality']}")


def collect_attempts(out_root: str, models_json: str | None = None) -> tuple[list[dict], list[dict]]:
    from .ocr import canonical_model
    rows, vids = [], []
    for p in sorted(glob.glob(os.path.join(out_root, "*", "*", "metrics.json"))):
        m = json.load(open(p))
        m["model"] = canonical_model(m.get("model"), models_json)
        vids.append(m)
        if m.get("status") != "ok":
            continue
        for a in m.get("attempts", []):
            r = dict(a)
            r.update(video=m["name"], session=m.get("session"), model=m.get("model"), throttle=m.get("throttle"),
                     run=(m.get("run_match") or {}).get("run"))
            rows.append(r)
    return rows, vids


def _md_table(rows: list[dict], cols: list[str]) -> str:
    def fmt(v):
        if v is None:
            return "-"
        if isinstance(v, float):
            return f"{v:.3g}" if abs(v) < 100 else f"{v:.0f}"
        if isinstance(v, list):
            return "[" + ", ".join(fmt(x) for x in v) + "]"
        return str(v)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(fmt(r.get(c)) for c in cols) + " |")
    return "\n".join(out)


def build_leaderboard(out_root: str, models_json: str | None = None, sec_width: float = sections.DEFAULT_WIDTH,
                      sec_min_frames: int = sections.DEFAULT_MIN_FRAMES, sec_min_speed: float = sections.DEFAULT_MIN_SPEED) -> dict:
    rows, vids = collect_attempts(out_root, models_json)
    # maneuvers (car-straight etc.) are system-ID runs, not models: kept in the video table only
    drive = [r for r in rows if r.get("drive") and not str(r.get("model") or "").startswith("maneuver")]
    by_md = att.leaderboard(drive, ("model", "direction"))
    by_mds = att.leaderboard(drive, ("model", "direction", "session"))
    by_mtd = att.leaderboard(drive, ("model", "throttle", "direction"))
    pd.DataFrame(by_md).to_csv(os.path.join(out_root, "leaderboard.csv"), index=False)
    pd.DataFrame(by_mds).to_csv(os.path.join(out_root, "leaderboard_by_session.csv"), index=False)
    pd.DataFrame(by_mtd).to_csv(os.path.join(out_root, "leaderboard_by_throttle.csv"), index=False)
    pd.DataFrame([{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()} for r in rows]).to_csv(
        os.path.join(out_root, "attempts_all.csv"), index=False)
    cols = ["model", "direction", "n_videos", "n_attempts", "distance_m", "n_bend_traversals", "bend_clean",
            "bend_clean_ci90", "completions", "completion_ci90", "no_departure_rate", "no_departure_ci90",
            "departures_per_m", "speed_mean_mps", "abs_d_mean_m", "d_corner_apex_mean_m"]
    vid_cols = ["name", "status", "model", "throttle", "run", "quality", "placement", "drive", "visible_s", "reason"]
    vrows = []
    for m in vids:
        c = m.get("calibration") or {}
        vrows.append(dict(name=m.get("name"), status=m.get("status"), model=m.get("model"), throttle=m.get("throttle"),
                          run=(m.get("run_match") or {}).get("run"), quality=c.get("quality"), placement=c.get("placement"),
                          drive=m.get("n_drive_attempts"), visible_s=m.get("visible_driving_s"), reason=m.get("reason")))
    md = ["# realtrack leaderboard (lab track tile)", "",
          "Rates are per DRIVE attempt (placed -> driving -> picked up), with 90% Wilson intervals. "
          "bend_clean counts attempts that covered the whole visible arc with no departure there, out of "
          "n_bend_traversals; completion = the whole visible tile, no departure. Direction: CCW = toward the "
          "U-bend apex (table end), CW = toward the far wall. Definitions: realtrack/attempts.py.", "",
          "## By model and direction", "", _md_table(by_md, cols), "",
          "## By model, direction and session (model iterations over time)", "",
          _md_table(by_mds, ["session"] + cols), "",
          "## By model, throttle and direction", "", _md_table(by_mtd, ["throttle"] + cols), "",
          "## Videos", "", _md_table(vrows, vid_cols), ""]
    open(os.path.join(out_root, "leaderboard.md"), "w").write("\n".join(md))
    sec = sections.build_tables(out_root, models_json, width=sec_width, min_frames=sec_min_frames, min_speed=sec_min_speed)
    return dict(by_model_direction=by_md, by_session=by_mds, by_throttle=by_mtd, sections=sec)


def cmd_rescore(a):
    cfg = _cfg(a)
    paths = sorted(glob.glob(os.path.join(cfg.out, "*", "*", "metrics.json")))
    for p in paths:
        d = os.path.dirname(p)
        if a.only and not any(o in d for o in a.only):
            continue
        r = pipeline.rescore(d, cfg, figures=not a.no_figures)
        print(_line(r), flush=True)
    build_leaderboard(cfg.out, cfg.models_json, cfg.section_width_m, cfg.section_min_frames, cfg.section_min_speed_mps)


def cmd_leaderboard(a):
    cfg = _cfg(a)
    build_leaderboard(cfg.out, cfg.models_json)
    print(open(os.path.join(cfg.out, "leaderboard.md")).read())


def _background(path):
    import cv2
    from .video import background_median
    if path.lower().endswith((".mp4", ".mov", ".mkv")):
        from .video import probe
        from .calibrate import ref_width
        m = probe(path)
        return background_median(path, 41, ref_width(m.width, m.height))
    return cv2.imread(path)


def cmd_calibrate(a):
    import cv2
    from . import calibrate as cal
    from . import features as feat
    from .trackmodel import TrackSpec
    spec = TrackSpec()
    bg = _background(a.source)
    rw = cal.ref_width(bg.shape[1], bg.shape[0])
    if bg.shape[1] != rw:
        bg = cv2.resize(bg, (rw, int(round(bg.shape[0] * rw / bg.shape[1]))))
    cfg = _cfg(a)
    inits = [k.camera.scaled(rw / k.camera.width) for k in cal.load_all(cfg.calib_dir)
             if not (k.camera.width and k.camera.height and (k.camera.width >= k.camera.height) != (bg.shape[1] >= bg.shape[0]))]
    if a.clicks:
        clicks = json.load(open(a.clicks))
        cam, info = cal.solve_clicks(clicks, spec)  # its own search, seeded by the clicked straight lines
        F = feat.extract(bg)
        st = cal.residual_stats(cam, spec.R, spec, F)
        mode = "manual clicks"
    else:
        fo = pipeline.fit_opts(cfg)
        cam, F, st, extra = cal.register(bg, spec, init_cams=inits, fit_opts=fo)
        mode = extra["mode"]
    V = cal.validate(cam, spec.R, spec, F, fit_opts=pipeline.fit_opts(cfg))
    q = pipeline.fit_quality(st)
    if cam.has_distortion or cfg.free_pp or cfg.distortion != "none":
        print(f"lens model: k1 = {cam.k1:+.4f}, k2 = {cam.k2:+.4f}, principal point ({cam.cx:.1f}, {cam.cy:.1f}) px "
              f"(image centre ({cam.width / 2:.1f}, {cam.height / 2:.1f})); see extra['distortion'] for the pinhole fit")
    print(json.dumps(cal._jsonable(dict(mode=mode, quality=q, camera=cam.to_dict(), residuals=st,
                                        width_summary=V.get("width_summary"), straightness=V.get("straightness"),
                                        holdout=V.get("holdout_inner_line"), dash_period=V.get("dash_period_summary"))),
                     indent=2))
    out = a.overlay or os.path.splitext(os.path.basename(a.source))[0] + "_overlay.jpg"
    cv2.imwrite(out, cal.model_overlay(bg, cam, spec))
    print(f"overlay: {out}")
    if a.save:
        c = cal.new_calibration(a.save, cam, spec, mode, a.source, st, V)
        cv2.imwrite(os.path.join(cfg.calib_dir, c.ref_image), cv2.resize(bg, (960, int(round(bg.shape[0] * 960 / bg.shape[1])))),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        print("saved", c.save(cfg.calib_dir))


def cmd_sections(a):
    cfg = _cfg(a)
    info = sections.build_tables(cfg.out, cfg.models_json, width=cfg.section_width_m, min_frames=cfg.section_min_frames,
                                 refresh=a.refresh, only=a.only, min_speed=cfg.section_min_speed_mps)
    print(f"sections: {info}")
    e = sections.edges_table(width=cfg.section_width_m, min_frames=cfg.section_min_frames)
    print("edges (m of s):", ", ".join(f"{x:.3f}" for x in [e['s_lo_m'].iloc[0]] + list(e['s_hi_m'])))
    for v in a.show or []:
        df = pd.read_csv(os.path.join(cfg.out, "sections_all.csv"))
        df = df[df["video"].str.contains(v) & df["drive"]]
        cols = ["video", "attempt", "direction", "section", "part", "s_lo_m", "s_hi_m", "n_valid", "n_moving", "covered",
                "abs_d_mean_m", "abs_d_max_m", "d_mean_m", "speed_mean_mps", "jerk_rms_mps3"]
        print(_md_table(df[cols].to_dict("records"), cols))


def cmd_check_distortion(a):
    from . import checks
    if a.survey:
        checks.run_distortion_survey(_cfg(a).out, out_dir=a.out_dir)
        return
    if a.joint:
        checks.run_joint(_cfg(a).out, a.videos, out_dir=a.out_dir)
        return
    if not a.videos:
        raise SystemExit("check-distortion: give video names, or --survey")
    checks.run_distortion_check(a.videos, runs_dir=_cfg(a).out, out_dir=a.out_dir)


def cmd_check_offset(a):
    from . import checks
    checks.run_offset_check(a.videos, runs_dir=_cfg(a).out, offsets=a.offsets, out_dir=a.out_dir)


def cmd_check_footprint(a):
    from . import checks
    checks.run_footprint_check(a.videos or None, runs_dir=_cfg(a).out, out_dir=a.out_dir, sweep=not a.no_sweep)


def cmd_accuracy(a):
    from . import accuracy
    accuracy.cli(a)


def cmd_pick(a):
    from . import pick
    bg = _background(a.source)
    pick.run(bg, a.out or os.path.splitext(os.path.basename(a.source))[0] + ".clicks.json")


def cmd_twin(a):
    from . import twin
    from .trackmodel import TrackSpec
    cfg = _cfg(a)
    as_built = aggregate_as_built(cfg.out)
    info = twin.export(a.twin_out, TrackSpec(), as_built=as_built)
    print(json.dumps({k: info[k] for k in ("dimensions_m", "routes", "measured_vs_assumed")}, indent=2))


def aggregate_as_built(out_root: str) -> dict:
    """Median as-built deviation of each white line / dash from the design, per 0.1 m station,
    over every well-registered video."""
    st: dict = {}
    dashes: dict = {}
    for p in glob.glob(os.path.join(out_root, "*", "*", "metrics.json")):
        m = json.load(open(p))
        c = m.get("calibration") or {}
        if c.get("quality") != "good":
            continue
        V = c.get("validation") or {}
        for r in V.get("width_table", []):
            st.setdefault(r["s"], []).append((r["inner_dev_m"], r["outer_dev_m"], r["line_centres_m"]))
        for dsh in V.get("dashes", []):
            dashes.setdefault(round(dsh["design_s"], 3), []).append((dsh["along_dev_m"], dsh["lateral_dev_m"]))
    rows = []
    for s in sorted(st):
        a = np.array(st[s])
        rows.append(dict(s=s, n_videos=len(a), inner_line_dev_mm=round(float(np.median(a[:, 0])) * 1000, 1),
                         outer_line_dev_mm=round(float(np.median(a[:, 1])) * 1000, 1),
                         line_spacing_m=round(float(np.median(a[:, 2])), 4)))
    drows = []
    for s in sorted(dashes):
        a = np.array(dashes[s])
        drows.append(dict(design_s=s, n_videos=len(a), along_dev_mm=round(float(np.median(a[:, 0])) * 1000, 1),
                          lateral_dev_mm=round(float(np.median(a[:, 1])) * 1000, 1)))
    return dict(lines_per_station=rows, dashes=drows,
                note="median over videos of (measured - design); + = toward the infield for lines; "
                     "along_dev > 0 = dash further toward the apex (CCW)")


def cmd_sysid(a):
    from . import sysid
    cfg = _cfg(a)
    if not cfg.telemetry:
        raise SystemExit("sysid needs --telemetry (the folder with R*/ run dirs, RUNS.md and maneuvers/)")
    if a.figures_only:
        sysid.redraw_figures(cfg.out, cfg.telemetry)
        return
    if a.alignment_only:
        sysid.refresh_alignment(cfg.out, cfg.telemetry, n_perturb=a.n_perturb)
        return
    sysid.run_sysid(cfg.out, cfg.telemetry, h_led_alt=tuple(a.h_led_alt), figures=not a.no_figures, n_boot=a.n_boot,
                    n_perturb=a.n_perturb)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="realtrack", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def fit_flags(p):
        p.add_argument("--distortion", choices=["none", "k1", "k1k2"], default=None,
                       help="OPTIONAL lens model in the per-video fit (default none = the pinhole fit): radial k1 or k1 + k2")
        p.add_argument("--free-pp", action="store_true",
                       help="OPTIONAL: fit the principal point too (default: image centre). Not identifiable from one view of "
                            "the planar track: see README")

    def offset_flags(p):
        p.add_argument("--ref-offset-long", type=float, default=None,
                       help="reference point = LED + this many m ahead along the heading (default 0 = the LED; the LED is at "
                            "the REAR of the car). Per-run values: overrides.yaml ref_offset_long_m")
        p.add_argument("--ref-offset-lat", type=float, default=None,
                       help="... + this many m to the left of the heading (default 0)")

    def footprint_flags(p):
        p.add_argument("--footprint", action="store_true",
                       help="OPTIONAL footprint on/off-track test (car rectangle oriented by the heading): adds per-frame and "
                            "per-attempt columns; the decisions stay the LED point's unless --departure-rule footprint")
        p.add_argument("--departure-rule", choices=["led", "footprint"], default=None,
                       help="which departures the scores (bend clean, completion, progress) use (default led; footprint implies --footprint)")
        p.add_argument("--footprint-length", type=float, default=None, help="car length, m (default 0.324, URDF body shell)")
        p.add_argument("--footprint-width", type=float, default=None, help="car width, m (default 0.196, URDF, over the wheels)")
        p.add_argument("--footprint-anchor", choices=["auto", "rear", "centre"], default=None,
                       help="rear: the LED is the rear edge; centre: the reference point is the car centre; auto: centre when a reference offset is set")
        p.add_argument("--footprint-limit", default=None, help="outer (|d| 0.37, outer edge of the white line; default), centre (0.35) or metres")
        p.add_argument("--footprint-points", choices=["corners", "wheels"], default=None, help="test the body corners (default) or the outer wheel contact points")
        p.add_argument("--footprint-max-hold", type=float, default=None,
                       help="hold the last valid heading at most this many seconds below 0.15 m/s (default: for the rest of the attempt; 0 = never)")

    def section_flags(p):
        p.add_argument("--section-width", type=float, default=None, help="width of the sections of s, m (default 0.5)")
        p.add_argument("--section-min-frames", type=int, default=None,
                       help="moving frames a full-width section needs to be 'covered' (default 8)")
        p.add_argument("--section-min-speed", type=float, default=None,
                       help="section statistics use frames faster than this, m/s (default 0.10; 0 = every valid frame)")

    def common(p):
        p.add_argument("--out", default=None, help="data root (default tools/realtrack/runs/, git-ignored)")
        p.add_argument("--calib", default=None, help="placement calibrations (default tools/realtrack/calib/)")

    p = sub.add_parser("ingest", help="process every video of a session folder, then rebuild the leaderboard")
    p.add_argument("video_dir")
    common(p)
    p.add_argument("--telemetry", help="folder with R*/ run dirs + RUNS.md (rsync of lcc:~/Deepracer/stats/runs)")
    p.add_argument("--models", help="lcc ~/Deepracer/models/models.json (model short names for OCR)")
    p.add_argument("--overrides", help="overrides YAML (default tools/realtrack/overrides.yaml)")
    p.add_argument("--h-led", type=float, default=None, help=f"LED height above the floor, m (default {H_LED_M}: geometry.H_LED_M)")
    p.add_argument("--only", nargs="*", help="substrings of the video names to process")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--redo", action="store_true", help="recompute cached backgrounds")
    fit_flags(p)
    offset_flags(p)
    footprint_flags(p)
    section_flags(p)
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("rescore", help="re-run the analysis (occlusion .. scores, figures) from the saved detections")
    common(p)
    p.add_argument("--telemetry")
    p.add_argument("--overrides")
    p.add_argument("--h-led", type=float, default=None)
    p.add_argument("--models")
    p.add_argument("--only", nargs="*")
    p.add_argument("--no-figures", action="store_true")
    offset_flags(p)
    footprint_flags(p)
    section_flags(p)
    p.set_defaults(func=cmd_rescore)

    p = sub.add_parser("leaderboard", help="rebuild leaderboard.{csv,md} from every metrics.json")
    common(p)
    p.add_argument("--models", help="models.json, to map folder names to short names")
    p.set_defaults(func=cmd_leaderboard)

    p = sub.add_parser("calibrate", help="register one video/image to the design and print the checks")
    p.add_argument("source")
    common(p)
    p.add_argument("--clicks", help="use a `realtrack pick` file instead of the automatic registration")
    p.add_argument("--overlay", help="where to write the overlay jpg")
    p.add_argument("--save", help="save as placement <id> in the calib folder")
    fit_flags(p)
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("pick", help="click tool: label the white lines / dashes / tape crosses on a frame")
    p.add_argument("source")
    p.add_argument("--out")
    p.set_defaults(func=cmd_pick)

    p = sub.add_parser("twin", help="export the genesis track twin (route .npy + json)")
    common(p)
    p.add_argument("--twin-out", default=os.path.join(pipeline.HERE, "twin"))
    p.set_defaults(func=cmd_twin)

    p = sub.add_parser("sysid", help="command -> response system ID (steering map, throttle -> speed, alignment)")
    common(p)
    p.add_argument("--telemetry", required=True)
    p.add_argument("--h-led-alt", type=float, nargs="*", default=list(H_LED_ALT_M),
                   help="other LED heights (m) to repeat every fit at (the parallax uncertainty)")
    p.add_argument("--n-boot", type=int, default=150, help="bootstrap refits per model (cluster bootstrap over videos)")
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--figures-only", action="store_true", help="redraw the figures from the saved sysid.json (no refits)")
    p.add_argument("--n-perturb", type=int, default=200,
                   help="steering refits with every run's alignment shifted by its timing error (0 = skip)")
    p.add_argument("--alignment-only", action="store_true",
                   help="add the alignment perturbation to the saved sysid.json, rewrite sysid.md and the figures (no other refit)")
    p.set_defaults(func=cmd_sysid)

    p = sub.add_parser("sections", help="per-section metrics along s: sections.csv per video, sections_all.csv, sections_agg.csv")
    common(p)
    p.add_argument("--models", help="models.json, to map folder names to short names")
    p.add_argument("--only", nargs="*", help="substrings of the video folders to (re)compute")
    p.add_argument("--refresh", action="store_true", help="recompute every video's sections.csv from its frames.parquet")
    p.add_argument("--show", nargs="*", help="print the drive-attempt rows of these videos (substring of the name)")
    section_flags(p)
    p.set_defaults(func=cmd_sections)

    p = sub.add_parser("check-distortion", help="re-fit videos from their cached background with / without lens distortion "
                                                "and report the effect on the LED's (s, d) and the metrics")
    common(p)
    p.add_argument("videos", nargs="*", help="video names (e.g. 20261017_112927)")
    p.add_argument("--survey", action="store_true", help="instead: fit k1 / k1+k2 to every well-registered video on its own")
    p.add_argument("--joint", action="store_true", help="instead: ONE lens model (k1 [+ k2] [+ principal point]) shared by the given "
                                                         "videos (different placements of the same camera mode)")
    p.add_argument("--out-dir", default=None, help="where to write distortion_check.{json,md} (default runs/checks/)")
    p.set_defaults(func=cmd_check_distortion)

    p = sub.add_parser("check-offset", help="effect of an LED -> car-centre offset on (s, d) and on the departure decisions")
    common(p)
    p.add_argument("videos", nargs="+")
    p.add_argument("--offsets", type=float, nargs="+", default=[0.10, 0.15], help="longitudinal offsets to try (m, ASSUMED)")
    p.add_argument("--out-dir", default=None)
    p.set_defaults(func=cmd_check_offset)

    p = sub.add_parser("check-footprint", help="footprint on/off-track test vs the LED point rule on cached runs (all videos if none named), "
                                               "with a sensitivity sweep over the car dimensions and the heading noise")
    common(p)
    p.add_argument("videos", nargs="*", help="video names; default: every processed video")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--no-sweep", action="store_true")
    p.set_defaults(func=cmd_check_footprint)

    p = sub.add_parser("accuracy", help="marked-pose accuracy test of the projection (real marks, or a synthetic self-test)")
    p.add_argument("--synthetic", action="store_true", help="project known poses through a known camera, add noise, report")
    p.add_argument("--marks", help="marks.csv of a lab session (columns in accuracy.py)")
    p.add_argument("--frames", help="frames.parquet / raw_detections.parquet / frames.csv of the video with the marks")
    p.add_argument("--calib", help="metrics.json of that video or a calib/*.json (the camera)")
    p.add_argument("--h-led", type=float, default=H_LED_M)
    p.add_argument("--noise-px", type=float, default=0.3, help="LED centroid noise per frame, px (synthetic)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default=None)
    p.set_defaults(func=cmd_accuracy)

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
