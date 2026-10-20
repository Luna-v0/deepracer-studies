"""realtrack command line.

    realtrack ingest <video_dir> --telemetry <runs_dir> [--models models.json] [--jobs 3]
    realtrack leaderboard [--out runs/]
    realtrack calibrate <video_or_image> [--clicks file.clicks.json]
    realtrack pick <video_or_image> [--out file.clicks.json]
    realtrack twin [--out twin/]
    realtrack sysid --telemetry <runs_dir> [--out runs/] [--h-led-alt 0.09 0.15]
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
from . import pipeline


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
    build_leaderboard(cfg.out, cfg.models_json)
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


def build_leaderboard(out_root: str, models_json: str | None = None) -> dict:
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
    return dict(by_model_direction=by_md, by_session=by_mds, by_throttle=by_mtd)


def cmd_rescore(a):
    cfg = _cfg(a)
    paths = sorted(glob.glob(os.path.join(cfg.out, "*", "*", "metrics.json")))
    for p in paths:
        d = os.path.dirname(p)
        if a.only and not any(o in d for o in a.only):
            continue
        r = pipeline.rescore(d, cfg, figures=not a.no_figures)
        print(_line(r), flush=True)
    build_leaderboard(cfg.out, cfg.models_json)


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
        cam, F, st, extra = cal.register(bg, spec, init_cams=inits)
        mode = extra["mode"]
    V = cal.validate(cam, spec.R, spec, F)
    q = pipeline.fit_quality(st)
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

    def common(p):
        p.add_argument("--out", default=None, help="data root (default tools/realtrack/runs/, git-ignored)")
        p.add_argument("--calib", default=None, help="placement calibrations (default tools/realtrack/calib/)")

    p = sub.add_parser("ingest", help="process every video of a session folder, then rebuild the leaderboard")
    p.add_argument("video_dir")
    common(p)
    p.add_argument("--telemetry", help="folder with R*/ run dirs + RUNS.md (rsync of lcc:~/Deepracer/stats/runs)")
    p.add_argument("--models", help="lcc ~/Deepracer/models/models.json (model short names for OCR)")
    p.add_argument("--overrides", help="overrides YAML (default tools/realtrack/overrides.yaml)")
    p.add_argument("--h-led", type=float, default=None, help="LED height above the floor, m (default 0.12)")
    p.add_argument("--only", nargs="*", help="substrings of the video names to process")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--redo", action="store_true", help="recompute cached backgrounds")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("rescore", help="re-run the analysis (occlusion .. scores, figures) from the saved detections")
    common(p)
    p.add_argument("--telemetry")
    p.add_argument("--overrides")
    p.add_argument("--h-led", type=float, default=None)
    p.add_argument("--models")
    p.add_argument("--only", nargs="*")
    p.add_argument("--no-figures", action="store_true")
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
    p.add_argument("--h-led-alt", type=float, nargs="*", default=[0.09, 0.15],
                   help="other LED heights (m) to repeat every fit at (the parallax uncertainty)")
    p.add_argument("--n-boot", type=int, default=150, help="bootstrap refits per model (cluster bootstrap over videos)")
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--figures-only", action="store_true", help="redraw the figures from the saved sysid.json (no refits)")
    p.add_argument("--n-perturb", type=int, default=200,
                   help="steering refits with every run's alignment shifted by its timing error (0 = skip)")
    p.add_argument("--alignment-only", action="store_true",
                   help="add the alignment perturbation to the saved sysid.json, rewrite sysid.md and the figures (no other refit)")
    p.set_defaults(func=cmd_sysid)

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
