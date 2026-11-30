"""Per-section metrics along s: where on the tile does the car sit, how fast, how smooth.

The visible tile (s from the far wall, -3.088 m, to the U-bend apex, 0) is cut into SECTIONS of s.
Sections are `width` metres wide (default 0.5) and aligned to the arc/straight joint at
s = -R pi / 2 = -1.838 m: the joint is an edge, edges run from it in steps of `width` toward both
ends, so no section straddles it; the sections at the two ends are what is left (shorter).
For the default R = 1.17 m the edges are

    -3.088 | -2.838 | -2.338 | -1.838 | -1.338 | -0.838 | -0.338 | 0.000
    straight: [-3.088,-2.838) 0.25 m, [-2.838,-2.338), [-2.338,-1.838)
    arc:      [-1.838,-1.338), [-1.338,-0.838), [-0.838,-0.338), [-0.338,0.000] 0.34 m

A frame past either end of the tile (the model allows 0.08 m) goes in the end section.

Tables (columns documented in README.md):
    sections.csv        per video: one row per (attempt, section) with at least one valid frame
    sections_all.csv    every video's sections.csv with the video / session / model / run labels
    sections_agg.csv    pooled over attempts, per run (video) / direction and per model / direction
"""
from __future__ import annotations

import glob
import json
import math
import os

import numpy as np
import pandas as pd

from .trackmodel import TrackSpec

DEFAULT_WIDTH = 0.5
DEFAULT_MIN_FRAMES = 8
DEFAULT_MIN_SPEED = 0.10  # m/s: the statistics use the MOVING frames (the same threshold as attempts.py's moving time)

ATTEMPT_COLS = ["video", "attempt", "drive", "direction", "section", "part", "s_lo_m", "s_hi_m", "length_m",
                "n_valid", "n_moving", "n_required", "covered", "s_extent_m", "off_track_frames",
                "abs_d_mean_m", "abs_d_max_m", "d_mean_m", "speed_mean_mps", "jerk_rms_mps3", "n_jerk",
                "steer_rate_rms_1ps", "n_steer"]


def section_edges(spec: TrackSpec | None = None, width: float = DEFAULT_WIDTH) -> np.ndarray:
    """Ascending section edges (m of s), from the far wall to the apex, with the arc/straight joint
    as an edge: joint + k * width toward both ends, then the tile ends."""
    spec = spec or TrackSpec()
    if width <= 0:
        raise ValueError("section width must be positive")
    joint = -spec.arc_len
    lo, hi = spec.s_min, 0.0
    left = [joint - k * width for k in range(1, int(math.ceil((joint - lo) / width)) + 1) if joint - k * width > lo + 1e-6]
    right = [joint + k * width for k in range(1, int(math.ceil((hi - joint) / width)) + 1) if joint + k * width < hi - 1e-6]
    return np.array([lo] + sorted(left) + [joint] + right + [hi])


def section_index(s: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Section of each s (-1 for NaN); positions beyond the tile ends fall in the end sections."""
    s = np.asarray(s, float)
    idx = np.searchsorted(edges, s, side="right") - 1
    idx = np.clip(idx, 0, len(edges) - 2)
    return np.where(np.isfinite(s), idx, -1)


def edges_table(spec: TrackSpec | None = None, width: float = DEFAULT_WIDTH, min_frames: int = DEFAULT_MIN_FRAMES) -> pd.DataFrame:
    spec = spec or TrackSpec()
    e = section_edges(spec, width)
    rows = []
    for i in range(len(e) - 1):
        ln = float(e[i + 1] - e[i])
        rows.append(dict(section=i, s_lo_m=float(e[i]), s_hi_m=float(e[i + 1]), length_m=ln,
                         part="straight" if e[i + 1] <= -spec.arc_len + 1e-9 else "arc",
                         n_required=required_frames(ln, width, min_frames)))
    return pd.DataFrame(rows)


def required_frames(length: float, width: float, min_frames: int) -> int:
    """Valid frames a section of this length needs to be 'covered': min_frames for a full-width
    section, fewer (but at least 3) for the shorter sections at the tile ends."""
    return int(max(3, math.ceil(min_frames * min(1.0, length / width) - 1e-9)))


def _rms(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else float("nan")


def attempt_sections(frames: pd.DataFrame, summary: dict, spec: TrackSpec | None = None,
                     width: float = DEFAULT_WIDTH, min_frames: int = DEFAULT_MIN_FRAMES,
                     min_speed: float = DEFAULT_MIN_SPEED) -> pd.DataFrame:
    """One row per (attempt, section) with at least one valid frame, for every attempt of a video.
    Position = the car's reference point (s_ref_m, d_ref_m; the LED unless a reference offset is set)
    when the frame table has it, else the LED. `n_valid` counts every valid frame in the section; the
    statistics and `covered` use the MOVING ones (speed > min_speed; min_speed = 0 uses all): a car
    parked in a section is not driving through it."""
    spec = spec or TrackSpec()
    edges = section_edges(spec, width)
    et = edges_table(spec, width, min_frames).set_index("section")
    ref = "_ref" if "d_ref_m" in frames else ""
    s_all, d_all = frames[f"s{ref}_m"].to_numpy(float), frames[f"d{ref}_m"].to_numpy(float)
    t_all = frames["t_video_s"].to_numpy(float)
    valid = frames["valid"].to_numpy(bool)
    att_id = frames["attempt"].to_numpy(int)
    speed = frames["speed_mps"].to_numpy(float)
    jerk = frames["jerk_mps3"].to_numpy(float)
    steer = frames["steer_cmd"].to_numpy(float) if "steer_cmd" in frames else np.full(len(frames), np.nan)
    fine = bool((summary.get("alignment") or {}).get("fine"))
    sec_all = section_index(s_all, edges)
    meta = {a["attempt"]: a for a in summary.get("attempts", [])}
    video = summary.get("name", "")
    rows = []
    for k in sorted(set(att_id[att_id >= 0])):
        sel = np.flatnonzero((att_id == k) & valid)
        if not len(sel):
            continue
        # rate of the steering command (1/s) between consecutive valid frames of this attempt; only for runs
        # whose command log is aligned to the video to ~0.05 s (GO anchor), else the commands would be
        # attributed to the wrong sections
        dt = np.diff(t_all[sel])
        with np.errstate(divide="ignore", invalid="ignore"):
            srate = np.r_[np.nan, np.diff(steer[sel]) / np.where(dt > 1e-3, dt, np.nan)] if fine else np.full(len(sel), np.nan)
        a = meta.get(int(k), {})
        for sec in sorted(set(sec_all[sel])):
            m_all = sec_all[sel] == sec
            mov = m_all & (np.nan_to_num(speed[sel], nan=-1.0) > min_speed)
            ix = sel[mov]
            n_all, n = int(m_all.sum()), int(mov.sum())
            need = int(et.loc[sec, "n_required"])
            dd = d_all[ix]
            jj = jerk[ix]
            row = dict(
                video=video, attempt=int(k), drive=bool(a.get("drive", False)), direction=a.get("direction"),
                section=int(sec), part=et.loc[sec, "part"], s_lo_m=float(et.loc[sec, "s_lo_m"]),
                s_hi_m=float(et.loc[sec, "s_hi_m"]), length_m=float(et.loc[sec, "length_m"]),
                n_valid=n_all, n_moving=n, n_required=need, covered=bool(n >= need),
                s_extent_m=float(np.ptp(s_all[ix])) if n > 1 else 0.0,
                off_track_frames=int(np.sum(np.abs(dd) > spec.off_track_d)))
            if n:
                row.update(abs_d_mean_m=float(np.nanmean(np.abs(dd))), abs_d_max_m=float(np.nanmax(np.abs(dd))),
                           d_mean_m=float(np.nanmean(dd)), speed_mean_mps=float(np.nanmean(speed[ix])),
                           jerk_rms_mps3=_rms(jj), n_jerk=int(np.isfinite(jj).sum()),
                           steer_rate_rms_1ps=_rms(srate[mov]), n_steer=int(np.isfinite(srate[mov]).sum()))
            rows.append(row)
    return pd.DataFrame(rows, columns=ATTEMPT_COLS)


def video_sections(out_dir: str, spec: TrackSpec | None = None, width: float = DEFAULT_WIDTH,
                   min_frames: int = DEFAULT_MIN_FRAMES, write: bool = True,
                   min_speed: float = DEFAULT_MIN_SPEED) -> pd.DataFrame | None:
    """sections.csv of one processed video folder, from its frames.parquet and metrics.json."""
    mp, fp = os.path.join(out_dir, "metrics.json"), os.path.join(out_dir, "frames.parquet")
    if not (os.path.exists(mp) and os.path.exists(fp)):
        return None
    summary = json.load(open(mp))
    if summary.get("status") != "ok":
        return None
    df = attempt_sections(pd.read_parquet(fp), summary, spec, width, min_frames, min_speed)
    if write:
        df.to_csv(os.path.join(out_dir, "sections.csv"), index=False, float_format="%.5g")
    return df


# --------------------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------------------

AGG_COLS = ["level", "run", "video", "model", "direction", "section", "part", "s_lo_m", "s_hi_m", "length_m",
            "n_attempts", "n_covered", "covered", "n_valid", "n_moving", "abs_d_mean_m", "abs_d_max_m", "d_mean_m",
            "d_mean_sd_between_attempts_m", "speed_mean_mps", "jerk_rms_mps3",
            "steer_rate_rms_1ps", "off_track_frames"]


def _wmean(x: np.ndarray, w: np.ndarray) -> float:
    ok = np.isfinite(x) & (w > 0)
    return float(np.sum(x[ok] * w[ok]) / np.sum(w[ok])) if ok.any() else float("nan")


def _wrms(x: np.ndarray, w: np.ndarray) -> float:
    ok = np.isfinite(x) & (w > 0)
    return float(math.sqrt(np.sum(w[ok] * x[ok] ** 2) / np.sum(w[ok]))) if ok.any() else float("nan")


def _pool(g: pd.DataFrame, e: pd.Series) -> dict:
    """Pool the (attempt, section) rows of one group in one section. Statistics use the covered
    rows only (enough moving frames); the means are weighted by the moving frames, the rms are pooled."""
    c = g[g["covered"].astype(bool).to_numpy()]
    out = dict(section=int(e["section"]), part=e["part"], s_lo_m=e["s_lo_m"], s_hi_m=e["s_hi_m"], length_m=e["length_m"],
               n_attempts=int(len(g)), n_covered=int(len(c)), covered=bool(len(c) >= 1), n_valid=int(c["n_valid"].sum()),
               n_moving=int(c["n_moving"].sum()))
    if len(c):
        w = c["n_moving"].to_numpy(float)
        out.update(abs_d_mean_m=_wmean(c["abs_d_mean_m"].to_numpy(float), w), abs_d_max_m=float(c["abs_d_max_m"].max()),
                   d_mean_m=_wmean(c["d_mean_m"].to_numpy(float), w),
                   d_mean_sd_between_attempts_m=float(c["d_mean_m"].std(ddof=1)) if len(c) > 1 else float("nan"),
                   speed_mean_mps=_wmean(c["speed_mean_mps"].to_numpy(float), w),
                   jerk_rms_mps3=_wrms(c["jerk_rms_mps3"].to_numpy(float), c["n_jerk"].to_numpy(float)),
                   steer_rate_rms_1ps=_wrms(c["steer_rate_rms_1ps"].to_numpy(float), c["n_steer"].to_numpy(float)),
                   off_track_frames=int(c["off_track_frames"].sum()))
    return out


def aggregate(rows: pd.DataFrame, spec: TrackSpec | None = None, width: float = DEFAULT_WIDTH,
              min_frames: int = DEFAULT_MIN_FRAMES) -> pd.DataFrame:
    """rows: sections_all.csv (with run, model labels). DRIVE attempts that have a direction are pooled
    per (run, video, model, direction) -- level 'run' -- and per (model, direction) -- level 'model'.
    Every section of the tile is listed for every group (n_covered = 0 where nothing was driven)."""
    spec = spec or TrackSpec()
    et = edges_table(spec, width, min_frames)
    d = rows[rows["drive"].astype(bool) & rows["direction"].notna() & rows["model"].notna()].copy()
    out = []
    for level, keys in (("run", ["run", "video", "model", "direction"]), ("model", ["model", "direction"])):
        for key, g in d.groupby(keys, dropna=False, sort=True):
            lab = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
            for _, e in et.iterrows():
                gg = g[g["section"] == e["section"]]
                out.append(dict(level=level, run=lab.get("run"), video=lab.get("video"), model=lab["model"],
                                direction=lab["direction"], **_pool(gg, e)))
    return pd.DataFrame(out, columns=AGG_COLS)


def build_tables(out_root: str, models_json: str | None = None, spec: TrackSpec | None = None,
                 width: float = DEFAULT_WIDTH, min_frames: int = DEFAULT_MIN_FRAMES, refresh: bool = False,
                 only: list[str] | None = None, min_speed: float = DEFAULT_MIN_SPEED) -> dict:
    """sections_all.csv and sections_agg.csv under `out_root` from every video's sections.csv. With
    refresh=True each video's sections.csv is recomputed first from its frames.parquet."""
    from .ocr import canonical_model
    spec = spec or TrackSpec()
    parts, n_missing = [], 0
    for mp in sorted(glob.glob(os.path.join(out_root, "*", "*", "metrics.json"))):
        d = os.path.dirname(mp)
        if only and not any(o in d for o in only):
            continue
        m = json.load(open(mp))
        if m.get("status") != "ok":
            continue
        sp = os.path.join(d, "sections.csv")
        if refresh or not os.path.exists(sp):
            df = video_sections(d, spec, width, min_frames, write=True, min_speed=min_speed)
        else:
            df = pd.read_csv(sp)
        if df is None:
            n_missing += 1
            continue
        df = df.copy()
        df.insert(1, "session", m.get("session"))
        df.insert(2, "model", canonical_model(m.get("model"), models_json))
        df.insert(3, "throttle", m.get("throttle"))
        df.insert(4, "run", (m.get("run_match") or {}).get("run") or m.get("name"))
        parts.append(df)
    allrows = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["video", "session", "model", "throttle", "run"] + ATTEMPT_COLS[1:])
    allrows.to_csv(os.path.join(out_root, "sections_all.csv"), index=False, float_format="%.5g")
    agg = aggregate(allrows, spec, width, min_frames) if len(allrows) else pd.DataFrame(columns=AGG_COLS)
    agg.to_csv(os.path.join(out_root, "sections_agg.csv"), index=False, float_format="%.5g")
    return dict(n_videos=len(parts), n_rows=len(allrows), n_agg=len(agg), n_missing=n_missing)
