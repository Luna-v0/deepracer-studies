"""Split a video into attempts (car placed -> drives -> picked up / leaves the view) and score
each attempt on the lab track. Then aggregate across videos into the leaderboard.

Definitions (all in the design frame; trackmodel.py):
  attempt      maximal run of valid LED frames with no gap > GAP_S; a DRIVE attempt gets >= 0.30 m
               away from where it started and moves (> 0.1 m/s) for >= 0.5 s; the rest is
               handling (the car held, jostled, placed, standing)
  direction    sign of the net s change: ds > 0 = CCW (toward the U-bend apex / table end),
               ds < 0 = CW (toward the far wall)
  departure    |d| > half-width - car half-width (0.37 - 0.10 = 0.27 m) for >= DEP_MIN_S: part of
               the car body is past the outer edge of the white line (the brief's rule);
               `wheels_off` = |d| > 0.47 (the whole car outside)
  bend         the arc s in [-1.838, 0]; a BEND TRAVERSAL covers s <= -1.80 to s >= -0.10 (all of
               the visible arc to the tile end) in one attempt, in either direction
  bend clean   a bend traversal with no departure while on the arc
  completion   covers the visible tile (from within 0.40 m of the far-wall end to within 0.10 m of
               the apex end, or the reverse) with no departure
  progress     |s(first departure) - s(start)|, or |s(end) - s(start)| without a departure
  corner apex  the middle of the visible arc, s = -0.919 m: d there is the racing-line offset
"""
from __future__ import annotations

import math

import numpy as np

GAP_S = 0.30
DEP_MIN_S = 0.15
MIN_PATH_M = 0.30
MIN_DUR_S = 0.5


def wilson(k: int, n: int, z: float = 1.6449) -> tuple[float, float]:
    """Wilson score interval (90% by default) for k successes in n trials."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def split(t: np.ndarray, valid: np.ndarray) -> list[tuple[int, int]]:
    """Index ranges [i0, i1] (inclusive) of runs of valid frames, gaps <= GAP_S bridged."""
    idx = np.flatnonzero(valid)
    if not len(idx):
        return []
    out = []
    start = prev = idx[0]
    for i in idx[1:]:
        if t[i] - t[prev] > GAP_S:
            out.append((start, prev))
            start = i
        prev = i
    out.append((start, prev))
    return out


def _runs(mask: np.ndarray, t: np.ndarray, min_s: float):
    """(i0, i1) of runs where mask is True lasting >= min_s."""
    out = []
    i = 0
    n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            if t[j] - t[i] >= min_s:
                out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def score_attempt(fr, i0: int, i1: int, spec, t_video_end: float, rule: str = "led") -> dict:
    """fr: dict of per-frame numpy arrays (t, valid, s, d, speed, curvature, jerk ...). Optional footprint arrays
    (fp_off, fp_src, fp_max, fp_worst_d; footprint.py) add the footprint columns; rule = "footprint" makes the
    footprint departures (not the point rule's) the ones the departure-based scores (progress, bend clean, completion) use."""
    sel = np.arange(i0, i1 + 1)
    v = sel[fr["valid"][sel]]
    t, s, d = fr["t"][v], fr["s"][v], fr["d"][v]
    xy = np.column_stack([fr["x"][v], fr["y"][v]])
    # path length on positions 0.1 s apart (raw frame-to-frame steps add up the LED jitter: a car
    # standing still for 45 s would "travel" a metre)
    if len(v) > 1:
        tk = np.arange(t[0], t[-1] + 1e-9, 0.1)
        xk = np.interp(tk, t, xy[:, 0])
        yk = np.interp(tk, t, xy[:, 1])
        path = float(np.sum(np.hypot(np.diff(xk), np.diff(yk))))
        span = float(np.max(np.hypot(xy[:, 0] - xy[0, 0], xy[:, 1] - xy[0, 1])))
    else:
        path = span = 0.0
    dur = float(t[-1] - t[0]) if len(t) else 0.0
    ds = float(s[-1] - s[0]) if len(s) else 0.0
    sp_all = fr["speed"][v]
    dtt = np.r_[np.diff(t), 0.0]
    moving_s = float(np.sum(dtt[np.nan_to_num(sp_all) > 0.10]))
    drive = span >= MIN_PATH_M and moving_s >= MIN_DUR_S
    out = dict(t0=float(t[0]), t1=float(t[-1]), duration_s=round(dur, 3), n_frames=int(len(sel)), n_valid=int(len(v)),
               valid_frac=round(len(v) / max(1, len(sel)), 3), s_start=float(s[0]), s_end=float(s[-1]),
               s_min=float(np.nanmin(s)), s_max=float(np.nanmax(s)), path_m=round(path, 3),
               max_displacement_m=round(span, 3), moving_s=round(moving_s, 3), drive=bool(drive),
               direction=("CCW" if ds > 0 else "CW") if abs(ds) >= 0.2 else None, net_ds_m=round(ds, 3))
    if not drive:
        return out
    off = np.abs(d) > spec.off_track_d
    deps = _runs(off, t, DEP_MIN_S)
    dep_list = []
    for a, b in deps:
        dep_list.append(dict(t=float(t[a]), s=float(s[a]), d_max=float(d[a:b + 1][np.argmax(np.abs(d[a:b + 1]))]),
                             duration_s=float(t[b] - t[a]),
                             wheels_off=bool(np.any(np.abs(d[a:b + 1]) > spec.half_width + spec.car_half_width))))
    fp_runs = None
    if "fp_off" in fr:
        fo = fr["fp_off"][v]
        fp_runs = _runs(fo, t, DEP_MIN_S)
        led_first_t = dep_list[0]["t"] if dep_list else None
        out["footprint_departure"] = bool(fp_runs)
        out["footprint_n_departures"] = len(fp_runs)
        out["footprint_first_off_t"] = float(t[fp_runs[0][0]]) if fp_runs else None
        out["footprint_off_frames"] = int(np.sum(fo))
        out["footprint_max_abs_d_m"] = float(np.nanmax(fr["fp_max"][v])) if np.isfinite(fr["fp_max"][v]).any() else None
        out["footprint_nohead_frames"] = int(np.sum(fr["fp_src"][v] == 0))
        out["footprint_lead_s"] = (float(led_first_t - t[fp_runs[0][0]]) if (fp_runs and led_first_t is not None) else None)
        out["footprint_departures"] = [dict(t=float(t[a]), s=float(s[a]), d_worst=float(fr["fp_worst_d"][v][a:b + 1][np.nanargmax(np.abs(fr["fp_worst_d"][v][a:b + 1]))]),
                                            duration_s=float(t[b] - t[a])) for a, b in fp_runs]
        if rule == "footprint":
            out["led_n_departures"] = len(dep_list)
            dep_list = [dict(t=dd["t"], s=dd["s"], d_max=dd["d_worst"], duration_s=dd["duration_s"],
                             wheels_off=bool(np.any(fr["fp_min"][v][a:b + 1] > spec.half_width)))
                        for dd, (a, b) in zip(out["footprint_departures"], fp_runs)]
    out["departures_rule"] = "footprint" if (rule == "footprint" and fp_runs is not None) else "led"
    out["departures"] = dep_list
    out["n_departures"] = len(dep_list)
    first_dep_s = dep_list[0]["s"] if dep_list else None
    out["progress_m"] = round(abs((first_dep_s if first_dep_s is not None else s[-1]) - s[0]), 3)
    arc_lo = -spec.arc_len
    covers_bend = (np.nanmin(s) <= arc_lo + 0.04) and (np.nanmax(s) >= -0.10)
    dep_on_arc = any(arc_lo <= dd["s"] <= 0.05 for dd in dep_list)
    out["bend_traversal"] = bool(covers_bend)
    out["bend_clean"] = bool(covers_bend and not dep_on_arc)
    far_end = spec.s_min
    out["completion"] = bool((np.nanmin(s) <= far_end + 0.40) and (np.nanmax(s) >= -0.10) and not dep_list)
    sp = fr["speed"][v]
    out["speed_mean_mps"] = float(np.nanmean(sp)) if np.isfinite(sp).any() else None
    out["speed_max_mps"] = float(np.nanmax(sp)) if np.isfinite(sp).any() else None
    out["abs_d_mean_m"] = float(np.nanmean(np.abs(d)))
    out["abs_d_max_m"] = float(np.nanmax(np.abs(d)))
    apex = -spec.arc_len / 2
    if np.nanmin(s) <= apex <= np.nanmax(s):
        k = int(np.nanargmin(np.abs(s - apex)))
        out["d_at_corner_apex_m"] = float(d[k]) if abs(s[k] - apex) < 0.1 else None
    else:
        out["d_at_corner_apex_m"] = None
    # smoothness: curvature deviation from the centreline's, and jerk
    kap = fr["curvature"][v]
    kref = np.where(s >= arc_lo, 1.0 / spec.R, 0.0) * (1 if ds > 0 else -1)
    m = np.isfinite(kap)
    out["curv_dev_rms_1pm"] = float(np.sqrt(np.mean((kap[m] - kref[m]) ** 2))) if m.sum() > 5 else None
    j = fr["jerk"][v]
    out["jerk_rms_mps3"] = float(np.sqrt(np.nanmean(j ** 2))) if np.isfinite(j).sum() > 5 else None
    if "steer_cmd" in fr and np.isfinite(fr["steer_cmd"][v]).sum() > 10 and m.sum() > 10:
        c = fr["steer_cmd"][v]
        mm = np.isfinite(c) & m
        if mm.sum() > 10 and np.std(c[mm]) > 1e-6 and np.std(kap[mm]) > 1e-9:
            out["corr_steer_curvature"] = float(np.corrcoef(c[mm], kap[mm])[0, 1])
    return out


def leaderboard(rows: list[dict], keys=("model", "direction")) -> list[dict]:
    """rows: one dict per DRIVE attempt with model, direction, session (date), bend_traversal,
    bend_clean, completion, n_departures, path_m, speed_mean_mps, abs_d_mean_m, d_at_corner_apex_m."""
    groups: dict = {}
    for r in rows:
        if not r.get("drive") or not r.get("model") or not r.get("direction"):
            continue
        groups.setdefault(tuple(r.get(k) for k in keys), []).append(r)
    out = []
    for key, g in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        n = len(g)
        bt = [r for r in g if r.get("bend_traversal")]
        kb = sum(1 for r in bt if r.get("bend_clean"))
        kc = sum(1 for r in g if r.get("completion"))
        n_dep = sum(r.get("n_departures", 0) for r in g)
        dist = sum(r.get("path_m", 0) for r in g)
        att_dep = sum(1 for r in g if r.get("n_departures", 0) == 0)
        sp = [r["speed_mean_mps"] for r in g if r.get("speed_mean_mps") is not None]
        ad = [r["abs_d_mean_m"] for r in g if r.get("abs_d_mean_m") is not None]
        apex = [r["d_at_corner_apex_m"] for r in g if r.get("d_at_corner_apex_m") is not None]
        row = dict(zip(keys, key))
        row.update(
            n_videos=len({r.get("video") for r in g}), n_attempts=n, distance_m=round(dist, 2),
            n_bend_traversals=len(bt), bend_clean=kb,
            bend_clean_rate=round(kb / len(bt), 3) if bt else None,
            bend_clean_ci90=[round(x, 3) for x in wilson(kb, len(bt))] if bt else None,
            completions=kc, completion_rate=round(kc / n, 3), completion_ci90=[round(x, 3) for x in wilson(kc, n)],
            no_departure_rate=round(att_dep / n, 3), no_departure_ci90=[round(x, 3) for x in wilson(att_dep, n)],
            departures_per_m=round(n_dep / dist, 3) if dist > 0 else None,
            speed_mean_mps=round(float(np.mean(sp)), 3) if sp else None,
            abs_d_mean_m=round(float(np.mean(ad)), 3) if ad else None,
            d_corner_apex_mean_m=round(float(np.mean(apex)), 3) if apex else None, n_apex=len(apex))
        out.append(row)
    return out
