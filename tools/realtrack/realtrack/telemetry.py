"""Car telemetry: find the kit run of a video, align the car clock to video time, look up the
commanded steering/throttle per frame, and estimate the command->response latency.

Clocks. The car's clock is not wall-clock (it reads March 2021), so alignment uses events:
  * GO anchor: the first servo command (`*_servo.csv` row 0, t_rx_ns) <-> the video time at which
    the car, standing on the floor and visible, starts to move. The car must be on the track at
    GO (`car-kit` asks for it), so this is the cleanest event in the current data. Its own delay
    (command -> wheels turning -> 1 cm of motion, ~0.1-0.3 s) is inside the anchor.
  * STOP check: the last command (session limit) <-> the car coasting to a stop, when visible.
  * WALL-CLOCK check: `car-kit fetch` copies the run files right after the stop, so the lcc mtime
    of *_servo.csv (kept by `rsync -a`) is the wall time ~FETCH_DELAY_S after the last command;
    with the video's start time from its file name (1 s resolution) this places the first
    command in the video to about +-1 s. A GO anchor that disagrees with it by more than
    GO_TOL_S is rejected (the visible "start from rest" was a later placement), and the wall
    clock is used instead. FETCH_DELAY_S = 9.0 s is the median over the GO anchors that agree
    (2026-10-17: R18, R19, R30, R31, R32 at 9.0-11.2 s).
Every latency below is therefore relative to the GO anchor (it includes the clock-offset error
of that anchor). An absolute latency needs a sync event both clocks see (proposed in the report:
the kit blinks the tail LED at GO and logs the car-clock time).
"""
from __future__ import annotations

import csv
import datetime as _dt
import glob
import os
import re

import numpy as np


FETCH_DELAY_S = 9.0
GO_TOL_S = 2.5
BOOT_JUMP_S = 60.0     # a change of (wall - car clock) larger than this = the car rebooted
LATE_FETCH_S = 5.0     # a run whose own fetch mtime is this far off its boot's median was fetched late


def wall_clock_offset(run: dict, video_start, delay: float = FETCH_DELAY_S) -> float | None:
    """Video time of the run's first command (see the module doc). Uses the boot clock
    (`boot_clock`, attached by `load_run(..., telemetry_dir)`) when present, else this run's own
    log-file mtime minus the fetch delay."""
    import datetime as _d
    if video_start is None:
        return None
    if run.get("wall_first_cmd") is not None:
        first = run["wall_first_cmd"]
    else:
        mt = run.get("servo_mtime")
        if mt is None:
            return None
        fetch = _d.datetime.fromtimestamp(mt)
        session = (run["t_ns"][-1] - run["t_ns"][0]) / 1e9
        first = fetch - _d.timedelta(seconds=session + delay)
    off = (first - video_start).total_seconds()
    return off if -120 < off < 600 else None


def _calibration_csv_times(telemetry_dir: str) -> dict:
    """run_id -> laptop wall time of the row the car-kit maneuver tools print at the END of a
    run (`calibration_runs.csv`, copied next to the captures in <telemetry>/maneuvers/)."""
    p = os.path.join(telemetry_dir, "maneuvers", "calibration_runs.csv")
    out = {}
    if os.path.exists(p):
        for r in csv.DictReader(open(p)):
            try:
                out[r["run_id"]] = _dt.datetime.fromisoformat(r["time"])
            except (KeyError, ValueError):
                continue
    return out


def maneuver_rows(telemetry_dir: str | None) -> list[dict]:
    """RUNS.md-like rows for the car-kit maneuver captures copied to <telemetry>/maneuvers/<run_id>/
    (commands.csv + run.json, from lcc ~/Deepracer/stats/captures/maneuvers/). They have no RUNS.md
    row; `time` is the laptop time of their calibration_runs.csv row (the run's end)."""
    if not telemetry_dir:
        return []
    import json
    times = _calibration_csv_times(telemetry_dir)
    rows = []
    for p in sorted(glob.glob(os.path.join(telemetry_dir, "maneuvers", "*", "run.json"))):
        j = json.load(open(p))
        rid = j.get("run_id") or os.path.basename(os.path.dirname(p))
        segs = j.get("segments") or []
        thr = max((float(s[1]) for s in segs), default=None)
        dur = sum(float(s[2]) for s in segs) + float(j.get("ramp_s") or 0)
        t_end = times.get(rid)
        rows.append(dict(run=rid, time=t_end.replace(second=0, microsecond=0) if t_end else None,
                         model_short=f"maneuver-{j.get('preset')}", model_folder=f"maneuver-{j.get('preset')}",
                         throttle=thr, session_s=dur, ended_by="maneuver", note=f"segments={segs}",
                         dir=os.path.dirname(p), kind="maneuver", wall_end=t_end))
    return [r for r in rows if r["time"] is not None]


def all_runs(telemetry_dir: str | None) -> list[dict]:
    """RUNS.md rows plus the maneuver captures (see `maneuver_rows`)."""
    if not telemetry_dir:
        return []
    return parse_runs_md(os.path.join(telemetry_dir, "RUNS.md")) + maneuver_rows(telemetry_dir)


def _log_file(run_dir: str) -> str | None:
    for pat in ("*_servo.csv", "*_e2e.csv", "commands.csv"):
        f = sorted(glob.glob(os.path.join(run_dir, pat)))
        if f:
            return f[0]
    return None


_BOOT_CACHE: dict = {}


def boot_clock(telemetry_dir: str, delay: float = FETCH_DELAY_S) -> dict:
    """Per run: the wall time of its first command from the car clock and the boot's clock offset.

    The car clock (2021) is continuous within a boot. For every kit run, (log mtime - delay) -
    last command time is that boot's wall-minus-car offset; their median over the boot is robust to
    runs fetched late (RUNS.md 'recorded afterwards', e.g. R42/R47 on 10-17, whose mtimes are
    20 min after the run). Maneuver captures (car-clock mtimes) take the offset from their
    calibration_runs.csv row time, matched to the boot it agrees with. Returns
    {run: dict(wall_first_cmd, offset_s, boot, own_offset_s, late_fetch, source)}."""
    key = (os.path.abspath(telemetry_dir), delay)
    if key in _BOOT_CACHE:
        return _BOOT_CACHE[key]
    recs = []
    for d in sorted(glob.glob(os.path.join(telemetry_dir, "R*"))):
        f = _log_file(d)
        if not f or os.path.basename(f) == "commands.csv":
            continue
        t = _read_times(f)
        if t is None:
            continue
        own = (os.path.getmtime(f) - delay) - t[-1] / 1e9
        recs.append(dict(run=os.path.basename(d), first=t[0] / 1e9, last=t[-1] / 1e9, own=own, mtime=os.path.getmtime(f)))
    recs.sort(key=lambda r: _run_order(r["run"]))
    # cluster the per-run offsets (single linkage, BOOT_JUMP_S): a cluster of >= 2 runs is a boot;
    # a lone run is a late fetch (or a one-run boot) and joins the boot of the run before it when
    # the car clock is continuous with that run (no reset in between)
    order = sorted(range(len(recs)), key=lambda i: recs[i]["own"])
    cl = [-1] * len(recs)
    c = -1
    for k, i in enumerate(order):
        if k == 0 or recs[i]["own"] - recs[order[k - 1]]["own"] > BOOT_JUMP_S:
            c += 1
        cl[i] = c
    sizes = {k: cl.count(k) for k in set(cl)}
    late = [False] * len(recs)
    for i in range(len(recs)):
        if sizes[cl[i]] == 1 and i > 0 and sizes[cl[i - 1]] > 1 and recs[i]["first"] > recs[i - 1]["last"]:
            cl[i], late[i] = cl[i - 1], True
    med = {}
    for k in set(cl):
        own = [recs[i]["own"] for i in range(len(recs)) if cl[i] == k and not late[i]]
        med[k] = float(np.median(own)) if own else None
    out = {}
    for i, x in enumerate(recs):
        m = med[cl[i]] if med[cl[i]] is not None else x["own"]
        n = sum(1 for j in range(len(recs)) if cl[j] == cl[i] and not late[j])
        out[x["run"]] = dict(wall_first_cmd=_dt.datetime.fromtimestamp(x["first"] + m), offset_s=m, boot=cl[i],
                             own_offset_s=x["own"], late_fetch=late[i],
                             source=f"boot clock (median of {n} runs' log mtime - {delay:.0f} s fetch delay)")
    med_list = [(k, m) for k, m in med.items() if m is not None]
    for row in maneuver_rows(telemetry_dir):
        f = _log_file(row["dir"])
        t = _read_times(f) if f else None
        if t is None or row.get("wall_end") is None:
            continue
        own = row["wall_end"].timestamp() - t[-1] / 1e9
        cand = [(abs(own - m), bi, m) for bi, m in med_list if abs(own - m) <= BOOT_JUMP_S]
        if cand:
            _, bi, m = min(cand)
            src = "boot clock (matched by its calibration_runs.csv row time)"
        else:
            bi, m, src = None, own, "calibration_runs.csv row time (end of run, 1 s resolution)"
        out[row["run"]] = dict(wall_first_cmd=_dt.datetime.fromtimestamp(t[0] / 1e9 + m), offset_s=m, boot=bi,
                               own_offset_s=own, late_fetch=False, source=src)
    _BOOT_CACHE[key] = out
    return out


def _run_order(name: str):
    """R05 < R05b < R07 < ... < R48 (the kit's creation order)."""
    m = re.match(r"R(\d+)(.*)", name)
    return (int(m.group(1)), m.group(2)) if m else (10 ** 6, name)


def _read_times(path: str):
    """The car-clock command times (int ns) of one log file, any of the three formats."""
    col = None
    t = []
    with open(path) as f:
        rd = csv.DictReader(f)
        for c in ("t_rx_ns", "t_ns"):
            if rd.fieldnames and c in rd.fieldnames:
                col = c
                break
        if col is None:
            return None
        for r in rd:
            try:
                t.append(int(r[col]))
            except (TypeError, ValueError):
                continue
    return np.array(t, dtype=np.int64) if t else None


def parse_runs_md(path: str) -> list[dict]:
    """Rows of the kit's RUNS.md table: run, time (local), model, throttle, seconds, ..."""
    rows = []
    if not os.path.exists(path):
        return rows
    for line in open(path):
        if not line.startswith("| R"):
            continue
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        try:
            t = _dt.datetime.strptime(c[1], "%Y-%m-%d %H:%M")
        except ValueError:
            continue
        m = re.match(r"(\S+)(?:\s+\((.+)\))?", c[2])
        rows.append(dict(run=c[0], time=t, model_short=m.group(1) if m else c[2],
                         model_folder=(m.group(2) if m and m.group(2) else (m.group(1) if m else c[2])),
                         throttle=float(c[3]) if re.match(r"^[\d.]+$", c[3]) else None,
                         session_s=float(c[4]) if re.match(r"^[\d.]+$", c[4]) else None,
                         ended_by=c[5], note=c[-1] if len(c) > 11 else ""))
    return rows


def find_run(runs: list[dict], start: _dt.datetime | None, duration_s: float, model=None, throttle=None):
    """The kit run whose start minute falls inside the video (-1 min / +1 min slack). Ties go to
    the run whose model/throttle match the monitor label, then to the nearest time."""
    if start is None:
        return None, "no video start time"
    end = start + _dt.timedelta(seconds=duration_s)
    cands = [r for r in runs if start - _dt.timedelta(minutes=1) <= r["time"] <= end + _dt.timedelta(minutes=1)]
    if not cands:
        return None, "no kit run within the video's time window"

    def score(r):
        sc = abs((r["time"] - start).total_seconds() - 30)
        if model and model in (r["model_short"], r["model_folder"]):
            sc -= 1000
        if throttle is not None and r["throttle"] is not None and abs(r["throttle"] - throttle) < 0.005:
            sc -= 500
        return sc

    cands.sort(key=score)
    return cands[0], f"{len(cands)} candidate(s) in the time window"


# column names of the three command-log formats: (time, steer, throttle)
LOG_FORMATS = {
    "servo": ("t_rx_ns", "angle", "throttle"),                 # kit runs, fast/stock node (R*_servo.csv)
    "e2e": ("t_ns", "angle_ratio", "throttle_ratio"),          # perception-chain runs (R*_e2e.csv, R38-R40)
    "maneuver": ("t_ns", "angle", "throttle"),                 # car-kit maneuvers (captures/.../commands.csv)
}


def load_run(run_dir: str, telemetry_dir: str | None = None) -> dict | None:
    """The commands of one run: t_ns (car clock), steer, throttle (what was sent to the servo/ESC),
    from *_servo.csv, *_e2e.csv or a maneuver's commands.csv. A maneuver's leading zero-throttle
    commands (the countdown hold) are dropped, so its first command is the start of the throttle
    ramp. With `telemetry_dir`, the boot clock (`boot_clock`) is attached as `wall_first_cmd`."""
    f = _log_file(run_dir)
    if not f:
        return None
    name = os.path.basename(f)
    kind = "servo" if name.endswith("_servo.csv") else ("e2e" if name.endswith("_e2e.csv") else "maneuver")
    ct, ca, cth = LOG_FORMATS[kind]
    t, a, th = [], [], []
    with open(f) as fh:
        for r in csv.DictReader(fh):
            try:
                t.append(int(r[ct]))
                a.append(float(r[ca]))
                th.append(float(r[cth]))
            except (KeyError, TypeError, ValueError):
                continue
    if not t:
        return None
    t = np.array(t, dtype=np.int64)
    a, th = np.array(a), np.array(th)
    out = dict(log_format=kind, kind="maneuver" if kind == "maneuver" else "run")
    if kind == "maneuver":
        nz = np.flatnonzero(th > 0)
        if not len(nz):
            return None
        out["dropped_leading_zero_s"] = float((t[nz[0]] - t[0]) / 1e9)
        t, a, th = t[nz[0]:], a[nz[0]:], th[nz[0]:]
    out.update(t_ns=t, steer=a, throttle=th, servo_csv=f, servo_mtime=os.path.getmtime(f) if kind != "maneuver" else None)
    log = glob.glob(os.path.join(run_dir, "*_drive.log"))
    if log:
        txt = open(log[0]).read()
        m = re.search(r"throttle scale ([\d.]+)", txt) or re.search(r"throttle_scale[= ]([\d.]+)", txt)
        out["throttle_scale"] = float(m.group(1)) if m else None
        m = re.search(r"STOP: ([^\n]+)", txt) or re.search(r"\"stop_reason\": \"([^\"]+)\"", txt)
        out["stop_reason"] = m.group(1).strip() if m else None
    if telemetry_dir:
        bc = boot_clock(telemetry_dir).get(os.path.basename(os.path.normpath(run_dir)))
        if bc:
            # boot_clock keys the maneuver by its full command log; shift to the first ramp command
            shift = out.get("dropped_leading_zero_s", 0.0)
            out["wall_first_cmd"] = bc["wall_first_cmd"] + _dt.timedelta(seconds=shift)
            out["wall_clock"] = {k: (v.isoformat() if isinstance(v, _dt.datetime) else v) for k, v in bc.items()}
    return out


def motion_onset(t: np.ndarray, x: np.ndarray, y: np.ndarray, valid: np.ndarray, t_max: float = 30.0,
                 still_s: float = 0.4, move_m: float = 0.02):
    """First time the car, visible and still for >= still_s, has moved move_m from its rest point.
    Returns (t_onset, info) or (None, reason)."""
    idx = np.flatnonzero(valid & (t <= t_max))
    if len(idx) < 10:
        return None, "car not visible in the first seconds"
    for k, i in enumerate(idx):
        # rest window before i
        w = idx[(t[idx] >= t[i] - still_s) & (t[idx] <= t[i])]
        if len(w) < 6 or (t[w[-1]] - t[w[0]]) < 0.8 * still_s:
            continue
        rest = np.array([np.median(x[w]), np.median(y[w])])
        if np.max(np.hypot(x[w] - rest[0], y[w] - rest[1])) > move_m / 2:
            continue
        # look ahead: does it start moving within the next 0.5 s without a gap?
        nxt = idx[(t[idx] > t[i]) & (t[idx] <= t[i] + 0.6)]
        if len(nxt) < 5 or np.max(np.diff(t[np.r_[i, nxt]])) > 0.15:
            continue
        dd = np.hypot(x[nxt] - rest[0], y[nxt] - rest[1])
        j = np.flatnonzero(dd > move_m)
        if len(j) and dd[-1] > 3 * move_m:
            # interpolate the moment the displacement crossed move_m / 2 (onset)
            jj = nxt[: j[0] + 1]
            d_all = np.hypot(x[np.r_[i, jj]] - rest[0], y[np.r_[i, jj]] - rest[1])
            ts = t[np.r_[i, jj]]
            k0 = np.flatnonzero(d_all > move_m / 2)
            t_on = float(ts[k0[0]]) if len(k0) else float(t[nxt[j[0]]])
            return t_on, dict(rest_xy=rest.tolist(), rest_from=float(t[w[0]]))
    return None, "no visible start from rest"


def command_at(run: dict, t_car: np.ndarray):
    """Zero-order hold: the last command received at or before each car-clock time (s since the
    first command). Returns (steer, throttle, age_s); NaN outside the session."""
    tc = (run["t_ns"] - run["t_ns"][0]) / 1e9
    t_car = np.asarray(t_car, float)
    i = np.searchsorted(tc, t_car, side="right") - 1
    ok = (i >= 0) & (t_car <= tc[-1] + 0.2)
    steer = np.where(ok, run["steer"][np.clip(i, 0, None)], np.nan)
    thr = np.where(ok, run["throttle"][np.clip(i, 0, None)], np.nan)
    age = np.where(ok, t_car - tc[np.clip(i, 0, None)], np.nan)
    return steer, thr, age


def xcorr_lag(t: np.ndarray, resp: np.ndarray, run: dict, offset: float, groups: np.ndarray,
              lags=np.arange(-0.5, 1.001, 0.01), n_boot: int = 300, seed: int = 0) -> dict:
    """Lag tau maximising corr(steer_cmd(t - tau), response(t)) over the valid samples
    (t = video time, car time = t - offset). Confidence: bootstrap over attempts (groups)."""
    ok = np.isfinite(resp)
    t, resp, groups = t[ok], resp[ok], groups[ok]
    if len(t) < 30 or len(np.unique(groups)) < 1:
        return dict(ok=False, reason=f"too few valid samples ({len(t)})")
    C = np.full(len(lags), np.nan)
    cmd = np.stack([command_at(run, t - offset - L)[0] for L in lags])  # (n_lags, n)

    def corr_curve(sel):
        out = np.full(len(lags), np.nan)
        r = resp[sel]
        for k in range(len(lags)):
            c = cmd[k, sel]
            m = np.isfinite(c)
            if m.sum() > 20 and np.std(c[m]) > 1e-6 and np.std(r[m]) > 1e-9:
                out[k] = np.corrcoef(c[m], r[m])[0, 1]
        return out

    C = corr_curve(np.ones(len(t), bool))
    if not np.isfinite(C).any():
        return dict(ok=False, reason="no overlap between commands and valid video samples")
    sign = np.sign(C[np.nanargmax(np.abs(C))])
    k = int(np.nanargmax(sign * C))
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    boots = []
    for _ in range(n_boot if len(ug) >= 2 else 0):
        pick = rng.choice(ug, len(ug), replace=True)
        sel = np.isin(groups, pick)
        cb = corr_curve(sel)
        if np.isfinite(cb).any():
            boots.append(lags[int(np.nanargmax(sign * cb))])
    out = dict(ok=True, lag_s=float(lags[k]), peak_corr=float(C[k]), sign=int(sign),
               n_samples=int(len(t)), n_attempts=int(len(ug)), curve_lags=lags.tolist(),
               curve_corr=[None if not np.isfinite(v) else float(v) for v in C])
    if boots:
        out["lag_ci90_s"] = [float(np.percentile(boots, 5)), float(np.percentile(boots, 95))]
        out["lag_boot_sd_s"] = float(np.std(boots))
    return out
