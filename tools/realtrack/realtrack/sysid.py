"""System identification of the car's actuators from the outside-camera runs: command -> response.

    realtrack sysid --telemetry <runs_dir> [--out runs/] [--h-led-alt 0.06 0.12]
        -> <out>/sysid/{sysid.json, sysid.md, steering_response.png, speed_vs_throttle.png,
                        alignment.png, steer_samples.parquet, quasi_steady.parquet}

Inputs: every scored video (<out>/<date>/<video>/frames.parquet + metrics.json) whose kit run (or
car-kit maneuver) has a command log, joined through the pipeline's alignment (telemetry.py).

1. ALIGNMENT, per run, the best available without a sync event. offset0 = the pipeline's video time
   of the first command: the GO anchor (motion onset from rest) where accepted, else the boot wall
   clock shifted by the median (GO - wall) of the runs that have both (calibrate_wall_clock; its
   scatter is the wall clock's error). Then L_run = the lag maximising the correlation of the
   high-passed steering command with the high-passed curvature (left-positive sign fixed: servo
   angle > 0 = left), searched over +-LAG_MAX_GO on the GO runs and within +-LAG_WIN of their
   consensus on the others (align_runs); 90 % interval by a bootstrap over the run's attempts. Runs
   with a weak or ill-defined peak are not used for the steering or throttle fits. L_run is the
   steering response delay RELATIVE to the GO anchor; the anchor's own command -> first-motion
   delay is unknown, so there is no absolute latency.
2. STEERING MAP, fitted on every moving sample (speed >= V_MIN, >= EDGE_S inside an attempt,
   |d| <= D_MAX) as an output-error model (fit_steer_dynamic): the aligned command (plus a global
   extra delay dL on a grid) -> the static map
       kappa(u) = clip(k0 + cL*u (u >= 0) | k0 + cR*u (u < 0), -KR, KL)
   -> a first-order servo lag tau -> the measurement's own +-0.25 s smoothing (Savitzky-Golay)
   -> the measured curvature; robust (soft-L1); cluster bootstrap over videos for 90 % intervals.
   The policies weave, so few samples sit on a settled command; the static fit on those
   ("held": the command within +-HOLD_TOL over [t - HOLD_PRE, t + HOLD_POST]) is the cross-check.
   Converted to the kinematic bicycle (rear axle; the LED sits there): delta = atan(kappa * L).
3. THROTTLE -> SPEED: dv/dt = (vss(T(t - L_run - dT)) - v) / tau, vss(T) = kv * max(T - T0, 0),
   simulated per attempt from its first speed sample (Euler, 1/60 s), robust fit of (kv, T0, tau)
   on a grid of the extra throttle delay dT; cluster bootstrap over runs.
4. MANEUVERS (car-straight at a fixed throttle, zero steering): speed during the hold and the
   curvature at u = 0 (the steering bias), each with its own interval.
5. LED HEIGHT: positions re-projected at other LED heights, kinematics recomputed, every fit
   repeated: the parallax uncertainty of each number (geometry.H_LED_M = 9 cm, the user's ruler
   measurement of 2026-11-09; centre vs top of the LED not yet confirmed; 0.12 was the old assumption).
"""
from __future__ import annotations

import glob
import json
import math
import os

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import lfilter

from . import kinematics, telemetry
from .geometry import H_LED_ALT_M, H_LED_ASSUMED_BEFORE_MEASUREMENT_M, H_LED_M, Camera

WHEELBASE_M = 0.163974      # deepracer-genesis physics/limits.py WHEELBASE_M
SIM_LOCK_DEG = 30.0         # deepracer-genesis MAX_STEERING_DEG: command 1 = 30 deg
# deepracer-genesis' current values (read-only: physics/limits.py, examples/camera.py, envs/mdp.py) and
# their status in docs/reference/calibration.md, for the comparison table in sysid.md
GENESIS = dict(max_steering_deg=30.0, steer_asym_ratio=(1 / 1.7, 1.7), steer_asym_trim=0.12,
               throttle_scale=0.45, throttle_deadband=0.35, min_speed=0.1, max_speed=4.0,
               latency_ms=(30.0, 90.0), latency_jitter_ms=15.0)
LAG_MAX = 1.5          # lag axis of the stored curves (s)
LAG_STEP = 0.02
LAG_MAX_GO = 1.0       # stage-1 search on the GO-anchored runs
LAG_WIN = 0.45         # stage-2 search window around the GO consensus (~2 sd of the GO - wall scatter)
HP_HALF_S = 0.5        # high-pass for the lag search: minus the centred +-0.5 s mean
MIN_PEAK_CORR = 0.30    # stage 2 (own lag accepted)
MIN_PEAK_CORR_GO = 0.35 # stage 1 (a GO run's lag enters the consensus)
MAX_LAG_CI_S = 0.30
V_MIN = 0.30
EDGE_S = 0.30
D_MAX = 0.60
HOLD_TOL = 0.15        # the held-command cross-check (the dynamic fit uses every moving sample)
HOLD_PRE = 0.30
HOLD_POST = 0.15
SIM_DT = 1 / 60
N_BOOT = 400


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------


def _recompute_kinematics(fr: pd.DataFrame, cam: Camera, h: float) -> pd.DataFrame:
    """Positions at LED height h from the pixel track; kinematics per attempt (same validity)."""
    fr = fr.copy()
    px = fr[["led_u_px", "led_v_px"]].to_numpy(float)
    ok = np.isfinite(px).all(1)
    xy = np.full((len(fr), 2), np.nan)
    xy[ok] = cam.backproject(px[ok], z=h)
    fr["x_m"], fr["y_m"] = xy[:, 0], xy[:, 1]
    t = fr["t_video_s"].to_numpy(float)
    valid = fr["valid"].to_numpy(bool)
    att = fr["attempt"].to_numpy(int)
    sp = np.full(len(fr), np.nan)
    ku = np.full(len(fr), np.nan)
    for a in np.unique(att[att >= 0]):
        idx = np.flatnonzero((att == a) & valid)
        if len(idx) < 5:
            continue
        k = kinematics.kinematics(t[idx], xy[idx, 0], xy[idx, 1])
        sp[idx], ku[idx] = k["speed"], k["curvature"]
    fr["speed_mps"], fr["curvature_1pm"] = sp, ku
    return fr


def collect(out_root: str, telemetry_dir: str, h_led: float | None = None) -> list[dict]:
    """One dict per scored video that has a command log and an alignment."""
    runs = []
    for mp in sorted(glob.glob(os.path.join(out_root, "*", "*", "metrics.json"))):
        if os.sep + "sysid" + os.sep in mp:
            continue
        m = json.load(open(mp))
        if m.get("status") != "ok":
            continue
        rid = (m.get("run_match") or {}).get("run")
        al = m.get("alignment") or {}
        if not rid or al.get("video_t_of_first_command") is None:
            continue
        row = next((r for r in telemetry.all_runs(telemetry_dir) if r["run"] == rid), None)
        rdir = (row or {}).get("dir") or os.path.join(telemetry_dir, rid)
        cmd = telemetry.load_run(rdir, telemetry_dir)
        if cmd is None:
            continue
        d = os.path.dirname(mp)
        fr = pd.read_parquet(os.path.join(d, "frames.parquet"))
        h_run = float(m.get("h_led_m") or H_LED_ASSUMED_BEFORE_MEASUREMENT_M)   # the height the saved positions were projected at
        if h_led is not None and abs(h_led - h_run) > 1e-9:
            cam = Camera.from_dict(m["calibration"]["camera"])
            cam = cam.scaled(m["resolution"][0] / cam.width)
            fr = _recompute_kinematics(fr, cam, h_led)
        runs.append(dict(video=m["name"], session=m.get("session"), run=rid, model=m.get("model"), h_led_m=h_led if h_led is not None else h_run,
                         throttle_scale=m.get("throttle"), kind=cmd.get("kind"), method=al.get("method", ""),
                         fine=bool(al.get("fine")), offset0=float(al["video_t_of_first_command"]), cmd=cmd,
                         t=fr["t_video_s"].to_numpy(float), valid=fr["valid"].to_numpy(bool),
                         attempt=fr["attempt"].to_numpy(int), speed=fr["speed_mps"].to_numpy(float),
                         curv=fr["curvature_1pm"].to_numpy(float), s=fr["s_m"].to_numpy(float),
                         d=fr["d_m"].to_numpy(float), x=fr["x_m"].to_numpy(float), y=fr["y_m"].to_numpy(float),
                         placement=(m.get("calibration") or {}).get("placement"),
                         cam_height_m=_cam_height(m), wall0=al.get("wall_clock_video_t_of_first_command"),
                         calib_quality=(m.get("calibration") or {}).get("quality")))
    return runs


def calibrate_wall_clock(runs: list[dict]) -> dict:
    """The boot wall clock vs the GO anchor on the runs that have both: (GO - wall) is a fixed offset
    (phone clock vs laptop clock, the video name's 1 s truncation, the anchor's motion delay) plus
    scatter. The wall-clock-only runs get offset0 = wall + median(GO - wall), so every run starts
    from the GO-anchor convention; the scatter is their alignment error before the xcorr refinement."""
    diffs = [(r["video"], r["offset0"] - r["wall0"]) for r in runs
             if r["fine"] and r["wall0"] is not None and r["kind"] != "maneuver"]
    if len(diffs) < 3:
        return dict(n=len(diffs), applied=False)
    v = np.array([d for _, d in diffs])
    corr = float(np.median(v))
    for r in runs:
        if not r["fine"] and r["wall0"] is not None:
            r["offset0_wall"] = r["offset0"]
            r["offset0"] = r["wall0"] + corr
            r["method"] = r["method"] + f" + GO-calibrated {corr:+.2f} s"
    return dict(n=len(diffs), applied=True, median_go_minus_wall_s=corr, sd_s=float(np.std(v, ddof=1)),
                min_s=float(v.min()), max_s=float(v.max()), per_run={k: float(d) for k, d in diffs})


def _cam_height(m: dict) -> float | None:
    try:
        return Camera.from_dict(m["calibration"]["camera"]).height_above_floor
    except (KeyError, TypeError, ValueError):
        return None


def _edge_ok(t: np.ndarray, attempt: np.ndarray, valid: np.ndarray, edge: float = EDGE_S) -> np.ndarray:
    """Samples at least `edge` s inside their attempt's valid span (smoothing windows are clipped
    at attempt edges)."""
    ok = np.zeros(len(t), bool)
    for a in np.unique(attempt[attempt >= 0]):
        idx = np.flatnonzero((attempt == a) & valid)
        if len(idx) < 2:
            continue
        t0, t1 = t[idx[0]], t[idx[-1]]
        ok[idx] = (t[idx] >= t0 + edge) & (t[idx] <= t1 - edge)
    return ok


# --------------------------------------------------------------------------------------
# alignment
# --------------------------------------------------------------------------------------


def _hp_windows(t: np.ndarray, g: np.ndarray, half: float):
    """Per sample, the index window [lo, hi) of the samples within +-half s in its attempt (the
    samples of one attempt are contiguous and time-sorted)."""
    lo = np.empty(len(t), int)
    hi = np.empty(len(t), int)
    for a in np.unique(g):
        idx = np.flatnonzero(g == a)
        ta = t[idx]
        lo[idx] = idx[0] + np.searchsorted(ta, ta - half, "left")
        hi[idx] = idx[0] + np.searchsorted(ta, ta + half, "right")
    return lo, hi


def highpass(x: np.ndarray, lo: np.ndarray, hi: np.ndarray, min_n: int = 5) -> np.ndarray:
    """x minus its centred moving mean over the windows (NaN-aware)."""
    f = np.isfinite(x)
    c = np.r_[0.0, np.cumsum(np.where(f, x, 0.0))]
    n = np.r_[0, np.cumsum(f)]
    cnt = n[hi] - n[lo]
    return np.where(f & (cnt >= min_n), x - (c[hi] - c[lo]) / np.maximum(cnt, 1), np.nan)


def _rowcorr(X: np.ndarray, y: np.ndarray, min_n: int = 30) -> np.ndarray:
    """corr(X[k], y) per row, over the entries finite in both."""
    m = np.isfinite(X) & np.isfinite(y)[None, :]
    n = m.sum(1)
    Xm = np.where(m, X, 0.0)
    Ym = np.where(m, y[None, :], 0.0)
    mx = Xm.sum(1) / np.maximum(n, 1)
    my = Ym.sum(1) / np.maximum(n, 1)
    dx = np.where(m, X - mx[:, None], 0.0)
    dy = np.where(m, y[None, :] - my[:, None], 0.0)
    num = (dx * dy).sum(1)
    den = np.sqrt((dx ** 2).sum(1) * (dy ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = num / den
    r[(n < min_n) | ~np.isfinite(r)] = np.nan
    return r


def align_run(r: dict, window=(-LAG_MAX, LAG_MAX), n_boot: int = 200, seed: int = 0) -> dict:
    """Steering-response alignment of one run (module doc, step 1): the lag L in `window` that
    maximises corr(hp(steer_cmd(t - offset0 - L)), hp(curvature(t))), hp = minus the centred
    +-HP_HALF_S mean within the attempt. The policies weave at ~1-1.5 Hz, so the raw correlation is
    broad and biased by the slow part (the bend); the high-passed one is sharp but periodic, which
    is why wall-clock runs are searched only near the GO-anchor consensus (align_runs)."""
    lags_all = np.arange(-LAG_MAX, LAG_MAX + 1e-9, LAG_STEP)
    sel = r["valid"] & np.isfinite(r["curv"]) & (np.nan_to_num(r["speed"]) >= V_MIN)
    t, k, g = r["t"][sel], r["curv"][sel], r["attempt"][sel]
    out = dict(video=r["video"], run=r["run"], method=r["method"], fine=r["fine"], n=int(sel.sum()),
               n_attempts=int(len(np.unique(g))), window=[float(window[0]), float(window[1])])
    if sel.sum() < 40:
        out.update(ok=False, reason=f"too few moving samples ({int(sel.sum())})")
        return out
    lo, hi = _hp_windows(t, g, HP_HALF_S)
    kh = highpass(k, lo, hi)
    U = np.stack([highpass(telemetry.command_at(r["cmd"], t - r["offset0"] - L)[0], lo, hi) for L in lags_all])
    C_all = _rowcorr(U, kh)
    inwin = (lags_all >= window[0] - 1e-9) & (lags_all <= window[1] + 1e-9)
    C = np.where(inwin, C_all, np.nan)
    if not np.isfinite(C).any():
        out.update(ok=False, reason="no overlap between commands and the moving samples")
        return out
    i = int(np.nanargmax(C))
    wi = np.flatnonzero(inwin)
    out.update(lag_s=float(lags_all[i]), peak_corr=float(C[i]), lags=lags_all.tolist(),
               curve=[None if not np.isfinite(c) else float(c) for c in C_all],
               at_edge=bool(i in (wi[0], wi[-1])))
    rng = np.random.default_rng(seed)
    ug = np.unique(g)
    boots = []
    if len(ug) >= 2:
        for _ in range(n_boot):
            pick = rng.choice(ug, len(ug), replace=True)
            m = np.concatenate([np.flatnonzero(g == p) for p in pick])
            cb = _rowcorr(U[wi][:, m], kh[m])
            if np.isfinite(cb).any():
                boots.append(lags_all[wi][int(np.nanargmax(cb))])
    if boots:
        out["lag_ci90_s"] = [float(np.percentile(boots, 5)), float(np.percentile(boots, 95))]
    ci = out.get("lag_ci90_s")
    width = (ci[1] - ci[0]) if ci else float("inf")
    out["ok"] = bool(out["peak_corr"] >= MIN_PEAK_CORR and not out["at_edge"] and width <= MAX_LAG_CI_S)
    if not out["ok"]:
        out["reason"] = (f"peak corr {out['peak_corr']:.2f} < {MIN_PEAK_CORR}" if out["peak_corr"] < MIN_PEAK_CORR else
                         ("peak at the search-window edge" if out["at_edge"] else
                          f"lag interval {width:.2f} s > {MAX_LAG_CI_S}" if np.isfinite(width) else "one attempt only"))
    return out


def align_runs(runs: list[dict], n_boot: int = 200, wall_sd_s: float | None = None) -> tuple[dict, dict]:
    """Stage 1: GO-anchored runs searched over +-LAG_MAX_GO (accepted: peak corr >= MIN_PEAK_CORR_GO,
    not at the edge); the median accepted lag is the consensus L0. Stage 2: every run searched in
    L0 +- LAG_WIN, LAG_WIN ~ 2 sd of the GO - wall-clock scatter. Each run then gets the lag it is
    fitted with (`lag_used`) and a tier: 'xcorr' (its own peak, 90 % interval <= MAX_LAG_CI_S) or
    'prior' (L0; alignment error = the wall clock's scatter for wall runs)."""
    aligns, stage1 = {}, {}
    go = [r for r in runs if r["fine"] and r["kind"] != "maneuver"]
    for r in go:
        a = align_run(r, (-LAG_MAX_GO, LAG_MAX_GO), n_boot)
        a["accepted_stage1"] = bool(a.get("lag_s") is not None and a["peak_corr"] >= MIN_PEAK_CORR_GO and not a["at_edge"])
        stage1[r["video"]] = a
    ok = [a["lag_s"] for a in stage1.values() if a.get("accepted_stage1")]
    L0 = float(np.median(ok)) if len(ok) >= 2 else 0.0
    for r in runs:
        if r["kind"] == "maneuver":
            continue
        a = align_run(r, (L0 - LAG_WIN, L0 + LAG_WIN), n_boot)
        a["stage1"] = {k: stage1[r["video"]].get(k) for k in ("lag_s", "peak_corr", "lag_ci90_s", "accepted_stage1")} \
            if r["video"] in stage1 else None
        if a.get("ok"):
            a.update(lag_used=a["lag_s"], tier="xcorr")
        elif a.get("lag_s") is not None:   # a lag curve exists: the commands overlap the moving samples
            a.update(lag_used=L0, tier="prior", ok=True,
                     prior_error_s=(0.0 if r["fine"] else wall_sd_s))
        aligns[r["video"]] = a
    info = dict(L0_s=L0, n_go_accepted=len(ok), go_lags_s=ok, window_s=LAG_WIN, lag_max_go_s=LAG_MAX_GO,
                stage1={k: {kk: v.get(kk) for kk in ("run", "lag_s", "peak_corr", "lag_ci90_s", "accepted_stage1")}
                        for k, v in stage1.items()})
    return aligns, info


# --------------------------------------------------------------------------------------
# steering map
# --------------------------------------------------------------------------------------


def held_command(cmd: dict, t_car: np.ndarray, pre=HOLD_PRE, post=HOLD_POST, tol=HOLD_TOL):
    """(u(t), held) where held = the command stayed within +-tol of u(t) over [t - pre, t + post]."""
    tc = (cmd["t_ns"] - cmd["t_ns"][0]) / 1e9
    u_all = cmd["steer"]
    u = telemetry.command_at(cmd, t_car)[0]
    held = np.zeros(len(t_car), bool)
    i0 = np.searchsorted(tc, t_car - pre, side="right") - 1
    i1 = np.searchsorted(tc, t_car + post, side="right") - 1
    for j in range(len(t_car)):
        if not np.isfinite(u[j]) or i0[j] < 0 or i1[j] >= len(tc) or t_car[j] + post > tc[-1]:
            continue
        seg = u_all[i0[j]:i1[j] + 1]
        held[j] = bool(np.max(np.abs(seg - u[j])) <= tol)
    return u, held


def steer_samples(runs: list[dict], aligns: dict, tol=HOLD_TOL, pre=HOLD_PRE, post=HOLD_POST) -> pd.DataFrame:
    rows = []
    for r in runs:
        a = aligns.get(r["video"])
        if not a or not a.get("ok"):
            continue
        sel = (r["valid"] & np.isfinite(r["curv"]) & (np.nan_to_num(r["speed"]) >= V_MIN)
               & _edge_ok(r["t"], r["attempt"], r["valid"]) & (np.abs(np.nan_to_num(r["d"], nan=9)) <= D_MAX))
        idx = np.flatnonzero(sel)
        if not len(idx):
            continue
        tcar = r["t"][idx] - r["offset0"] - a["lag_used"]
        u, held = held_command(r["cmd"], tcar, pre, post, tol)
        thr = telemetry.command_at(r["cmd"], tcar)[1]
        rows.append(pd.DataFrame(dict(video=r["video"], run=r["run"], model=r["model"], kind=r["kind"],
                                      attempt=r["attempt"][idx], t=r["t"][idx], u=u, held=held,
                                      kappa=r["curv"][idx], speed=r["speed"][idx], throttle=thr, s=r["s"][idx],
                                      d=r["d"][idx])))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def steer_model(p, u, saturate=True):
    k0, cL, cR, KL, KR = p
    k = k0 + np.where(u >= 0, cL * u, cR * u)
    return np.clip(k, -KR, KL) if saturate else k


def fit_steer(u, k, saturate=True, f_scale=0.25) -> dict:
    u, k = np.asarray(u, float), np.asarray(k, float)
    m = np.isfinite(u) & np.isfinite(k)
    u, k = u[m], k[m]
    if len(u) < 20:
        return dict(ok=False, reason=f"{len(u)} samples")
    x0 = [0.0, 2.0, 2.0, max(0.5, np.percentile(k, 99)), max(0.5, -np.percentile(k, 1))]

    def res(p):
        return steer_model(p, u, saturate) - k
    lo = [-2, 0.0, 0.0, 0.2, 0.2]
    hi = [2, 10.0, 10.0, 5.0, 5.0]
    best = None
    for kl in (x0[3], 1.5, 2.5):
        for kr in (x0[4], 1.5, 2.5):
            p0 = [x0[0], x0[1], x0[2], kl, kr] if saturate else x0
            p0 = list(np.clip(p0, np.array(lo) + 1e-6, np.array(hi) - 1e-6))   # a start outside the bounds raises
            try:
                sol = least_squares(res, p0, loss="soft_l1", f_scale=f_scale, bounds=(lo, hi))
            except ValueError:
                continue
            if best is None or sol.cost < best.cost:
                best = sol
            if not saturate:
                break
        if not saturate:
            break
    if best is None:
        return dict(ok=False, reason="no converged fit")
    p = best.x
    k0, cL, cR, KL, KR = p
    out = dict(ok=True, n=int(len(u)), k0=float(k0), cL=float(cL), cR=float(cR),
               resid_mad=float(np.median(np.abs(best.fun))), cost=float(best.cost), saturate=saturate)
    # the commands where each side's line meets its lock (>= 1 = no saturation inside the range)
    out["u_sat_L"] = float((KL - k0) / cL) if (saturate and cL > 1e-6) else None
    out["u_sat_R"] = float((KR + k0) / cR) if (saturate and cR > 1e-6) else None
    out["kappa_at_u1_L"] = float(steer_model(p, np.array([1.0]), saturate)[0])
    out["kappa_at_u1_R"] = float(steer_model(p, np.array([-1.0]), saturate)[0])
    if saturate:
        out.update(KL=float(KL), KR=float(KR))
    out["u_straight"] = float(-k0 / cL) if k0 < 0 and cL > 1e-6 else (float(-k0 / cR) if cR > 1e-6 else None)
    return out


DYN_DT = 1 / 60
DYN_PRE_S = 1.0          # the servo state starts 1 s before an attempt's first sample
SG_HALF = 15             # +-15 grid steps = +-0.25 s: the measured curvature's smoothing window
DYN_DL = np.arange(-0.24, 0.161, 0.04)


def dyn_segments(runs: list[dict], aligns: dict) -> list[dict]:
    """Per attempt of an aligned run: the moving samples (as in steer_samples, without the hold
    filter) and the command on a uniform grid around them."""
    segs = []
    for r in runs:
        a = aligns.get(r["video"])
        if r["kind"] == "maneuver" or not a or not a.get("ok"):
            continue
        sel = (r["valid"] & np.isfinite(r["curv"]) & (np.nan_to_num(r["speed"]) >= V_MIN)
               & _edge_ok(r["t"], r["attempt"], r["valid"]) & (np.abs(np.nan_to_num(r["d"], nan=9)) <= D_MAX))
        for att in np.unique(r["attempt"][sel]):
            idx = np.flatnonzero(sel & (r["attempt"] == att))
            # scored only where the aligned run sends commands; on the grid before GO (the 1 s pre-roll of
            # an attempt that starts at GO) predict_kappa holds u = 0, the car standing on its marks
            idx = idx[np.isfinite(telemetry.command_at(r["cmd"], r["t"][idx] - r["offset0"] - a["lag_used"])[0])]
            if len(idx) < 8:
                continue
            t = r["t"][idx]
            grid = np.arange(t[0] - DYN_PRE_S, t[-1] + 0.3, DYN_DT)
            U = np.stack([telemetry.command_at(r["cmd"], grid - r["offset0"] - a["lag_used"] - dl)[0] for dl in DYN_DL])
            segs.append(dict(video=r["video"], run=r["run"], attempt=int(att), t=t, kappa=r["curv"][idx],
                             speed=r["speed"][idx], grid=grid, U=U))
    return segs


def predict_kappa(seg: dict, p, k_dl: int, sg: bool = True) -> np.ndarray:
    """Measured-curvature prediction: static map of the (aligned, shifted) command -> first-order
    servo lag tau -> the measurement's +-0.25 s smoothing -> the sample times."""
    from scipy.signal import savgol_filter
    k0, cL, cR, KL, KR, tau = p
    u = seg["U"][k_dl]
    u = np.where(np.isfinite(u), u, 0.0)
    kc = np.clip(k0 + np.where(u >= 0, cL * u, cR * u), -KR, KL)
    a = 1.0 - math.exp(-DYN_DT / max(tau, 1e-3))
    z, _ = lfilter([a], [1.0, -(1.0 - a)], kc[1:], zi=[(1.0 - a) * kc[0]])
    kt = np.r_[kc[0], z]
    if sg and len(kt) > 2 * SG_HALF + 1:
        kt = savgol_filter(kt, 2 * SG_HALF + 1, 2, mode="interp")
    return np.interp(seg["t"], seg["grid"], kt)


NO_LOCK = 50.0          # a curvature clip no sample reaches: the linear (no-lock) steering model


def fit_steer_dynamic(segs: list[dict], f_scale=0.25, dl_index=None, saturate: bool = True) -> dict:
    """Robust fit of (k0, cL, cR, KL, KR, tau) on every moving sample, on a grid of the extra
    global delay dL (relative to each run's alignment lag). saturate=False fits the linear L/R
    map without locks (KL = KR = NO_LOCK): the lock is only identified where samples reach it."""
    if not segs:
        return dict(ok=False, reason="no segments")
    y = np.concatenate([s["kappa"] for s in segs])
    best = None
    lo = [-2.0, 0.0, 0.0, 0.2, 0.2, 0.02]
    hi = [2.0, 10.0, 10.0, 5.0, 5.0, 1.0]
    keep = [0, 1, 2, 3, 4, 5] if saturate else [0, 1, 2, 5]

    def full(q):
        if saturate:
            return q
        return [q[0], q[1], q[2], NO_LOCK, NO_LOCK, q[3]]
    for k_dl in (range(len(DYN_DL)) if dl_index is None else [dl_index]):
        def res(q, k_dl=k_dl):
            p = full(q)
            return np.concatenate([predict_kappa(s, p, k_dl) for s in segs]) - y
        for p0 in ([0.0, 2.0, 2.0, 1.8, 1.8, 0.1], [-0.3, 2.5, 1.2, 2.0, 1.2, 0.15]):
            try:
                sol = least_squares(res, [p0[i] for i in keep], loss="soft_l1", f_scale=f_scale,
                                    bounds=([lo[i] for i in keep], [hi[i] for i in keep]))
            except ValueError:
                continue
            if best is None or sol.cost < best[0].cost:
                best = (sol, k_dl)
    sol, k_dl = best
    k0, cL, cR, KL, KR, tau = full(list(sol.x))
    f = dict(ok=True, n=int(len(y)), n_segments=len(segs), k0=float(k0), cL=float(cL), cR=float(cR), KL=float(KL),
             KR=float(KR), tau_s=float(tau), dL_s=float(DYN_DL[k_dl]), dl_index=int(k_dl), cost=float(sol.cost),
             resid_mad=float(np.median(np.abs(sol.fun))), saturate=saturate)
    f["kappa_at_u1_L"] = float(np.clip(k0 + cL, -KR, KL))
    f["kappa_at_u1_R"] = float(np.clip(k0 - cR, -KR, KL))
    f["u_sat_L"] = float((KL - k0) / cL) if (saturate and cL > 1e-6) else None
    f["u_sat_R"] = float((KR + k0) / cR) if (saturate and cR > 1e-6) else None
    f["u_straight"] = float(-k0 / cL) if k0 < 0 and cL > 1e-6 else (float(-k0 / cR) if cR > 1e-6 else None)
    # the fraction of the curvature variance this model explains (plain residuals, not the robust cost)
    ss = float(np.sum((y - np.mean(y)) ** 2))
    f["r2"] = 1.0 - float(np.sum(sol.fun ** 2)) / ss if ss > 0 else None
    return f


def boot_steer_dynamic(segs: list[dict], n_boot=200, seed=4, saturate: bool = True) -> dict:
    base = fit_steer_dynamic(segs, saturate=saturate)
    if not base.get("ok"):
        return dict(fit=base)
    vids = sorted({s["video"] for s in segs})
    rng = np.random.default_rng(seed)
    keys = ["k0", "cL", "cR", "KL", "KR", "tau_s", "dL_s", "kappa_at_u1_L", "kappa_at_u1_R"]
    dkeys = ["bias_deg", "lock_L_deg", "lock_R_deg", "gain_ratio_L_over_R", "genesis_trim_b", "genesis_gain_L",
             "genesis_gain_R", "u_straight", "gain_L_deg_per_unit", "gain_R_deg_per_unit"]
    B = {k: [] for k in keys + dkeys}
    near = [max(0, base["dl_index"] - 1), base["dl_index"], min(len(DYN_DL) - 1, base["dl_index"] + 1)]
    for _ in range(n_boot if len(vids) >= 3 else 0):
        pick = rng.choice(vids, len(vids), replace=True)
        sb = [s for v in pick for s in segs if s["video"] == v]
        f = None
        for k in sorted(set(near)):
            fk = fit_steer_dynamic(sb, dl_index=k, saturate=saturate)
            if fk.get("ok") and (f is None or fk["cost"] < f["cost"]):
                f = fk
        if f is None:
            continue
        dv = derived_steer(f)
        for kk in keys:
            B[kk].append(f[kk])
        for kk in dkeys:
            if dv.get(kk) is not None:
                B[kk].append(dv[kk])
    ci = {kk: [float(np.percentile(v, 5)), float(np.percentile(v, 95))] for kk, v in B.items() if len(v) >= 20}
    params = [list(x) for x in zip(B["k0"], B["cL"], B["cR"], B["KL"], B["KR"], B["tau_s"])]
    return dict(fit=base, derived=derived_steer(base), ci90=ci, n_boot=len(B["k0"]), n_videos=len(vids),
                boot_params=params)


def derived_steer(f: dict) -> dict:
    """Bicycle-model and genesis-unit versions of one steering fit."""
    L = WHEELBASE_M
    deg = math.degrees
    out = dict(
        bias_deg=deg(math.atan(f["k0"] * L)),
        lock_L_deg=deg(math.atan(f["kappa_at_u1_L"] * L)), lock_R_deg=deg(math.atan(-f["kappa_at_u1_R"] * L)),
        gain_ratio_L_over_R=(f["cL"] / f["cR"]) if f["cR"] > 1e-9 else None,
        gain_L_deg_per_unit=deg(math.atan(f["cL"] * L)), gain_R_deg_per_unit=deg(math.atan(f["cR"] * L)),
        u_straight=f.get("u_straight"),
    )
    # in genesis command units (command 1 = SIM_LOCK_DEG): s' = clip(s * g + b, -1, 1)
    out["genesis_trim_b"] = out["bias_deg"] / SIM_LOCK_DEG
    out["genesis_gain_L"] = out["gain_L_deg_per_unit"] / SIM_LOCK_DEG
    out["genesis_gain_R"] = out["gain_R_deg_per_unit"] / SIM_LOCK_DEG
    return out


def boot_steer(df: pd.DataFrame, saturate=True, n_boot=N_BOOT, seed=1) -> dict:
    """Point fit + cluster bootstrap (resampling videos) of the fit and its derived numbers."""
    base = fit_steer(df["u"], df["kappa"], saturate)
    if not base.get("ok"):
        return dict(fit=base)
    rng = np.random.default_rng(seed)
    vids = df["video"].unique()
    groups = {v: np.flatnonzero(df["video"].to_numpy() == v) for v in vids}
    keys = ["k0", "cL", "cR", "kappa_at_u1_L", "kappa_at_u1_R"] + (["KL", "KR"] if saturate else [])
    dkeys = ["bias_deg", "lock_L_deg", "lock_R_deg", "gain_ratio_L_over_R", "genesis_trim_b", "genesis_gain_L",
             "genesis_gain_R", "u_straight", "gain_L_deg_per_unit", "gain_R_deg_per_unit"]
    B = {k: [] for k in keys + dkeys}
    u, k = df["u"].to_numpy(), df["kappa"].to_numpy()
    for _ in range(n_boot if len(vids) >= 3 else 0):
        pick = rng.choice(vids, len(vids), replace=True)
        m = np.concatenate([groups[v] for v in pick])
        f = fit_steer(u[m], k[m], saturate)
        if not f.get("ok"):
            continue
        dv = derived_steer(f)
        for kk in keys:
            B[kk].append(f[kk])
        for kk in dkeys:
            if dv.get(kk) is not None:
                B[kk].append(dv[kk])
    der = derived_steer(base)
    ci = {kk: [float(np.percentile(v, 5)), float(np.percentile(v, 95))] for kk, v in B.items() if len(v) >= 20}
    return dict(fit=base, derived=der, ci90=ci, n_boot=len(B["k0"]), n_videos=int(len(vids)))


# --------------------------------------------------------------------------------------
# alignment-error perturbation: how far can the timing error move the steering fit?
# --------------------------------------------------------------------------------------

L0_SD_S = 0.10          # uncertainty of the prior L0 itself: robust sd (1.4826 MAD) of the six GO runs' own peak lags
                        # (-0.18, -0.28, +0.18, -0.18, +0.82, -0.14 s; n = 6 and periodic side peaks, so a rough value)
PERTURB_KEYS = ("bias_deg", "gain_L_deg_per_unit", "gain_R_deg_per_unit", "gain_ratio_L_over_R", "lock_L_deg",
                "lock_R_deg", "u_straight", "tau_s")


def alignment_error_sd(aligns: dict, info: dict, wall_sd_s: float | None, l0_sd_s: float = L0_SD_S,
                       stress: bool = False) -> dict:
    """Per aligned run: (sd of its own timing error, common-with-L0 flag). 'xcorr' runs: the sd of their own peak
    (90 % bootstrap interval / 3.29, at least 0.03 s). 'prior' runs: the prior's own error (a common L0 draw, `l0_sd_s`)
    plus, for wall-clock runs, the wall clock's scatter (`prior_error_s`, 0.24 s, from n = 6). stress=True: every
    prior run also gets the wall-clock scatter, the L0 uncertainty doubles and xcorr runs get at least 0.10 s."""
    out = {}
    for v, a in aligns.items():
        if not a.get("ok"):
            continue
        if a.get("tier") == "xcorr":
            ci = a.get("lag_ci90_s") or [a["lag_s"], a["lag_s"]]
            out[v] = dict(tier="xcorr", sd=max((ci[1] - ci[0]) / 3.29, 0.10 if stress else 0.03), common=False)
        else:
            pe = a.get("prior_error_s") or 0.0
            if stress:
                pe = wall_sd_s or 0.24
            out[v] = dict(tier="prior", sd=float(pe), common=True)
    return dict(per_run=out, l0_sd=(2 * l0_sd_s if stress else l0_sd_s))


_PERT = {}


def _perturb_once(i: int) -> dict:
    runs, aligns, spec, base_idx, seed = (_PERT[k] for k in ("runs", "aligns", "spec", "dl", "seed"))
    rng = np.random.default_rng(seed + i)
    common = rng.normal(0.0, spec["l0_sd"])
    al2 = {}
    for v, a in aligns.items():
        e = spec["per_run"].get(v)
        if e is None:
            al2[v] = a
            continue
        shift = (rng.normal(0.0, e["sd"]) + (common if e["common"] else 0.0)) * spec.get("scale", 1.0)
        al2[v] = dict(a, lag_used=a["lag_used"] + float(shift))
    segs = dyn_segments(runs, al2)
    near = sorted({max(0, base_idx - 1), base_idx, min(len(DYN_DL) - 1, base_idx + 1)})

    def fit(sg):
        best = None
        for k in near:
            f = fit_steer_dynamic(sg, dl_index=k, saturate=False)
            if f.get("ok") and (best is None or f["cost"] < best["cost"]):
                best = f
        if best is None:
            return None
        d = derived_steer(best)
        return {**{k: d.get(k) for k in PERTURB_KEYS if k != "tau_s"}, "tau_s": best["tau_s"]}
    vids = sorted({s["video"] for s in segs})
    pick = rng.choice(vids, len(vids), replace=True)
    return dict(perturb=fit(segs), combined=fit([s for v in pick for s in segs if s["video"] == v]))


def alignment_perturbation(runs: list[dict], aligns: dict, info: dict, wall_sd_s: float | None, base_fit: dict,
                           n: int = 200, seed: int = 11, workers: int = 6, stress: bool = False, lam: float = 1.0,
                           log=print) -> dict:
    """Re-fit the no-lock steering map n times with every run's alignment shifted by a draw from its own timing error
    (alignment_error_sd), once on the full data ('perturbed') and once on a video-resampled copy ('combined' =
    sampling + alignment). Returns the median and 5 - 95 % of each quantity."""
    spec = alignment_error_sd(aligns, info, wall_sd_s, stress=stress)
    spec["scale"] = math.sqrt(lam)
    _PERT.update(runs=runs, aligns=aligns, spec=spec, dl=int(base_fit["dl_index"]), seed=seed)
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers) as pool:
            res = pool.map(_perturb_once, range(n), chunksize=2)
    else:
        res = [_perturb_once(i) for i in range(n)]
    out = dict(n=n, seed=seed, stress=stress, lam=lam, l0_sd_s=spec["l0_sd"], wall_sd_s=wall_sd_s,
               per_run_sd_s={v: round(e["sd"], 3) for v, e in spec["per_run"].items()})
    for mode in ("perturb", "combined"):
        rows = [r[mode] for r in res if r.get(mode)]
        out[mode] = dict(n_ok=len(rows), **{k: dict(median=float(np.median([r[k] for r in rows if r[k] is not None])),
                                                   p05=float(np.percentile([r[k] for r in rows if r[k] is not None], 5)),
                                                   p95=float(np.percentile([r[k] for r in rows if r[k] is not None], 95)))
                                            for k in PERTURB_KEYS if any(r[k] is not None for r in rows)})
        out[mode]["bias_samples_deg"] = [float(r["bias_deg"]) for r in rows]
    log(f"sysid: alignment perturbation{' (stress)' if stress else ''}: {n} draws, bias "
        f"{out['perturb']['bias_deg']['median']:.1f} [{out['perturb']['bias_deg']['p05']:.1f}, "
        f"{out['perturb']['bias_deg']['p95']:.1f}] deg; combined [{out['combined']['bias_deg']['p05']:.1f}, "
        f"{out['combined']['bias_deg']['p95']:.1f}]")
    return out


def sampling_summary(lin: dict) -> dict:
    """The sampling-only bootstrap of the no-lock fit in the same shape (median, 5 - 95 %), from boot_params."""
    P = np.array(lin.get("boot_params") or [])
    if not len(P):
        return {}
    d = [derived_steer(dict(k0=q[0], cL=q[1], cR=q[2], kappa_at_u1_L=q[0] + q[1], kappa_at_u1_R=q[0] - q[2],
                            u_straight=(-q[0] / q[1] if q[0] < 0 and q[1] > 1e-6 else None))) for q in P]
    out = {}
    for k in PERTURB_KEYS:
        v = [x[k] for x in d if x.get(k) is not None] if k != "tau_s" else [q[5] for q in P]
        if len(v) >= 20:
            out[k] = dict(median=float(np.median(v)), p05=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)))
    return out



# --------------------------------------------------------------------------------------
# throttle -> speed
# --------------------------------------------------------------------------------------


def _segments(runs, aligns, maneuvers=True):
    """Per attempt: (t_video, v_obs, sample mask, T(t) function inputs) for the speed model."""
    segs = []
    for r in runs:
        a = aligns.get(r["video"])
        if r["kind"] == "maneuver":
            if not maneuvers:
                continue
            lag = 0.0          # wall clock only (+-1 s): kept out of the fit, used as a check
        elif not a or not a.get("ok"):
            continue
        else:
            lag = a["lag_used"]
        for att in np.unique(r["attempt"][r["attempt"] >= 0]):
            idx = np.flatnonzero((r["attempt"] == att) & r["valid"] & np.isfinite(r["speed"]))
            # start where the car first moves on its own: before that it is being placed or held
            # (R29/R30 stand still under a 0.5-0.6 throttle for seconds, with the GO anchor rejected)
            mv = np.flatnonzero(r["speed"][idx] > 0.15)
            if not len(mv):
                continue
            idx = idx[mv[0]:]
            if len(idx) < 15 or np.hypot(*(np.c_[r["x"][idx], r["y"][idx]][-1] - np.c_[r["x"][idx], r["y"][idx]][0])) < 0.3:
                continue
            t = r["t"][idx]
            if t[-1] - t[0] < 1.0:
                continue
            ok = (np.abs(np.nan_to_num(r["d"][idx], nan=9)) <= D_MAX) & (r["s"][idx] > -3.088 + 0.35) & (r["s"][idx] < -0.10)
            # scored only while the session sends commands (before GO the car stands still for any
            # parameters, which only inflates n); the simulation still runs through with T = 0
            ok &= np.isfinite(telemetry.command_at(r["cmd"], t - r["offset0"] - lag)[1])
            if ok.sum() < 10:
                continue
            segs.append(dict(video=r["video"], run=r["run"], kind=r["kind"], attempt=int(att), t=t, v=r["speed"][idx],
                             ok=ok, cmd=r["cmd"], offset=r["offset0"] + lag))
    return segs


def simulate_speed(seg, kv, T0, tau, dT, dt=SIM_DT):
    t = seg["t"]
    grid = np.arange(t[0], t[-1] + dt / 2, dt)
    T = telemetry.command_at(seg["cmd"], grid - seg["offset"] - dT)[1]
    T = np.nan_to_num(T, nan=0.0)
    vss = kv * np.maximum(T - T0, 0.0)
    a = min(dt / max(tau, 1e-3), 1.0)
    v0 = float(seg["v"][0])
    # Euler v[i] = v[i-1] + a (vss[i-1] - v[i-1]) as a first-order IIR filter
    if len(grid) > 1:
        z, _ = lfilter([a], [1.0, -(1.0 - a)], vss[:-1], zi=[(1.0 - a) * v0])
        v = np.r_[v0, z]
    else:
        v = np.array([v0])
    return np.interp(t, grid, v)


def fit_speed(segs, dT_grid=np.arange(-0.6, 0.61, 0.1), f_scale=0.1) -> dict:
    segs = [s for s in segs if s["kind"] != "maneuver"]
    if not segs:
        return dict(ok=False, reason="no segments")
    best = None
    for dT in dT_grid:
        def res(p, dT=dT):
            out = []
            for s in segs:
                vp = simulate_speed(s, p[0], p[1], p[2], dT)
                out.append((vp - s["v"])[s["ok"]])
            return np.concatenate(out)
        try:
            sol = least_squares(res, [4.0, 0.25, 0.4], loss="soft_l1", f_scale=f_scale,
                                bounds=([0.5, 0.0, 0.05], [15.0, 0.6, 3.0]))
        except ValueError:
            continue
        if best is None or sol.cost < best[0].cost:
            best = (sol, dT)
    sol, dT = best
    kv, T0, tau = sol.x
    out = dict(ok=True, kv=float(kv), T0=float(T0), tau_s=float(tau), dT_s=float(dT), n=int(len(sol.fun)),
               n_segments=len(segs), resid_mad=float(np.median(np.abs(sol.fun))), cost=float(sol.cost))
    for T in (0.40, 0.50, 0.60):
        out[f"v_at_{T:.2f}"] = float(kv * max(T - T0, 0.0))
    return out


def boot_speed(segs, n_boot=150, seed=2) -> dict:
    base = fit_speed(segs)
    if not base.get("ok"):
        return dict(fit=base)
    segs = [s for s in segs if s["kind"] != "maneuver"]
    vids = sorted({s["video"] for s in segs})
    rng = np.random.default_rng(seed)
    B = {k: [] for k in ("kv", "T0", "tau_s", "dT_s", "v_at_0.40", "v_at_0.50", "v_at_0.60")}
    P = []
    for _ in range(n_boot if len(vids) >= 3 else 0):
        pick = rng.choice(vids, len(vids), replace=True)
        sb = [s for v in pick for s in segs if s["video"] == v]
        f = fit_speed(sb, dT_grid=np.array([base["dT_s"] - 0.1, base["dT_s"], base["dT_s"] + 0.1]))
        if not f.get("ok"):
            continue
        for k in ("kv", "T0", "tau_s", "dT_s"):
            B[k].append(f[k])
        P.append([f["kv"], f["T0"], f["tau_s"], f["dT_s"]])
        for T in (0.40, 0.50, 0.60):
            B[f"v_at_{T:.2f}"].append(f["kv"] * max(T - f["T0"], 0))
    ci = {k: [float(np.percentile(v, 5)), float(np.percentile(v, 95))] for k, v in B.items() if len(v) >= 20}
    return dict(fit=base, ci90=ci, n_boot=len(B["kv"]), n_videos=len(vids), boot_params=P)


def quasi_steady(segs, hold=0.6, tol=0.03, dT=0.0) -> pd.DataFrame:
    """(T, v) pairs where the aligned throttle stayed within +-tol for the preceding `hold` s."""
    rows = []
    for s in segs:
        tc = s["t"] - s["offset"] - dT
        T = telemetry.command_at(s["cmd"], tc)[1]
        ctimes = (s["cmd"]["t_ns"] - s["cmd"]["t_ns"][0]) / 1e9
        i0 = np.searchsorted(ctimes, tc - hold, side="right") - 1
        i1 = np.searchsorted(ctimes, tc, side="right") - 1
        for j in range(len(tc)):
            if not s["ok"][j] or not np.isfinite(T[j]) or i0[j] < 0:
                continue
            seg = s["cmd"]["throttle"][i0[j]:i1[j] + 1]
            if np.max(np.abs(seg - T[j])) <= tol:
                rows.append(dict(video=s["video"], run=s["run"], kind=s["kind"], T=float(T[j]), v=float(s["v"][j])))
    return pd.DataFrame(rows)


def held_speed_bin(qs: pd.DataFrame, lo: float = 0.37, hi: float = 0.43) -> dict:
    """Speeds of the held-throttle samples around T 0.40 (the raw data behind v(0.40))."""
    if not len(qs):
        return {}
    q = qs[(qs["kind"] != "maneuver") & (qs["T"] >= lo) & (qs["T"] <= hi)]
    if not len(q):
        return {}
    return dict(T_range=[lo, hi], n=int(len(q)), n_runs=int(q["run"].nunique()), median=float(q["v"].median()),
                q25=float(q["v"].quantile(0.25)), q75=float(q["v"].quantile(0.75)))


def maneuver_summary(runs) -> list[dict]:
    """car-straight: speed in the hold window and the straight-line curvature (bias)."""
    out = []
    for r in runs:
        if r["kind"] != "maneuver":
            continue
        tc = r["t"] - r["offset0"]
        T = telemetry.command_at(r["cmd"], tc)[1]
        u = telemetry.command_at(r["cmd"], tc)[0]
        mv = r["valid"] & np.isfinite(r["speed"]) & (r["speed"] > 0.10)
        rec = dict(video=r["video"], run=r["run"], method=r["method"], moving_s=float(np.sum(np.r_[np.diff(r["t"]), 0][mv])),
                   commanded_throttle=float(np.nanmax(r["cmd"]["throttle"])),
                   commanded_steer=float(np.nanmax(np.abs(r["cmd"]["steer"]))))
        if mv.sum() >= 10:
            sp = r["speed"][mv]
            rec.update(speed_median_mps=float(np.median(sp)), speed_p90_mps=float(np.percentile(sp, 90)),
                       t_moving=[float(r["t"][mv][0]), float(r["t"][mv][-1])])
            k = r["curv"][mv & np.isfinite(r["curv"]) & (r["speed"] > V_MIN)]
            if len(k) >= 10:
                rec.update(kappa_median_1pm=float(np.median(k)), kappa_iqr_1pm=[float(np.percentile(k, 25)), float(np.percentile(k, 75))],
                           bias_deg=math.degrees(math.atan(float(np.median(k)) * WHEELBASE_M)), n_kappa=int(len(k)))
            # displacement over the moving window
            P = np.column_stack([r["x"][mv], r["y"][mv]])
            rec["displacement_m"] = float(np.hypot(*(P[-1] - P[0])))
        cmd_window = [float(r["offset0"]), float(r["offset0"] + (r["cmd"]["t_ns"][-1] - r["cmd"]["t_ns"][0]) / 1e9)]
        rec["video_t_of_commands_wall_clock"] = cmd_window
        rec["throttle_on_in_view"] = bool(np.isfinite(T).any() and np.nanmax(T) > 0)
        _ = u
        out.append(rec)
    return out


# --------------------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------------------


def _perturbation_block(runs, aligns, align_info, wallcal, dyn_lin, n, log=print) -> dict:
    """Perturbation at the measured timing error (lam 1) and at twice its variance (lam 2), the stress variant, the
    sampling-only bootstrap, and the SIMEX extrapolation to no timing error (quadratic through lam 0, 1, 2 -> -1):
    timing error in the regressor attenuates and shifts the fit, so perturbing around the measured alignment can only
    move the fit further, never back; the extrapolation is what estimates the error-free value."""
    base = (dyn_lin or {}).get("fit") or {}
    if not base.get("ok") or n <= 0:
        return {}
    wsd = wallcal.get("sd_s")
    m1 = alignment_perturbation(runs, aligns, align_info, wsd, base, n=n, log=log)
    m2 = alignment_perturbation(runs, aligns, align_info, wsd, base, n=max(n // 2, 20), lam=2.0, seed=23, log=log)
    stress = alignment_perturbation(runs, aligns, align_info, wsd, base, n=max(n // 2, 20), stress=True, log=log)
    b0 = derived_steer(base)
    b0["tau_s"] = base["tau_s"]
    simex = {k: float(3 * b0[k] - 3 * m1["perturb"][k]["median"] + m2["perturb"][k]["median"])
             for k in PERTURB_KEYS if b0.get(k) is not None and k in m1["perturb"] and k in m2["perturb"]}
    return dict(measured=m1, lam2=m2, stress=stress, sampling_only=sampling_summary(dyn_lin), simex=simex,
                base={k: b0.get(k) for k in PERTURB_KEYS})


def run_sysid(out_root: str, telemetry_dir: str, h_led_alt=H_LED_ALT_M, figures=True, n_boot=150, n_perturb=200,
              log=print) -> dict:
    res_dir = os.path.join(out_root, "sysid")
    os.makedirs(res_dir, exist_ok=True)
    runs = collect(out_root, telemetry_dir)
    wallcal = calibrate_wall_clock(runs)
    aligns, align_info = align_runs(runs, wall_sd_s=wallcal.get("sd_s"))
    # steering: the dynamic fit (primary) and the held-command static fit (cross-check)
    dsegs = dyn_segments(runs, aligns)
    log(f"sysid: {len(runs)} runs, {len(dsegs)} steering segments; dynamic fit + {n_boot} bootstrap refits ...")
    dyn = boot_steer_dynamic(dsegs, n_boot=n_boot)
    dyn_lin = boot_steer_dynamic(dsegs, n_boot=n_boot, saturate=False)
    apert = _perturbation_block(runs, aligns, align_info, wallcal, dyn_lin, n_perturb, log)
    df = steer_samples(runs, aligns)
    held = df[df["held"]] if len(df) else df
    st_sat = boot_steer(held, saturate=True, n_boot=n_boot) if len(held) else {}
    robust = {}
    for name, sel in (("xcorr tier only", lambda sg: aligns[sg["video"]].get("tier") == "xcorr"),
                      ("GO-anchored runs only", lambda sg: aligns[sg["video"]].get("fine")),
                      ("wall-clock runs only", lambda sg: not aligns[sg["video"]].get("fine")),
                      ("segments with median speed < 0.7 m/s", lambda sg: np.median(sg["speed"]) < 0.7),
                      ("segments with median speed >= 0.7 m/s", lambda sg: np.median(sg["speed"]) >= 0.7)):
        sub = [sg for sg in dsegs if sel(sg)]
        f = fit_steer_dynamic(sub) if len(sub) >= 3 else dict(ok=False, reason=f"{len(sub)} segments")
        robust[name] = dict(n_segments=len(sub), n_videos=len({sg["video"] for sg in sub}),
                            fit=f, derived=derived_steer(f) if f.get("ok") else None)
    for tol in (0.10, 0.25):
        d2 = steer_samples(runs, aligns, tol=tol)
        d2 = d2[d2["held"]]
        f = fit_steer(d2["u"], d2["kappa"], True)
        robust[f"held static, tol {tol:.2f}"] = dict(n=int(len(d2)), fit=f, derived=derived_steer(f) if f.get("ok") else None)
    # held over a window wider than the alignment error (wall clock +-0.24 s sd): immune to it
    d2 = steer_samples(runs, aligns, tol=HOLD_TOL, pre=0.7, post=0.4)
    d2 = d2[d2["held"]]
    for sat in (True, False):
        f = fit_steer(d2["u"], d2["kappa"], sat)
        robust[f"held static, window -0.7/+0.4 s, tol {HOLD_TOL:.2f}{'' if sat else ', no lock'}"] = dict(
            n=int(len(d2)), n_videos=int(d2["video"].nunique()) if len(d2) else 0, fit=f,
            derived=derived_steer(f) if f.get("ok") else None, coverage_u=_coverage(d2))
    for k in ("held static, tol 0.10", "held static, tol 0.25"):
        tol = float(k.split()[-1])
        d3 = steer_samples(runs, aligns, tol=tol)
        robust[k]["coverage_u"] = _coverage(d3[d3["held"]])
    # throttle -> speed
    segs = _segments(runs, aligns)
    sp = boot_speed(segs, n_boot=n_boot)
    qs = quasi_steady(segs, dT=sp.get("fit", {}).get("dT_s", 0.0))
    man = maneuver_summary(runs)
    # LED height: every fit repeated on positions re-projected at the other heights
    hsens = {}
    for h in h_led_alt:
        rh = collect(out_root, telemetry_dir, h_led=h)
        calibrate_wall_clock(rh)
        ah = {r["video"]: aligns.get(r["video"]) for r in rh}
        dh = dyn_segments(rh, ah)
        fd = fit_steer_dynamic(dh)
        fl = fit_steer_dynamic(dh, saturate=False)
        sh = fit_speed(_segments(rh, ah))
        hsens[f"{h:.2f}"] = dict(steer=dict(fd, derived=derived_steer(fd) if fd.get("ok") else None),
                                 steer_no_lock=dict(fl, derived=derived_steer(fl) if fl.get("ok") else None), speed=sh,
                                 maneuvers=maneuver_summary(rh))
    out = dict(
        settings=dict(LAG_MAX_GO=LAG_MAX_GO, LAG_WIN=LAG_WIN, HP_HALF_S=HP_HALF_S, MIN_PEAK_CORR=MIN_PEAK_CORR,
                      MIN_PEAK_CORR_GO=MIN_PEAK_CORR_GO, MAX_LAG_CI_S=MAX_LAG_CI_S, V_MIN=V_MIN, EDGE_S=EDGE_S,
                      D_MAX=D_MAX, HOLD_TOL=HOLD_TOL, HOLD_PRE=HOLD_PRE, HOLD_POST=HOLD_POST, wheelbase_m=WHEELBASE_M,
                      sim_lock_deg=SIM_LOCK_DEG, n_boot=n_boot, h_led_m=(float(np.median([r["h_led_m"] for r in runs])) if runs else H_LED_M), h_led_alt=list(h_led_alt),
                      dyn_dl_grid_s=DYN_DL.tolist()),
        runs=[dict(video=r["video"], run=r["run"], model=r["model"], kind=r["kind"], method=r["method"],
                   fine=r["fine"], offset0=r["offset0"], wall0=r["wall0"], placement=r["placement"],
                   calib_quality=r["calib_quality"], cam_height_m=r["cam_height_m"]) for r in runs],
        wall_clock_vs_go=wallcal, alignment_consensus=align_info,
        alignment={k: {kk: vv for kk, vv in v.items() if kk not in ("curve", "lags")} for k, v in aligns.items()},
        steer_samples=dict(moving=int(len(df)), held=int(len(held)), coverage_u=_coverage(df),
                           moving_by_run={r: int(n) for r, n in df.groupby("run").size().items()} if len(df) else {},
                           dynamic_segments=len(dsegs), dynamic_samples=int(sum(len(sg["t"]) for sg in dsegs))),
        steering=dict(dynamic=dyn, dynamic_no_lock=dyn_lin, held_static=st_sat, robustness=robust),
        speed=dict(model=sp, n_quasi_steady=int(len(qs))),
        maneuvers=man, h_led_sensitivity=hsens)
    out["genesis"] = GENESIS
    out["alignment_perturbation"] = apert
    out["speed"]["held_T040"] = held_speed_bin(qs)
    out["claims"] = build_claims(out)
    json.dump(_jsonable(out), open(os.path.join(res_dir, "sysid.json"), "w"), indent=2)
    write_summary(os.path.join(res_dir, "sysid.md"), out)
    if len(df):
        df.to_parquet(os.path.join(res_dir, "steer_samples.parquet"), index=False)
    if len(qs):
        qs.to_parquet(os.path.join(res_dir, "quasi_steady.parquet"), index=False)
    if figures:
        from . import sysid_plots
        sysid_plots.all_figures(res_dir, out, runs, aligns, df, qs, segs, dsegs)
    log(f"sysid: {len(runs)} runs, {sum(1 for a in aligns.values() if a.get('ok'))} aligned, "
        f"{out['steer_samples']['dynamic_samples']} moving steering samples -> {res_dir}")
    return out


LOCK_0916_DEG = dict(L=16.6, R=13.8)    # the 09-16 tape at throttle 0.35 (radius_20260916_*.json), the reference for the lock


def alignment_facts(out: dict) -> dict:
    """Counts behind the alignment wording: how many aligned runs have their own accepted peak."""
    al = out.get("alignment") or {}
    ok = {v: a for v, a in al.items() if a.get("ok")}
    xc = sorted(a["run"] for a in ok.values() if a.get("tier") == "xcorr")
    pr = {v: a for v, a in ok.items() if a.get("tier") == "prior"}
    pr_go = sorted(a["run"] for a in pr.values() if a.get("fine"))
    pr_wall = sorted(a["run"] for a in pr.values() if not a.get("fine"))
    wc = out.get("wall_clock_vs_go") or {}
    pm_cal = sorted(v for v in (wc.get("per_run") or {}) if v.split("_")[-1] >= "130000")
    runs_by_video = {v: a["run"] for v, a in al.items() if a.get("run")}
    pm_cal_runs = [(runs_by_video.get(v, v), round(wc["per_run"][v], 2)) for v in pm_cal]
    pm = sorted(a["run"] for v, a in pr.items() if not a.get("fine") and v.split("_")[-1] >= "130000")
    return dict(n_aligned=len(ok), n_xcorr=len(xc), xcorr_runs=xc, n_prior=len(pr), prior_go_runs=pr_go,
                prior_wall_runs=pr_wall, afternoon_wall_runs=pm, afternoon_calibration_runs=pm_cal_runs, n_calibration=wc.get("n"),
                wall_sd_s=wc.get("sd_s"), wall_median_s=wc.get("median_go_minus_wall_s"),
                go_lags_s=(out.get("alignment_consensus") or {}).get("go_lags_s"),
                L0_s=(out.get("alignment_consensus") or {}).get("L0_s"))


def build_claims(out: dict) -> dict:
    """The corrected statements the tool makes (sysid.md and the summary fields of sysid.json)."""
    ap = out.get("alignment_perturbation") or {}
    comb = ((ap.get("measured") or {}).get("combined") or {}).get("bias_deg")
    per = ((ap.get("measured") or {}).get("perturb") or {}).get("bias_deg")
    lin = out["steering"]["dynamic_no_lock"]
    sx = (ap.get("simex") or {}).get("bias_deg")
    bias = (lin.get("derived") or {}).get("bias_deg")
    man = [m for m in out.get("maneuvers", []) if m.get("bias_deg") is not None]
    fsp = out["speed"]["model"].get("fit") or {}
    line35 = fsp["kv"] * max(0.35 - fsp["T0"], 0) if fsp.get("ok") else None
    above = [round(100 * (m["speed_median_mps"] / line35 - 1)) for m in out.get("maneuvers", [])
             if line35 and m.get("speed_median_mps") is not None]
    return dict(
        bias_deg=bias, bias_range_deg=([min(comb["p05"], sx) if sx is not None else comb["p05"],
                                        max(comb["p95"], sx) if sx is not None else comb["p95"]] if comb else None),
        bias_simex_deg=sx,
        bias_range_basis="5-95 % of the video bootstrap with every run's alignment also perturbed by its measured timing error, "
                         "widened to include the extrapolation to no timing error (SIMEX)",
        bias_perturbation_only_deg=[per["p05"], per["p95"]] if per else None,
        bias_sampling_only_deg=(lin.get("ci90") or {}).get("bias_deg"),
        bias_independent_check_deg=[m["bias_deg"] for m in man],
        bias_independent_check_limits="car-straight, u = 0 exactly (alignment-free): one placement, one direction, about 1.7 s each",
        lr_ratio="unmeasured", lock_angles="unmeasured", lock_reference_09_16_deg=LOCK_0916_DEG,
        throttle_T0="running deadband of a car already moving (attempts enter at the first speed > 0.15 m/s); not a threshold from rest",
        car_straight_above_line_pct=above,
        speed_at_T040_mps_text="about 0.8-1.1", speed_at_T040_fit=(out["speed"]["model"].get("fit") or {}).get("v_at_0.40"),
        alignment=alignment_facts(out))



def _coverage(df: pd.DataFrame) -> dict:
    """Moving steering samples per command bin: where the map (and a lock) is actually observed."""
    if not len(df):
        return {}
    edges = [-1.01, -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1.01]
    lab = ["u<-0.6", "-0.6..-0.3", "-0.3..-0.1", "-0.1..0.1", "0.1..0.3", "0.3..0.6", "u>0.6"]
    c = pd.cut(df["u"], edges, labels=lab).value_counts()
    return {k: int(c.get(k, 0)) for k in lab}


def _ci(d: dict, k: str, nd: int = 2, scale: float = 1.0) -> str:
    v = (d.get("derived") or {}).get(k, (d.get("fit") or {}).get(k))
    if v is None:
        return "-"
    c = (d.get("ci90") or {}).get(k)
    s = f"{v * scale:.{nd}f}"
    return s + (f" [{c[0] * scale:.{nd}f}, {c[1] * scale:.{nd}f}]" if c else "")


def write_summary(path: str, out: dict) -> None:
    """sysid.md: the measured value of each genesis knob next to its current value and status."""
    g = out["genesis"]
    st = out["steering"]
    dyn, lin = st["dynamic"], st["dynamic_no_lock"]
    sp = out["speed"]["model"]
    man = [m for m in out["maneuvers"] if m.get("kappa_median_1pm") is not None]
    cov = out["steer_samples"].get("coverage_u", {})
    wide = st["robustness"].get(f"held static, window -0.7/+0.4 s, tol {HOLD_TOL:.2f}", {})
    hs = out.get("h_led_sensitivity", {})
    h0 = float((out.get("settings") or {}).get("h_led_m") or H_LED_ASSUMED_BEFORE_MEASUREMENT_M)   # the height the saved sysid.json was run at
    h0_note = ("the user's ruler measurement of 2026-11-09, centre vs top of the LED to be confirmed" if abs(h0 - H_LED_M) < 1e-9
               else "an assumption, not the 0.09 m measured on 2026-11-09" if abs(h0 - H_LED_ASSUMED_BEFORE_MEASUREMENT_M) < 1e-9 else "assumed")
    fsp = sp.get("fit", {})
    cl = out.get("claims") or build_claims(out)
    ap = (out.get("alignment_perturbation") or {})
    am = ap.get("measured") or {}
    comb, per = am.get("combined") or {}, am.get("perturb") or {}
    af = cl["alignment"]
    hb = out["speed"].get("held_T040") or {}

    def rng(d, k, nd=1):
        v = (d or {}).get(k)
        return "-" if not v else f"[{v['p05']:.{nd}f}, {v['p95']:.{nd}f}]"
    def robust_span(k, nd=1):
        v = [(n, (r.get("derived") or {}).get(k)) for n, r in st["robustness"].items() if (r.get("fit") or {}).get("ok")]
        v = [(n, x) for n, x in v if x is not None]
        if not v:
            return "-"
        lo, hi = min(v, key=lambda t: t[1]), max(v, key=lambda t: t[1])
        return f"{lo[1]:.{nd}f} ({lo[0]}) to {hi[1]:.{nd}f} ({hi[0]})"
    br = cl.get("bias_range_deg")
    bias_txt = (f"about {cl['bias_deg']:.1f} deg, range {br[0]:.1f} to {br[1]:.1f} deg (bootstrap over videos + alignment "
                f"perturbation + extrapolation to no timing error; the sampling-only bootstrap {_ci(lin, 'bias_deg', 1)} is not the uncertainty)"
                if br else f"{_ci(lin, 'bias_deg', 1)} deg (sampling-only; alignment perturbation not run)")
    check = "; ".join(f"{m['run'][-6:]}: {m['bias_deg']:.1f} deg" for m in man)
    rows = [
        ("steering bias (trim)", f"steer_asym_trim U(-{g['steer_asym_trim']}, {g['steer_asym_trim']}) (placeholder)",
         f"{bias_txt} = b {cl['bias_deg'] / SIM_LOCK_DEG:.2f}; straight at u = {_ci(lin, 'u_straight')} (sampling only, range with "
         f"alignment {rng(comb, 'u_straight', 2)}). Independent check, the two alignment-free car-straight runs (u = 0 exactly): "
         f"{check}; the other fits of the same data span {robust_span('bias_deg')}; limits: one placement, one direction ('there'), about 1.7 s each, so two samples without an error bar"),
        ("L/R gain ratio", f"steer_asym_ratio [{g['steer_asym_ratio'][0]:.2f}, {g['steer_asym_ratio'][1]:.2f}] (choice around a user report)",
         f"UNMEASURED. Fit values {_ci(lin, 'gain_ratio_L_over_R')} (no lock), {_ci(dyn, 'gain_ratio_L_over_R')} (with locks) are "
         f"not a measurement: with the alignment error the no-lock ratio spans {rng(comb, 'gain_ratio_L_over_R', 2)}, and the other fits of the "
         f"same data give {robust_span('gain_ratio_L_over_R', 2)}; a timing error alone distorts the ratio (tests/test_sysid.py), and only "
         f"{cov.get('0.3..0.6', 0) + cov.get('u>0.6', 0)} samples have u > 0.3"),
        ("gain, deg per unit command", f"{g['max_steering_deg']:.0f} both sides (MAX_STEERING_DEG, not calibrated)",
         f"fit values only, not measured: L {_ci(lin, 'gain_L_deg_per_unit', 1)}, R {_ci(lin, 'gain_R_deg_per_unit', 1)}; with alignment "
         f"L {rng(comb, 'gain_L_deg_per_unit')}, R {rng(comb, 'gain_R_deg_per_unit')}; held-static fit: "
         f"L {_ci(st.get('held_static') or {}, 'gain_L_deg_per_unit', 1)}, R {_ci(st.get('held_static') or {}, 'gain_R_deg_per_unit', 1)}"),
        ("angle at u = +-1 (full lock)", f"{g['max_steering_deg']:.0f} (not calibrated)",
         f"UNMEASURED; the better reference is the 09-16 tape at throttle 0.35: L {LOCK_0916_DEG['L']}, R {LOCK_0916_DEG['R']} deg. "
         f"The fits only extrapolate (no-lock L {_ci(lin, 'lock_L_deg', 1)}, R {_ci(lin, 'lock_R_deg', 1)}; with locks "
         f"L {_ci(dyn, 'lock_L_deg', 1)}, R {_ci(dyn, 'lock_R_deg', 1)}); samples u > 0.6: {cov.get('u>0.6', 0)}, u < -0.6: {cov.get('u<-0.6', 0)}"),
        ("latency", f"latency_ms {g['latency_ms']} +- {g['latency_jitter_ms']} (placeholder)",
         f"not identified (no sync event): steering response at L0 = {out['alignment_consensus'].get('L0_s', 0):+.2f} s "
         "relative to the GO anchor, whose own delay is unknown"),
        ("servo lag", "steer_kp_scale (default)",
         f"tau {_ci(lin, 'tau_s', 3)} s" + (" (the interval reaches the 0.02 s bound: not identified)"
                                             if ((lin.get('ci90') or {}).get('tau_s') or [1])[0] <= 0.025 else "")),
        ("throttle -> speed", f"v = {g['min_speed']} + {g['max_speed'] - g['min_speed']:.1f} T above the deadband (assumed)",
         f"v = kv (T - T0) for a car already moving: kv {_ci(sp, 'kv')} m/s per unit; v(0.50) {_ci(sp, 'v_at_0.50')} m/s; the car at "
         f"T 0.40 is about 0.8-1.1 m/s (fit {_ci(sp, 'v_at_0.40')} is a sampling interval; the held-throttle samples in T 0.37-0.43"
         f"{(' have median %.2f, IQR %.2f-%.2f' % (hb['median'], hb['q25'], hb['q75'])) if hb else ''}; the speed at fixed T spreads 0.3-1.5 m/s); "
         f"the car-straight squares at T 0.35 sit {'/'.join(f'{x:+d}' for x in cl['car_straight_above_line_pct'])} % above the line "
         f"(their medians include the 0.67 s ramp); first-order lag {_ci(sp, 'tau_s')} s (incl. any delay; extra dT {fsp.get('dT_s', float('nan')):+.1f} s)"),
        ("deadband", f"throttle_deadband {g['throttle_deadband']} (measured: a car at rest stalls at 0.35)",
         f"T0 {_ci(sp, 'T0', 3)} is a RUNNING deadband for a car already moving (attempts enter at the first speed > 0.15 m/s, so a car "
         "that stalled never enters); not a threshold from rest. Static breakaway not measured"),
    ]
    L = ["# realtrack sysid: command -> response (summary)", "",
         "90 % intervals in brackets are SAMPLING-ONLY (cluster bootstrap over videos, "
         f"{(lin.get('n_boot') or 0)} / {(sp.get('n_boot') or 0)} refits) unless marked; the steering numbers also carry the alignment error "
         "(see the perturbation table). Angles are the kinematic-bicycle equivalent of "
         f"the tail LED's path curvature, delta = atan(kappa L), L = {WHEELBASE_M} m. Genesis units: b = bias / "
         f"{SIM_LOCK_DEG:.0f} deg. LED height {h0:.2f} m ({h0_note}).", "",
         "| knob | genesis now | from the videos |", "|---|---|---|"]
    L += [f"| {a} | {b} | {c} |" for a, b, c in rows]
    L += ["", "## Alignment (what the numbers rest on)", "",
          f"- {af['n_aligned']} runs are aligned, but only {af['n_xcorr']} have their own accepted steering-response peak "
          f"({', '.join(af['xcorr_runs'])}); {af['n_prior']} take the prior L0 = {af['L0_s']:+.2f} s "
          f"({len(af['prior_go_runs'])} GO-anchored: {', '.join(af['prior_go_runs'])}; {len(af['prior_wall_runs'])} wall-clock).",
          f"- L0 is the median of only {len(af['go_lags_s'] or [])} accepted GO runs ({', '.join(f'{x:+.2f}' for x in af['go_lags_s'] or [])} s).",
          f"- The wall-clock correction ({af['wall_median_s']:+.2f} s) and its scatter ({af['wall_sd_s']:.2f} s) come from n = "
          f"{af['n_calibration']} runs, {af['n_calibration'] - len(af['afternoon_calibration_runs'])} of them morning boots; the afternoon "
          f"calibration run{'s' if len(af['afternoon_calibration_runs']) != 1 else ''} ({', '.join(f'{r} {d:+.2f} s' for r, d in af['afternoon_calibration_runs'])}) "
          f"{'is' if len(af['afternoon_calibration_runs']) == 1 else 'are'} the only afternoon evidence for the {len(af['afternoon_wall_runs'])} afternoon wall-clock runs "
          f"({', '.join(af['afternoon_wall_runs'])}), whose clock offset is not measured.",
          "- The 0.24 s scatter is therefore a low-confidence estimate, not a bound.", ""]
    if am:
        sm = ap.get("sampling_only") or {}
        L += ["## Alignment-error perturbation of the no-lock steering fit", "",
              f"{am['n']} refits; each run's alignment shifted by a draw from its own timing error (xcorr runs: their peak's 90 % "
              f"interval / 3.29; prior runs: wall-clock scatter {am.get('wall_sd_s') or 0:.2f} s for wall-clock runs, 0 for GO runs, plus one common "
              f"draw of the prior L0 uncertainty, sd {am['l0_sd_s']:.2f} s). 'Combined' also resamples the videos. Median [5 %, 95 %].", "",
              "| quantity | sampling only (bootstrap) | alignment only | sampling + alignment (quoted) |", "|---|---|---|---|"]
        def cell(d, k, nd):
            v = (d or {}).get(k)
            return "-" if not v else f"{v['median']:.{nd}f} [{v['p05']:.{nd}f}, {v['p95']:.{nd}f}]"
        for k, lab, nd in (("bias_deg", "bias deg", 1), ("u_straight", "straight at u", 2), ("gain_L_deg_per_unit", "gain L deg/u", 1),
                           ("gain_R_deg_per_unit", "gain R deg/u", 1), ("gain_ratio_L_over_R", "ratio L/R", 2),
                           ("lock_L_deg", "angle at u=+1 deg (extrapolated)", 1), ("lock_R_deg", "angle at u=-1 deg (extrapolated)", 1)):
            L.append(f"| {lab} | {cell(sm, k, nd)} | {cell(per, k, nd)} | {cell(comb, k, nd)} |")
        sx = ap.get("simex") or {}
        if sx:
            L += ["", "Extrapolation to no timing error (SIMEX: quadratic through the base fit, the measured error and twice its variance, "
                  f"evaluated at minus one): bias {sx.get('bias_deg', float('nan')):.1f} deg, gain L {sx.get('gain_L_deg_per_unit', float('nan')):.1f}, "
                  f"R {sx.get('gain_R_deg_per_unit', float('nan')):.1f} deg/u, ratio L/R {sx.get('gain_ratio_L_over_R', float('nan')):.2f}. "
                  "The quoted bias range is the combined 5 - 95 % widened to include this value."]
        stx = (ap.get("stress") or {})
        if stx.get("combined"):
            L += ["", f"Stress test ({stx['n']} refits; every prior run also gets the wall-clock scatter, L0 sd {stx['l0_sd_s']:.2f} s, "
                  f"xcorr runs at least 0.10 s): bias {cell(stx['combined'], 'bias_deg', 1)} deg, ratio L/R {cell(stx['combined'], 'gain_ratio_L_over_R', 2)}.", ""]
    L += ["", "## Fits", "",
          "| fit | n | bias deg | gain L deg/u | gain R deg/u | ratio L/R | at u=+1 deg | at u=-1 deg | R^2 | n u>0.3 / u<-0.3 |",
          "|---|---|---|---|---|---|---|---|---|---|"]

    def frow(name, d):
        f, dv = d.get("fit") or {}, d.get("derived") or {}
        c = d.get("coverage_u")
        cv = f"{c.get('0.3..0.6', 0) + c.get('u>0.6', 0)} / {c.get('-0.6..-0.3', 0) + c.get('u<-0.6', 0)}" if c else "-"
        if not f.get("ok"):
            return f"| {name} | - | {f.get('reason', '-')} | | | | | | | {cv} |"
        r2 = f.get("r2")
        ratio = dv.get("gain_ratio_L_over_R")
        return (f"| {name} | {f.get('n', d.get('n'))} | {dv['bias_deg']:.1f} | {dv['gain_L_deg_per_unit']:.1f} | "
                f"{dv['gain_R_deg_per_unit']:.1f} | {'-' if ratio is None else f'{ratio:.2f}'} | {dv['lock_L_deg']:.1f} | "
                f"{dv['lock_R_deg']:.1f} | {'-' if r2 is None else f'{r2:.2f}'} | {cv} |")
    L.append(frow("dynamic, no lock (primary)", dict(lin, coverage_u=cov)))
    L.append(frow("dynamic, with locks", dict(dyn, coverage_u=cov)))
    L.append(frow("held static (-0.3/+0.15 s), with locks", st.get("held_static") or {}))
    for k, v in st["robustness"].items():
        L.append(frow(k, v))
    for h, v in hs.items():
        L.append(frow(f"LED height {h} m, no lock", dict(fit=v.get("steer_no_lock", {}),
                                                         derived=(v.get("steer_no_lock") or {}).get("derived"))))
    L += ["", "| LED height m | kv | T0 | lag s | car-straight bias deg |", "|---|---|---|---|---|"]
    L.append(f"| {h0:.2f} | {fsp.get('kv', float('nan')):.2f} | {fsp.get('T0', float('nan')):.3f} | {fsp.get('tau_s', float('nan')):.2f} | "
             + ", ".join(f"{m['bias_deg']:.1f}" for m in man) + " |")
    for h, v in hs.items():
        s2 = v.get("speed") or {}
        mm = [m for m in v.get("maneuvers", []) if m.get("bias_deg") is not None]
        L.append(f"| {h} | {s2.get('kv', float('nan')):.2f} | {s2.get('T0', float('nan')):.3f} | {s2.get('tau_s', float('nan')):.2f} | "
                 + ", ".join(f"{m['bias_deg']:.1f}" for m in mm) + " |")
    L += ["", f"Steering samples per command bin (moving, aligned): {cov}", ""]
    with open(path, "w") as fh:
        fh.write("\n".join(L))


def refresh_alignment(out_root: str, telemetry_dir: str, n_perturb: int = 200, log=print) -> None:
    """Add the alignment-error perturbation to a saved sysid.json (no other refit), rewrite sysid.md and the figures."""
    res_dir = os.path.join(out_root, "sysid")
    out = json.load(open(os.path.join(res_dir, "sysid.json")))
    runs = collect(out_root, telemetry_dir)
    wallcal = calibrate_wall_clock(runs)
    aligns, info = align_runs(runs, wall_sd_s=wallcal.get("sd_s"))
    if n_perturb > 0:
        out["alignment_perturbation"] = _perturbation_block(runs, aligns, info, wallcal,
                                                            out["steering"]["dynamic_no_lock"], n_perturb, log)
    qp = os.path.join(res_dir, "quasi_steady.parquet")
    if os.path.exists(qp):
        out["speed"]["held_T040"] = held_speed_bin(pd.read_parquet(qp))
    out["claims"] = build_claims(out)
    json.dump(_jsonable(out), open(os.path.join(res_dir, "sysid.json"), "w"), indent=2)
    write_summary(os.path.join(res_dir, "sysid.md"), out)
    log(f"sysid: sysid.json and sysid.md rewritten in {res_dir}")
    redraw_figures(out_root, telemetry_dir, log=log)


def redraw_figures(out_root: str, telemetry_dir: str, log=print) -> None:
    """Re-render the figures from the saved sysid.json (no refits): the data and alignment are
    recomputed exactly as run_sysid does (deterministic), the fits are read back."""
    from . import sysid_plots
    res_dir = os.path.join(out_root, "sysid")
    out = json.load(open(os.path.join(res_dir, "sysid.json")))
    runs = collect(out_root, telemetry_dir)
    wallcal = calibrate_wall_clock(runs)
    aligns, _ = align_runs(runs, wall_sd_s=wallcal.get("sd_s"))
    dsegs = dyn_segments(runs, aligns)
    df = steer_samples(runs, aligns)
    segs = _segments(runs, aligns)
    qs = quasi_steady(segs, dT=out["speed"]["model"].get("fit", {}).get("dT_s", 0.0))
    sysid_plots.all_figures(res_dir, out, runs, aligns, df, qs, segs, dsegs)
    log(f"sysid: figures redrawn from {os.path.join(res_dir, 'sysid.json')}")


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, float):
        return None if not math.isfinite(o) else o
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o
