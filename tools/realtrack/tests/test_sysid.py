import datetime as dt
import json
import os

import numpy as np
import pytest

from realtrack import sysid, telemetry


def _write_servo(path, t_ns, steer, thr):
    with open(path, "w") as f:
        f.write("t_rx_ns,angle,throttle,source_stamp_ns,latency_ms\n")
        for a, b, c in zip(t_ns, steer, thr):
            f.write(f"{int(a)},{b},{c},,\n")


def test_load_run_reads_the_three_log_formats(tmp_path):
    t = 1_614_939_000_000_000_000 + np.arange(5) * 100_000_000
    (tmp_path / "R01").mkdir()
    _write_servo(tmp_path / "R01" / "R01_servo.csv", t, [0.1] * 5, [0.4] * 5)
    (tmp_path / "R02").mkdir()
    with open(tmp_path / "R02" / "R02_e2e.csv", "w") as f:
        f.write("t_ns,steer_norm,speed_norm,angle_ratio,throttle_ratio,infer_ms\n")
        for a in t:
            f.write(f"{a},-0.5,1.0,-0.5,0.65,30\n")
    m = tmp_path / "maneuvers" / "straight_x"
    m.mkdir(parents=True)
    with open(m / "commands.csv", "w") as f:
        f.write("t_ns,angle,throttle\n")
        for a, th in zip(t, [0.0, 0.0, 0.1, 0.35, 0.35]):
            f.write(f"{a},0.0,{th}\n")
    json.dump(dict(run_id="straight_x", preset="straight", segments=[[0.0, 0.35, 4.0]], ramp_s=0.5), open(m / "run.json", "w"))
    r1 = telemetry.load_run(str(tmp_path / "R01"))
    r2 = telemetry.load_run(str(tmp_path / "R02"))
    r3 = telemetry.load_run(str(m))
    assert r1["log_format"] == "servo" and r1["steer"][0] == pytest.approx(0.1)
    assert r2["log_format"] == "e2e" and r2["steer"][0] == pytest.approx(-0.5) and r2["throttle"][0] == pytest.approx(0.65)
    # the maneuver's leading zero-throttle hold is dropped: its first command starts the ramp
    assert r3["kind"] == "maneuver" and len(r3["t_ns"]) == 3 and r3["throttle"][0] == pytest.approx(0.1)
    assert r3["dropped_leading_zero_s"] == pytest.approx(0.2)


def test_boot_clock_survives_a_late_fetch_and_a_reboot(tmp_path):
    """Three runs in boot A (one fetched 20 min late), two in boot B after a car-clock reset."""
    wall0 = dt.datetime(2026, 10, 17, 14, 0, 0).timestamp()
    car0 = 1_614_935_000.0
    runs = [("R10", 0, 0), ("R11", 100, 0), ("R12", 200, 1200), ("R13", 300, 0),   # R12 late by 1200 s
            ("R14", 400, 0)]
    for name, t_rel, late in runs:
        d = tmp_path / name
        d.mkdir()
        boot_shift = 0 if name < "R14" else -3000.0       # R14: the clock was reset (reboot)
        t = (car0 + t_rel + boot_shift + np.arange(0, 30, 0.1)) * 1e9
        p = d / f"{name}_servo.csv"
        _write_servo(p, t, np.zeros(len(t)), np.full(len(t), 0.4))
        end_wall = wall0 + t_rel + 30 - 0.1 + telemetry.FETCH_DELAY_S + late
        os.utime(p, (end_wall, end_wall))
    telemetry._BOOT_CACHE.clear()
    bc = telemetry.boot_clock(str(tmp_path))
    for name, t_rel, late in runs[:4]:
        assert bc[name]["wall_first_cmd"].timestamp() == pytest.approx(wall0 + t_rel, abs=0.05)
    assert bc["R12"]["late_fetch"] and not bc["R11"]["late_fetch"]
    assert bc["R14"]["boot"] != bc["R13"]["boot"]
    assert bc["R14"]["wall_first_cmd"].timestamp() == pytest.approx(wall0 + 400, abs=0.05)


def test_fit_steer_recovers_bias_gains_and_locks():
    rng = np.random.default_rng(0)
    u = rng.uniform(-1, 1, 3000)
    true = [-0.35, 2.6, 1.6, 1.85, 1.15]
    k = sysid.steer_model(true, u) + rng.normal(0, 0.12, len(u))
    k[:60] += rng.normal(0, 2.0, 60)                     # outliers (a hand, a bad frame)
    f = sysid.fit_steer(u, k, saturate=True)
    assert f["ok"]
    for key, v in zip(("k0", "cL", "cR", "KL", "KR"), true):
        assert f[key] == pytest.approx(v, abs=0.08)
    d = sysid.derived_steer(f)
    assert d["bias_deg"] < 0 and d["lock_L_deg"] > d["lock_R_deg"]
    assert d["gain_ratio_L_over_R"] == pytest.approx(2.6 / 1.6, rel=0.08)


def test_held_command_flags_settled_samples_only():
    tc = np.arange(0, 10, 0.1)
    u = np.where(tc < 5, 0.0, 0.8)
    cmd = dict(t_ns=(tc * 1e9).astype(np.int64), steer=u, throttle=np.full(len(tc), 0.4))
    tq = np.array([2.0, 4.9, 5.2, 7.0])
    uu, held = sysid.held_command(cmd, tq, pre=0.4, post=0.25, tol=0.1)
    assert list(held) == [True, False, False, True]
    assert uu[3] == pytest.approx(0.8)


def test_speed_model_fit_recovers_gain_deadband_and_lag():
    rng = np.random.default_rng(5)
    segs = []
    kv, T0, tau = 3.2, 0.27, 0.35
    for k in range(6):
        tc = np.arange(0, 12, 0.07)
        thr = np.clip(0.42 + 0.12 * np.sin(tc * (0.8 + 0.2 * k)) + rng.normal(0, 0.02, len(tc)), 0, 1)
        cmd = dict(t_ns=(tc * 1e9).astype(np.int64), steer=np.zeros(len(tc)), throttle=thr)
        t = np.arange(1.0, 11.0, 1 / 30)
        seg = dict(video=f"v{k}", run="R", kind="run", attempt=0, t=t, v=np.zeros(len(t)), ok=np.ones(len(t), bool),
                   cmd=cmd, offset=0.0)
        seg["v"] = sysid.simulate_speed(dict(seg, v=np.array([kv * max(thr[14] - T0, 0)])), kv, T0, tau, 0.0)
        seg["v"] = seg["v"] + rng.normal(0, 0.03, len(t))
        segs.append(seg)
    f = sysid.fit_speed(segs, dT_grid=np.array([-0.1, 0.0, 0.1]))
    assert f["ok"] and f["dT_s"] == pytest.approx(0.0, abs=1e-9)
    assert f["kv"] == pytest.approx(kv, rel=0.08)
    assert f["T0"] == pytest.approx(T0, abs=0.02)
    assert f["tau_s"] == pytest.approx(tau, rel=0.25)


def _synthetic_segments(p6, dl_true_index, n_seg=6, seed=3):
    """Weaving commands -> the model's own prediction (+ noise): segments as dyn_segments builds them."""
    rng = np.random.default_rng(seed)
    segs = []
    for k in range(n_seg):
        grid = np.arange(0.0, 8.0, sysid.DYN_DT)
        base = -0.25 + 0.45 * np.sin(grid * (2.0 + 0.3 * k)) + 0.15 * np.sin(grid * 7.1 + k)
        U = np.stack([np.interp(grid - dl, grid, base) for dl in sysid.DYN_DL])
        t = np.arange(1.2, 7.7, 1 / 30)
        seg = dict(video=f"v{k}", run="R", attempt=0, t=t, kappa=None, speed=np.full(len(t), 0.8), grid=grid, U=U)
        seg["kappa"] = sysid.predict_kappa(seg, p6, dl_true_index) + rng.normal(0, 0.05, len(t))
        segs.append(seg)
    return segs


def test_dynamic_steer_fit_recovers_bias_gains_without_a_lock():
    true = [-0.45, 2.4, 1.1, sysid.NO_LOCK, sysid.NO_LOCK, 0.08]
    k = int(np.argmin(np.abs(sysid.DYN_DL - 0.0)))
    segs = _synthetic_segments(true, k)
    f = sysid.fit_steer_dynamic(segs, saturate=False)
    assert f["ok"] and not f["saturate"] and f["dl_index"] == k
    for key, v in zip(("k0", "cL", "cR"), true):
        assert f[key] == pytest.approx(v, abs=0.06)
    assert f["KL"] == sysid.NO_LOCK and f["u_sat_L"] is None
    d = sysid.derived_steer(f)
    assert d["bias_deg"] < 0 and d["gain_ratio_L_over_R"] == pytest.approx(2.4 / 1.1, rel=0.08)


def test_speed_segments_score_only_while_commands_are_sent():
    """Before GO (no command) the car stands still for any parameters: those samples are not scored."""
    tc = np.arange(0, 6, 0.1)
    cmd = dict(t_ns=(tc * 1e9).astype(np.int64), steer=np.zeros(len(tc)), throttle=np.full(len(tc), 0.45))
    t = np.arange(0.0, 9.0, 1 / 30)
    go = 3.0                                     # video time of the first command
    v = np.where(t < go + 0.3, 0.0, 1.0)
    v[0] = 0.2                                   # the car "first moves" at t = 0 (placed by hand)
    x = np.cumsum(np.r_[0, np.diff(t)] * np.maximum(v, 0.2))
    n = len(t)
    run = dict(video="v", run="R", kind="run", attempt=np.zeros(n, int), valid=np.ones(n, bool), speed=v,
               x=-x, y=np.zeros(n), t=t, d=np.zeros(n), s=np.full(n, -1.5), cmd=cmd, offset0=go)
    segs = sysid._segments([run], {"v": dict(ok=True, lag_used=0.0)})
    assert len(segs) == 1
    ok = segs[0]["ok"]
    tt = segs[0]["t"]
    assert not ok[tt < go - 0.05].any() and ok[(tt > go + 0.05) & (tt < go + 5.9)].all()


def test_dyn_segments_keep_an_attempt_that_starts_at_go():
    """A clean pass from rest starts at GO: its 1 s pre-roll has no command yet, but it must stay in the fit."""
    tc = np.arange(0, 6, 0.1)
    cmd = dict(t_ns=(tc * 1e9).astype(np.int64), steer=np.full(len(tc), -0.3), throttle=np.full(len(tc), 0.4))
    t = np.arange(0.0, 9.0, 1 / 30)
    go = 3.0
    n = len(t)
    att = np.where(t >= go + 0.05, 0, -1)
    run = dict(video="v", run="R", kind="run", attempt=att, valid=att >= 0, curv=np.full(n, -0.8),
               speed=np.where(att >= 0, 0.8, 0.0), d=np.zeros(n), t=t, cmd=cmd, offset0=go)
    segs = sysid.dyn_segments([run], {"v": dict(ok=True, lag_used=0.0)})
    assert len(segs) == 1
    sg = segs[0]
    assert sg["t"][0] >= go and sg["t"][-1] <= go + 6.0 + 1e-9    # scored only while commands exist
    assert sg["grid"][0] < go and np.isnan(sg["U"][:, 0]).all()      # the pre-roll reaches before GO
    k = sysid.predict_kappa(sg, [-0.4, 2.0, 1.2, sysid.NO_LOCK, sysid.NO_LOCK, 0.05], len(sysid.DYN_DL) // 2)
    assert np.isfinite(k).all()


# ---------------------------------------------------------------------------------------------
# misalignment and sign conventions
# ---------------------------------------------------------------------------------------------


def _misaligned_runs(truth, n_runs=14, timing_sd=0.24, seed=5):
    """Synthetic runs with a known bias and EQUAL L/R gains, a right-heavy weaving command (like the real
    data: 781 samples u < 0 against 297 u > 0) and a per-run timing error that the tool does not know."""
    k0, c = truth
    rng = np.random.default_rng(seed)
    runs, aligns = [], {}
    for k in range(n_runs):
        tc = np.arange(0, 12, 0.05)
        u = np.clip(-0.22 + 0.34 * np.sin(tc * (2.0 + 0.25 * (k % 5))) + 0.12 * np.sin(tc * 5.3 + k), -1, 1)
        cmd = dict(t_ns=(tc * 1e9).astype(np.int64), steer=u, throttle=np.full(len(tc), 0.4))
        off = 1.0
        err = rng.normal(0.0, timing_sd)                       # the true response lag minus the lag the tool uses
        t = np.arange(off + 1.0, off + 11.0, 1 / 30)
        grid = np.arange(t[0] - 1.0, t[-1] + 0.3, sysid.DYN_DT)
        U = np.stack([telemetry.command_at(cmd, grid - off - err)[0]])
        seg = dict(t=t, grid=grid, U=U)
        kap = sysid.predict_kappa(seg, [k0, c, c, sysid.NO_LOCK, sysid.NO_LOCK, 0.06], 0) + rng.normal(0, 0.05, len(t))
        n = len(t)
        v = f"v{k}"
        runs.append(dict(video=v, run=f"R{k}", kind="run", fine=False, method="synthetic", cmd=cmd, offset0=off, t=t,
                         valid=np.ones(n, bool), attempt=np.zeros(n, int), speed=np.full(n, 0.9), curv=kap,
                         d=np.zeros(n), s=np.zeros(n), x=np.zeros(n), y=np.zeros(n)))
        aligns[v] = dict(ok=True, tier="prior", fine=False, lag_used=0.0, lag_s=0.0, prior_error_s=timing_sd, run=f"R{k}")
    return runs, aligns


def test_alignment_error_biases_the_fit_and_the_reported_range_covers_the_truth():
    """The reviewer's failure case: a timing error of 0.24 s on right-heavy commands moves the bias and splits a symmetric
    car into unequal L/R gains. The tool's reported range (alignment perturbation + extrapolation to no timing error)
    must contain the true bias; the plain fit does not have to. (Checked offline on seeds 1-8 with 40 draws: the range
    covered the truth in all 8; this test uses the harder seed 5, where the plain fit is 0.46 deg off.)"""
    truth = (-0.47, 1.8)                                        # bias -0.47 1/m (-4.4 deg), equal L/R gains
    runs, aligns = _misaligned_runs(truth)
    segs = sysid.dyn_segments(runs, aligns)
    assert len(segs) == 14
    n_neg = int(sum((sg["U"][len(sysid.DYN_DL) // 2] < 0).sum() for sg in segs))
    n_pos = int(sum((sg["U"][len(sysid.DYN_DL) // 2] > 0).sum() for sg in segs))
    assert n_neg > 2 * n_pos                                    # right-heavy, like the real command logs
    base = sysid.fit_steer_dynamic(segs, saturate=False)
    d0 = sysid.derived_steer(base)
    true_deg = float(np.degrees(np.arctan(truth[0] * sysid.WHEELBASE_M)))
    assert abs(d0["bias_deg"] - true_deg) > 0.2 or abs(d0["gain_ratio_L_over_R"] - 1.0) > 0.2   # the error does distort the fit
    lin = dict(fit=base)
    blk = sysid._perturbation_block(runs, aligns, dict(L0_s=0.0), dict(sd_s=0.24), lin, 40, log=lambda *_: None)
    out = dict(alignment_perturbation=blk, steering=dict(dynamic_no_lock=dict(lin, derived=d0, ci90={})),
               maneuvers=[], speed=dict(model={}), alignment={}, wall_clock_vs_go={}, alignment_consensus={})
    cl = sysid.build_claims(out)
    lo, hi = cl["bias_range_deg"]
    assert lo <= true_deg <= hi, (lo, hi, true_deg, d0["bias_deg"])
    # the range is not a vacuous one
    assert hi - lo < 4.0


def test_curvature_sign_ccw_is_positive_and_a_left_command_is_positive():
    """Counter-clockwise path -> kappa > 0 (left); the kit's positive servo angle is left, so a positive command with a CCW
    path gives a positive slope cL and a positive correlation."""
    from realtrack import kinematics
    t = np.arange(0, 6, 1 / 30)
    R, w = 1.2, 0.7
    for sgn in (+1, -1):
        x, y = R * np.cos(sgn * w * t / R), R * np.sin(sgn * w * t / R)
        kp = kinematics.kinematics(t, x, y)["curvature"]
        assert np.nanmedian(kp) == pytest.approx(sgn / R, rel=0.05)
    cmd = dict(t_ns=(np.arange(0, 8, 0.1) * 1e9).astype(np.int64), steer=np.full(80, 0.5), throttle=np.full(80, 0.4))
    x, y = R * np.cos(w * t / R), R * np.sin(w * t / R)
    kk = kinematics.kinematics(t, x, y)
    n = len(t)
    run = dict(video="v", run="R", model="m", kind="run", attempt=np.zeros(n, int), valid=np.ones(n, bool),
               curv=kk["curvature"], speed=kk["speed"], d=np.zeros(n), s=np.zeros(n), t=t, cmd=cmd, offset0=0.0)
    df = sysid.steer_samples([run], {"v": dict(ok=True, lag_used=0.0)})
    assert len(df) > 20 and (df["u"] > 0).all() and (df["kappa"] > 0).all()
    d = sysid.derived_steer(dict(k0=-0.1, cL=2.0, cR=1.0, kappa_at_u1_L=1.9, kappa_at_u1_R=-1.1, u_straight=0.05))
    assert d["bias_deg"] < 0 and d["lock_L_deg"] > 0 and d["lock_R_deg"] > 0   # k0 < 0 = right of straight
