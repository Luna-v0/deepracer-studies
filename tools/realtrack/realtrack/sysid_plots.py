"""Figures of `realtrack sysid`: steering response, speed vs throttle, alignment per run."""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import sysid, telemetry  # noqa: E402

GENESIS = sysid.GENESIS   # genesis' current knobs (read-only copies, see sysid.py)
# the only radius measurements found (lcc ~/Repos/dissertation/captures/calibration/radius_20260916_*.json,
# full lock at throttle 0.35; the left value is recorded as "110.0", read here as cm)
RADIUS_0916 = [dict(u=-1.0, diameter_m=1.34, label="09-16 tape, full lock R (diam. 1.34 m)"),
               dict(u=1.0, diameter_m=1.10, label="09-16 tape, full lock L ('110.0', read as 1.10 m)")]


def _band(ax, x, ys, color, label=None):
    ys = np.asarray(ys)
    if len(ys) < 20:
        return
    ax.fill_between(x, np.percentile(ys, 5, axis=0), np.percentile(ys, 95, axis=0), color=color, alpha=0.2, lw=0,
                    label=label)


def _fmt(d, ci, k, unit="", nd=2):
    v = (d or {}).get(k)
    if v is None:
        return "-"
    c = (ci or {}).get(k)
    return f"{v:.{nd}f}{unit}" + (f" [{c[0]:.{nd}f}, {c[1]:.{nd}f}]" if c else "")


def fig_steering(path, out, df, dsegs, aligns):
    fig = plt.figure(figsize=(17, 11))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1.0], width_ratios=[1.3, 1.0, 1.0])
    ax = fig.add_subplot(gs[0, :2])
    uu = np.linspace(-1, 1, 201)
    if len(df):
        nh = df[~df["held"]]
        ax.scatter(nh["u"], nh["kappa"], s=4, color="0.72", alpha=0.45, label=f"moving, command changing ({len(nh)})")
        h = df[df["held"]]
        sc = ax.scatter(h["u"], h["kappa"], s=9, c=h["speed"], cmap="viridis", vmin=0.3, vmax=1.5, alpha=0.9,
                        label=f"moving, command held 0.45 s ({len(h)})")
        cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.01)
        cb.set_label("speed (m/s)")
    dyn = out["steering"]["dynamic"]
    f = dyn.get("fit") or {}
    if f.get("ok"):
        p = [f["k0"], f["cL"], f["cR"], f["KL"], f["KR"]]
        _band(ax, uu, [sysid.steer_model(q[:5], uu) for q in dyn.get("boot_params", [])], "C3",
              "90 % band, fit with locks (bootstrap over videos)")
        ax.plot(uu, sysid.steer_model(p, uu), color="C3", lw=2.0, ls="-.",
                label=f"fit with L/R locks (servo lag {f['tau_s'] * 1000:.0f} ms)")
    lin = out["steering"].get("dynamic_no_lock") or {}
    fl = lin.get("fit") or {}
    if fl.get("ok"):
        _band(ax, uu, [sysid.steer_model(q[:5], uu) for q in lin.get("boot_params", [])], "C0",
              "90 % band, no-lock fit")
        ax.plot(uu, sysid.steer_model([fl["k0"], fl["cL"], fl["cR"], fl["KL"], fl["KR"]], uu), color="C0", lw=2.0,
                label="fit without a lock (linear L/R): the primary map; beyond |u| ~ 0.6 an extrapolation")
    hs = (out["steering"].get("held_static") or {}).get("fit") or {}
    if hs.get("ok"):
        ax.plot(uu, sysid.steer_model([hs["k0"], hs["cL"], hs["cR"], hs["KL"], hs["KR"]], uu), color="C1", lw=1.4,
                ls="--", label="cross-check: static fit on the held samples")
    L = sysid.WHEELBASE_M
    ax.plot(uu, np.tan(np.radians(GENESIS["max_steering_deg"] * uu)) / L, color="k", lw=1.4, ls=":",
            label=f"genesis now: tan({GENESIS['max_steering_deg']:.0f} deg x u) / L, L = {L:.3f} m")
    for r in RADIUS_0916:
        ax.plot(r["u"], np.sign(r["u"]) * 2.0 / r["diameter_m"], "D", color="C4", ms=8, mec="k", label=r["label"])
    first = True
    for m in out.get("maneuvers", []):
        if m.get("kappa_median_1pm") is not None:
            lo, hi = m["kappa_iqr_1pm"]
            ax.errorbar([0.0], [m["kappa_median_1pm"]], yerr=[[m["kappa_median_1pm"] - lo], [hi - m["kappa_median_1pm"]]],
                        fmt="s", color="C2", ms=8, mec="k", capsize=3,
                        label="car-straight runs, u = 0, throttle 0.35 (median, IQR)" if first else None)
            first = False
    for sg in (1, -1):
        ax.axhline(sg / 1.17, color="0.5", lw=0.7, ls="-.")
    ax.text(0.55, -1 / 1.17 - 0.22, "lab arc R 1.17 m (CW = right turn)", fontsize=8, color="0.35")
    ax.axhline(0, color="0.3", lw=0.6)
    ax.axvline(0, color="0.3", lw=0.6)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-3.8, 3.8)
    ax.set_xlabel("commanded steering u (servo angle ratio, + = left), aligned per run")
    ax.set_ylabel("path curvature of the tail LED (1/m, + = left)")
    d, ci = lin.get("derived"), lin.get("ci90")
    cl = out.get("claims") or {}
    br = cl.get("bias_range_deg")
    rng_txt = f"; range with alignment error [{br[0]:.1f}, {br[1]:.1f}]" if br else ""
    cov = out["steer_samples"].get("coverage_u", {})
    ax.set_title("Steering: command -> curvature, 2026-10-16/17 runs; no-lock fit, 90 % intervals in brackets\n"
                 f"bias {_fmt(d, ci, 'bias_deg', ' deg', 1)} sampling only{rng_txt}\n"
                 f"gain L {_fmt(d, ci, 'gain_L_deg_per_unit', ' deg/u', 1)}, R {_fmt(d, ci, 'gain_R_deg_per_unit', ' deg/u', 1)} "
                 "(fit values; the L/R ratio and the lock angles are UNMEASURED)\n"
                 f"samples with u > 0.6: {cov.get('u>0.6', 0)}, u < -0.6: {cov.get('u<-0.6', 0)} of {sum(cov.values())}: "
                 "full-command angles are an extrapolation", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9)
    # time-series examples
    if fl.get("ok") and dsegs:
        f = fl
        p6 = [f["k0"], f["cL"], f["cR"], f["KL"], f["KR"], f["tau_s"]]
        segs = sorted(dsegs, key=lambda s: -len(s["t"]))[:3]
        for j, sgm in enumerate(segs):
            a2 = fig.add_subplot(gs[1, j])
            kp = sysid.predict_kappa(sgm, p6, f["dl_index"])
            a2.step(sgm["grid"], sgm["U"][f["dl_index"]], where="post", color="0.55", lw=0.9, label="command u (aligned)")
            a2.plot(sgm["t"], sgm["kappa"], ".-", ms=3, lw=0.8, color="k", label="measured curvature")
            a2.plot(sgm["t"], kp, color="C0", lw=1.6, label="model (no-lock fit)")
            a2.set_xlim(sgm["t"][0] - 0.4, sgm["t"][-1] + 0.2)
            a2.set_ylim(-2.6, 2.6)
            a2.axhline(0, color="0.3", lw=0.5)
            tier = aligns.get(sgm["video"], {}).get("tier")
            a2.set_title(f"{sgm['run']} ({sgm['video'][-6:]}) attempt {sgm['attempt']}, alignment: {tier}", fontsize=9)
            a2.set_xlabel("video time (s)")
            if j == 0:
                a2.set_ylabel("u  /  curvature (1/m)")
                a2.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_speed(path, out, qs, segs):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.4), gridspec_kw=dict(width_ratios=[1.05, 1.3]))
    ax = axes[0]
    TT = np.linspace(0, 0.8, 161)
    sp = out["speed"]["model"]
    f = sp.get("fit", {})
    if len(qs):
        q = qs[qs["kind"] != "maneuver"]
        ax.scatter(q["T"], q["v"], s=6, color="C0", alpha=0.3,
                   label=f"throttle held 0.6 s ({len(q)} samples, {q['run'].nunique()} runs)")
        bins = np.arange(0.0, 0.8, 0.05)
        b = np.digitize(q["T"], bins)
        first = True
        for k in np.unique(b):
            sel = b == k
            if sel.sum() >= 15:
                ax.plot(np.median(q["T"][sel]), np.median(q["v"][sel]), "o", color="C0", mec="k", ms=8,
                        label="median per 0.05 bin (>= 15 samples)" if first else None)
                first = False
    if f.get("ok"):
        # solid over the throttle range the scored samples cover, dashed beyond (an extrapolation)
        tr = (float(qs["T"].quantile(0.01)), float(qs["T"].quantile(0.99))) if len(qs) else (0.0, 0.8)
        inr = (TT >= tr[0]) & (TT <= tr[1])
        _band(ax, TT[inr], [q_[0] * np.maximum(TT[inr] - q_[1], 0) for q_ in sp.get("boot_params", [])], "C3",
              "90 % band (bootstrap over videos)")
        vfit = f["kv"] * np.maximum(TT - f["T0"], 0)
        ax.plot(TT, np.where(inr, vfit, np.nan), color="C3", lw=2.6,
                label=f"fit: v = {f['kv']:.2f} x (T - {f['T0']:.3f}), first-order lag {f['tau_s']:.2f} s "
                      f"(observed T {tr[0]:.2f}-{tr[1]:.2f})")
        ax.plot(TT, np.where(TT > tr[1], vfit, np.nan), color="C3", lw=1.4, ls="--", label="fit, extrapolated")
    g = GENESIS
    vsim = np.where(TT < g["throttle_deadband"], 0.0, g["min_speed"] + TT * (g["max_speed"] - g["min_speed"]))
    ax.plot(TT, vsim, color="k", ls=":", lw=1.6,
            label=f"genesis now: 0 below {g['throttle_deadband']}, else {g['min_speed']} + {g['max_speed'] - g['min_speed']:.1f} T")
    first = True
    for m in out.get("maneuvers", []):
        if m.get("speed_median_mps") is not None:
            ax.plot(m["commanded_throttle"], m["speed_median_mps"], "s", color="C2", ms=10, mec="k",
                    label="car-straight runs at 0.35: median moving speed, includes the 0.67 s ramp;\n"
                          f"sit {'/'.join(f'{x:+d}' for x in (out.get('claims') or {}).get('car_straight_above_line_pct', []))} % above the fit line (not on it)" if first else None)
            first = False
    ci = sp.get("ci90", {})
    if f.get("ok") and "kv" in ci:
        ax.text(0.02, 0.06, f"90 % intervals\nkv [{ci['kv'][0]:.2f}, {ci['kv'][1]:.2f}] m/s/unit\n"
                            f"T0 [{ci['T0'][0]:.3f}, {ci['T0'][1]:.3f}]\n"
                            f"lag [{ci['tau_s'][0]:.2f}, {ci['tau_s'][1]:.2f}] s\n"
                            f"v(0.40) [{ci['v_at_0.40'][0]:.2f}, {ci['v_at_0.40'][1]:.2f}] m/s",
                transform=ax.transAxes, va="bottom", ha="left", fontsize=8.5, bbox=dict(fc="white", alpha=0.9))
    ax.set_xlim(0, 0.8)
    ax.set_ylim(0, 3.0)
    ax.set_xlabel("throttle sent to the ESC (ratio), aligned per run")
    ax.set_ylabel("speed of the tail LED (m/s)")
    ax.set_title("Throttle -> speed (moving attempts; the car is placed by hand, so no start from rest)", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9)
    ax = axes[1]
    if f.get("ok"):
        s2 = sorted([s for s in segs if s["kind"] != "maneuver"], key=lambda s: -int(s["ok"].sum()))[:4]
        for i, s in enumerate(s2):
            vp = sysid.simulate_speed(s, f["kv"], f["T0"], f["tau_s"], f["dT_s"])
            t0 = s["t"][0]
            off = i * 1.6
            T = telemetry.command_at(s["cmd"], s["t"] - s["offset"] - f["dT_s"])[1]
            ax.plot(s["t"] - t0, s["v"] + off, color="0.75", lw=1.2)
            ax.plot(s["t"] - t0, np.where(s["ok"], s["v"], np.nan) + off, color=f"C{i}", lw=1.5,
                    label=f"{s['run']} attempt {s['attempt']}: measured")
            ax.plot(s["t"] - t0, vp + off, color=f"C{i}", lw=1.3, ls="--", label="model" if i == 0 else None)
            ax.plot(s["t"] - t0, 2 * T + off, color=f"C{i}", lw=0.9, ls=":", label="2 x throttle" if i == 0 else None)
            ax.axhline(off, color="0.85", lw=0.6)
        ax.set_xlabel("time in the attempt (s)")
        ax.set_ylabel("speed (m/s), each attempt offset by 1.6")
        ax.set_title("The four attempts with the most scored samples: measured (solid), first-order model (dashed),\n"
                     "2 x throttle (dotted, absent before GO); grey = not scored (no command, near a wall, |d| > 0.6 m)",
                     fontsize=10)
        ax.legend(fontsize=7, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_alignment(path, out, aligns):
    rows = sorted(aligns.items())
    con = out.get("alignment_consensus", {})
    wc = out.get("wall_clock_vs_go", {})
    fig, axes = plt.subplots(1, 2, figsize=(17, max(5.0, 0.36 * len(rows) + 1.5)), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axes[0]
    for i, (v, a) in enumerate(rows):
        col = "C0" if a.get("fine") else "C1"
        if a.get("lag_s") is None:
            ax.text(-0.9, i, f"not aligned: {a.get('reason', '')}", fontsize=7, va="center", color="0.4")
            continue
        ci = a.get("lag_ci90_s") or [a["lag_s"], a["lag_s"]]
        if a.get("tier") == "prior":
            ax.axhspan(i - 0.5, i + 0.5, color="#f3d9d9", zorder=0, lw=0)      # no own peak: the prior L0 is used
        ax.plot(ci, [i, i], color=col, lw=3, alpha=0.5)
        ax.plot(a["lag_s"], i, "o", color=col, mec="k", mfc=col if a.get("tier") == "xcorr" else "white", ms=7)
        if a.get("tier") == "prior":
            ax.plot(a["lag_used"], i, "x", color="k", ms=7)
        ax.text(0.95, i, f"r = {a.get('peak_corr', float('nan')):.2f}, "
                         + ("OWN PEAK" if a.get("tier") == "xcorr" else f"PRIOR L0 (no own peak: {a.get('reason', '')})"),
                fontsize=7, va="center", color="k" if a.get("tier") == "xcorr" else "#a02020")
    L0, W = con.get("L0_s", 0.0), con.get("window_s", 0.45)
    ax.axvspan(L0 - W, L0 + W, color="0.92", zorder=0)
    nx = sum(1 for a in aligns.values() if a.get("tier") == "xcorr")
    npr = sum(1 for a in aligns.values() if a.get("tier") == "prior")
    ax.plot([], [], "o", color="0.4", mec="k", label=f"filled: own accepted peak ({nx} runs)")
    ax.plot([], [], "o", color="0.4", mec="k", mfc="white", label=f"open: own peak rejected, prior L0 used ({npr} runs, pink rows)")
    ax.plot([], [], "x", color="k", label="x: the lag actually used (L0)")
    ax.legend(fontsize=7.5, loc="lower right", framealpha=0.95)
    ax.axvline(L0, color="k", lw=0.8, ls="--")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{v}  {a.get('run')}" for v, a in rows], fontsize=7.5)
    ax.set_ylim(-0.8, len(rows) - 0.2)
    ax.set_xlim(-1.0, 2.6)
    ax.set_xlabel("steering-response lag L (s) after the run's offset (90 % bootstrap interval)")
    ax.set_title(f"Per-run lag: blue = GO anchor, orange = boot wall clock shifted {wc.get('median_go_minus_wall_s', 0):+.2f} s;\n"
                 f"only {nx} of {nx + npr} aligned runs have their own peak; {npr} take L0 = {L0:+.2f} s ({con.get('n_go_accepted')} GO runs); grey = search window",
                 fontsize=9)
    ax = axes[1]
    for v, a in sorted(aligns.items()):
        if a.get("curve") and a.get("fine"):
            ax.plot(a["lags"], [np.nan if c is None else c for c in a["curve"]], lw=1.3, label=f"{a['run']} (GO)")
    ax.axvline(L0, color="k", lw=0.8, ls="--")
    ax.axvline(0, color="0.4", lw=0.6)
    ax.set_xlim(-1.5, 1.5)
    ax.set_xlabel("lag L (s) relative to the GO anchor")
    ax.set_ylabel("corr(high-passed command(t - L), high-passed curvature(t))")
    ax.set_title("GO-anchored runs: lag curves (the policies weave at ~1 Hz, hence the side peaks)", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _path_lines(ax, P, t, c, cmap, norm, lw=2.0):
    from matplotlib.collections import LineCollection
    if len(P) < 2:
        return None
    seg = np.stack([P[:-1], P[1:]], axis=1)
    keep = (np.diff(t) <= 0.2) & np.isfinite(seg).all(axis=(1, 2))
    lc = LineCollection(seg[keep], cmap=cmap, norm=norm, linewidths=lw)
    lc.set_array(np.asarray(c, float)[1:][keep])
    ax.add_collection(lc)
    return lc


def fig_data_map(path, out, runs, dsegs, segs):
    """Where the system-ID samples are on the track: the steering samples coloured by the aligned
    command u, the scored speed samples by the aligned throttle, the car-straight runs in black."""
    from .plots import _design_image
    from .trackmodel import TrackSpec
    rgb, extent, _ = _design_image(TrackSpec())
    byv = {r["video"]: r for r in runs}
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.6))
    lcs = []
    for ax in axes:
        ax.imshow(rgb, extent=extent, origin="upper", alpha=0.6)
    for sg in dsegs:
        r = byv[sg["video"]]
        i = np.searchsorted(r["t"], sg["t"])
        i = np.clip(i, 0, len(r["t"]) - 1)
        u = np.interp(sg["t"], sg["grid"], sg["U"][len(sysid.DYN_DL) // 2])
        lcs.append(_path_lines(axes[0], np.c_[r["x"][i], r["y"][i]], sg["t"], u, "coolwarm_r", plt.Normalize(-0.8, 0.8)))
    for sg in segs:
        r = byv[sg["video"]]
        i = np.clip(np.searchsorted(r["t"], sg["t"]), 0, len(r["t"]) - 1)
        P = np.c_[r["x"][i], r["y"][i]]
        if sg["kind"] == "maneuver":
            for ax in axes:
                ax.plot(P[:, 0], P[:, 1], color="k", lw=2.4)
            continue
        T = telemetry.command_at(sg["cmd"], sg["t"] - sg["offset"])[1]
        P = np.where(sg["ok"][:, None], P, np.nan)
        lcs.append(_path_lines(axes[1], P, sg["t"], np.nan_to_num(T), "viridis", plt.Normalize(0.2, 0.6)))
    for ax, ttl in zip(axes, (f"steering samples ({len(dsegs)} attempts), colour = aligned command u (+ = left)",
                              "scored speed samples, colour = aligned throttle")):
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal")
        ax.set_xlabel("x (m, design frame; U-bend apex bottom left, far wall right)")
        ax.set_ylabel("y (m)")
        ax.set_title(ttl, fontsize=10)
    a0 = [lc for lc in lcs[:len(dsegs)] if lc is not None]
    a1 = [lc for lc in lcs[len(dsegs):] if lc is not None]
    if a0:
        fig.colorbar(a0[0], ax=axes[0], fraction=0.035, pad=0.02).set_label("command u")
    if a1:
        fig.colorbar(a1[0], ax=axes[1], fraction=0.035, pad=0.02).set_label("throttle")
    fig.suptitle("System-ID data on the lab tile: 2026-10-16/17 runs aligned to their commands (black = car-straight runs)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def all_figures(res_dir, out, runs, aligns, df, qs, segs, dsegs):
    fig_data_map(os.path.join(res_dir, "data_map.png"), out, runs, dsegs, segs)
    fig_steering(os.path.join(res_dir, "steering_response.png"), out, df, dsegs, aligns)
    fig_speed(os.path.join(res_dir, "speed_vs_throttle.png"), out, qs, segs)
    fig_alignment(os.path.join(res_dir, "alignment.png"), out, aligns)
