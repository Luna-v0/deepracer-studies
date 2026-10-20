"""Per-video figures: top-down paths on the design, (s, d), the 8-frame check strip with the
metric point projected back onto each frame, and the "recreated track" triptych."""
from __future__ import annotations

import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from . import ecc  # noqa: E402
from .trackmodel import quarter_point  # noqa: E402
from .video import read_frame_at  # noqa: E402


def _title(summary):
    m = summary.get("model") or "?"
    th = summary.get("throttle")
    run = (summary.get("run_match") or {}).get("run") or "unlogged"
    return f"{summary['name']}  {m} @ {th if th is not None else '?'}  ({run})"


def _design_image(spec, tpl=None):
    tpl = tpl or ecc.Template(spec, res=0.005)
    m = tpl.render(mirror=True)
    rgb = cv2.cvtColor(m["bgr"], cv2.COLOR_BGR2RGB)
    extent = (tpl.x0, tpl.x1, tpl.y0, tpl.y1)
    return rgb, extent, tpl


def topdown(ax, frames, summary, spec, speed_max=2.0, cbar=True, fig=None):
    rgb, extent, _ = _design_image(spec)
    ax.imshow(rgb, extent=extent, origin="upper", alpha=0.85)
    lc_last = None
    for a in summary.get("attempts", []):
        if not a.get("drive"):
            continue
        sel = (frames["attempt"] == a["attempt"]) & frames["valid"]
        f = frames[sel]
        if len(f) < 2:
            continue
        P = f[["x_m", "y_m"]].to_numpy()
        segs = np.stack([P[:-1], P[1:]], axis=1)
        gap = np.diff(f["t_video_s"].to_numpy()) > 0.2
        lc = LineCollection(segs[~gap], cmap="viridis", norm=plt.Normalize(0, speed_max), linewidths=2.2)
        lc.set_array(np.nan_to_num(f["speed_mps"].to_numpy()[1:][~gap]))
        ax.add_collection(lc)
        lc_last = lc
        ax.annotate(str(a["attempt"]), P[0], color="white", fontsize=7, weight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.6))
        if len(P) > 6:
            k = len(P) // 2
            ax.annotate("", P[min(k + 3, len(P) - 1)], P[k], arrowprops=dict(arrowstyle="->", color="white", lw=1.5))
        for dep in a.get("departures", []):
            r = f.iloc[int(np.argmin(np.abs(f["t_video_s"].to_numpy() - dep["t"])))]
            ax.plot(r["x_m"], r["y_m"], "x", color="red", ms=9, mew=2.5)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.set_xlabel("x (m, design frame)")
    ax.set_ylabel("y (m)")
    if cbar and lc_last is not None and fig is not None:
        cb = fig.colorbar(lc_last, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label("speed (m/s)")
    return lc_last


def fig_topdown(path, frames, summary, spec):
    fig, ax = plt.subplots(figsize=(10, 7.4))
    topdown(ax, frames, summary, spec, fig=fig)
    n_drive = summary.get("n_drive_attempts", 0)
    ndep = sum(a.get("n_departures", 0) for a in summary.get("attempts", []) if a.get("drive"))
    ax.set_title(f"{_title(summary)}\n{n_drive} drive attempts, {ndep} departures (red x); numbers = attempt id at its start; "
                 f"LED at z = {summary['h_led_m']:.2f} m", fontsize=9)
    ax.text(0.01, 0.01, "U-bend apex (s=0) at the bottom left; far wall at x = 1.25 m; CCW = toward the apex",
            transform=ax.transAxes, fontsize=7, color="white", bbox=dict(fc="black", alpha=0.5))
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def fig_sd(path, frames, summary, spec):
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.axvspan(-spec.arc_len, 0, color="0.9", label="arc (bend)")
    for y, ls, lab in ((spec.e, "-", "white line centre"), (spec.half_width, ":", "line outer edge"),
                       (spec.off_track_d, "--", f"departure |d| > {spec.off_track_d:.2f}")):
        for sg in (1, -1):
            ax.axhline(sg * y, color="0.4" if ls != "--" else "red", ls=ls, lw=0.9, label=lab if sg > 0 else None)
    cmap = plt.get_cmap("tab20")
    for a in summary.get("attempts", []):
        if not a.get("drive"):
            continue
        f = frames[(frames["attempt"] == a["attempt"]) & frames["valid"]]
        sv, dv = f["s_m"].to_numpy(), f["d_m"].to_numpy()
        br = np.r_[False, np.diff(f["t_video_s"].to_numpy()) > 0.2]
        sv, dv = sv.copy(), dv.copy()
        sv[br], dv[br] = np.nan, np.nan
        ax.plot(sv, dv, color=cmap(a["attempt"] % 20), lw=1.3,
                label=f"#{a['attempt']} {a.get('direction') or ''} {'clean bend' if a.get('bend_clean') else ''}")
        for dep in a.get("departures", []):
            ax.plot(dep["s"], dep["d_max"], "x", color="red", ms=8, mew=2)
    ax.axvline(-spec.arc_len / 2, color="0.5", lw=0.8, ls="-.")
    ax.text(-spec.arc_len / 2, 0.52, "corner apex", ha="center", fontsize=7, color="0.3")
    ax.set_xlim(spec.s_min - 0.1, 0.15)
    ax.set_ylim(-0.6, 0.6)
    ax.set_xlabel("s (m along the centreline; 0 = U-bend apex / table end, -3.09 = far wall)")
    ax.set_ylabel("d (m, + = infield)")
    ax.set_title(_title(summary), fontsize=10)
    ax.legend(fontsize=6, ncol=3, loc="upper left", framealpha=0.8)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _pick_check_frames(frames, summary, n=8):
    drive_ids = [a["attempt"] for a in summary.get("attempts", []) if a.get("drive")]
    f = frames[frames["valid"] & frames["attempt"].isin(drive_ids)]
    if len(f) < n:
        f = frames[frames["valid"]]
    if not len(f):
        return f
    idx = np.linspace(0, len(f) - 1, min(n, len(f))).round().astype(int)
    return f.iloc[idx]


def fig_check(path, video, frames, summary, spec, cam, h_led):
    pick = _pick_check_frames(frames, summary)
    if not len(pick):
        return False
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.4))
    for ax in axes.ravel():
        ax.axis("off")
    half = int(0.06 * cam.width)
    for ax, (_, r) in zip(axes.ravel(), pick.iterrows()):
        img = read_frame_at(video, r["t_video_s"])
        if img is None:
            continue
        u, v = r["led_u_px"], r["led_v_px"]
        p_led = cam.project(np.array([[r["x_m"], r["y_m"], h_led]]))[0]
        p_floor = cam.project(np.array([[r["x_m"], r["y_m"], 0.0]]))[0]
        s = np.linspace(spec.s_min, 0.2, 500)
        for dd in (spec.e, -spec.e, spec.half_width, -spec.half_width):
            P = cam.project(quarter_point(s, spec.R, dd, spec.straight))
            ok = np.isfinite(P).all(1)
            cv2.polylines(img, [P[ok].astype(np.int32)], False, (255, 255, 0), max(2, cam.width // 900), cv2.LINE_AA)
        x0, y0 = int(max(0, u - half)), int(max(0, v - half))
        crop = img[y0:int(v + half), x0:int(u + half)]
        ax.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        ax.plot(u - x0, v - y0, "o", mfc="none", mec="red", mew=2, ms=16, label="LED detected")
        ax.plot(p_led[0] - x0, p_led[1] - y0, "+", color="lime", ms=14, mew=2, label=f"metric point at z={h_led:.2f}")
        ax.plot(p_floor[0] - x0, p_floor[1] - y0, "x", color="yellow", ms=10, mew=2, label="same point on the floor")
        ax.set_title(f"t={r['t_video_s']:.2f}s  #{int(r['attempt'])}  s={r['s_m']:+.2f} d={r['d_m']:+.2f}", fontsize=9)
    axes.ravel()[0].legend(fontsize=7, loc="lower left")
    fig.suptitle(f"{_title(summary)} -- check strip: red = detected LED, green + = the metric (x, y, h_led) projected "
                 f"back (must sit on the LED), yellow x = the floor point below it; cyan = design lines", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return True


def fig_recreated(path, video, frames, summary, spec, cam):
    """frame | that frame warped top-down onto the design | the video's car paths on the design."""
    drive = [a for a in summary.get("attempts", []) if a.get("drive")]
    if drive:
        a = max(drive, key=lambda a: a["duration_s"])
        f = frames[(frames["attempt"] == a["attempt"]) & frames["valid"]]
        r = f.iloc[len(f) // 2]
    else:
        r = None
    t_show = float(r["t_video_s"]) if r is not None else 1.0
    img = read_frame_at(video, t_show)
    if img is None:
        return False
    tpl = ecc.Template(spec, res=0.004)
    top = ecc.warp_to_template(img, cam, tpl)
    ecc.design_outline(tpl, top, color=(255, 255, 0), thick=2)
    if r is not None:
        p = tpl.to_px(np.array([[r["x_m"], r["y_m"]]]))[0]
        cv2.circle(top, tuple(p.astype(int)), 14, (0, 0, 255), 3)
        cv2.circle(img, (int(r["led_u_px"]), int(r["led_v_px"])), int(0.015 * img.shape[1]), (0, 0, 255), max(4, img.shape[1] // 300))
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.6), gridspec_kw=dict(width_ratios=[1.35, 1.0, 1.0]))
    axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"camera frame t = {t_show:.2f} s (car circled)", fontsize=10)
    axes[1].imshow(cv2.cvtColor(top, cv2.COLOR_BGR2RGB))
    axes[1].set_title("same frame warped top-down (floor homography) over the design (cyan)", fontsize=10)
    topdown(axes[2], frames, summary, spec, cbar=False)
    axes[2].set_title("all drive attempts on the design (colour = speed, 0-2 m/s)", fontsize=10)
    for ax in axes[:2]:
        ax.axis("off")
    fig.suptitle(_title(summary), fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return True


def all_figures(out_dir, video, meta, summary, frames, spec, cam, bg, cfg):
    fig_topdown(os.path.join(out_dir, "topdown.png"), frames, summary, spec)
    fig_sd(os.path.join(out_dir, "sd.png"), frames, summary, spec)
    fig_check(os.path.join(out_dir, "check.png"), video, frames, summary, spec, cam, cfg.h_led)
    fig_recreated(os.path.join(out_dir, "recreated.png"), video, frames, summary, spec, cam)
