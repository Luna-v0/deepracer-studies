"""Evaluation: held-out synthetic placements (per layout), leave-one-track-out, and zero-shot on the
real lab backgrounds against realtrack's (oracle) cameras and the geometric dash-sequence method.

    evaluate sim  --ckpt M.pt --out DIR [--pools quarter,oval,reinvent] [--head-for quarter=oval]
    evaluate real --ckpt M.pt --out DIR [--head-for quarter=oval]
    evaluate rule --ckpt M.pt --out DIR      # fix the refusal rule on synthetic VALIDATION frames

Numbers are written to DIR (csv/json); figures are written next to them.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import cv2
import numpy as np
import torch

from . import metrics as MT
from . import model as M
from . import solve as SV
from . import synth as S
from . import tracks as T
from .data import Pool_
from realtrack.geometry import Camera

DATA = os.path.expanduser("~/.cache/claude-agent-scratch/learned-projection/data")
SCRATCH = os.path.expanduser("~/.cache/claude-agent-scratch/learned-projection")


def load(ckpt, device="cpu"):
    d = torch.load(ckpt, map_location=device, weights_only=False)
    info = d["info"]
    net = M.Net(info["design"], info.get("width", 1.0))
    net.load_state_dict(d["state"])
    net.eval().to(device)
    return net, info


@torch.no_grad()
def infer(net, imgs, device="cpu", bs=32):
    """imgs: list of NET x NET x 3 uint8 -> list of numpy outputs per image."""
    out = []
    for i in range(0, len(imgs), bs):
        x = torch.from_numpy(np.stack(imgs[i:i + bs])).permute(0, 3, 1, 2).float().div(255).to(device)
        o = net(x)
        for j in range(x.shape[0]):
            out.append({k: v[j].float().cpu().numpy() for k, v in o.items()})
    return out


def camera_from_A(glob_out, tid, W, H):
    t = torch.zeros(1, M.NT, glob_out.shape[-1])
    t[0, tid] = torch.from_numpy(np.asarray(glob_out)).float()
    f, cx, cy, R, tt, k1, k2 = M.pred_camera_t(t, torch.tensor([tid]), torch.tensor([float(W)]), torch.tensor([float(H)]))
    return Camera(float(f[0]), float(cx[0]), float(cy[0]), R[0].numpy().astype(float), tt[0].numpy().astype(float), W, H, k1=float(k1[0]))


def pose_features(cam: Camera, L):
    C = cam.center
    fwd = cam.R[2]
    dep = math.degrees(math.asin(max(-1.0, min(1.0, -fwd[2]))))
    hfov = math.degrees(2 * math.atan(max(cam.width, cam.height) / 2 / cam.f))
    p = cam.project(L.eval_pts)
    vis = np.isfinite(p).all(1) & (p[:, 0] >= 0) & (p[:, 0] < cam.width) & (p[:, 1] >= 0) & (p[:, 1] < cam.height)
    dist = float(np.median(np.linalg.norm(L.eval_pts[vis] - C[:2], axis=1))) if vis.any() else np.nan
    return dict(height_m=float(C[2]), depression_deg=dep, hfov_deg=hfov, k1_true=float(cam.k1), dist_m=dist,
                vis_frac=float(vis.mean()), portrait=bool(cam.height > cam.width))


def eval_frame(design, o, gt: Camera, L, lb, head_tid, rule, car=None, group=None):
    """Metrics of one frame. o = network output of the frame; head_tid = coordinate head used."""
    group = group if group is not None else L.symmetries
    W, H = gt.width, gt.height
    r = dict()
    cam = None
    if design == "B":
        u, v, xy, lb_ = SV.correspondences(o["seg"], o["coord"][head_tid], T.get(T.TRACK_NAMES[head_tid]), lb)
        st = SV.solve(u, v, xy, lb_, W, H)
        r.update({k: st.get(k) for k in ("ok", "reason", "n", "n_inl", "inl_frac", "res_med_px", "extent_m", "logb_med", "f_from_h")})
        r["accepted"] = SV.accept(st, rule)
        cam = st["camera"]
    elif design == "A":
        cam = camera_from_A(o["glob"][head_tid], head_tid, W, H)
        r["ok"] = r["accepted"] = cam.center[2] > 0.05
    if design in ("A", "B"):
        if cam is not None:
            rp = MT.reproj(cam, gt, L.eval_pts, group)
            g = MT.ground(cam, gt, L.eval_pts, 0.0, group, sym=rp["sym"])
            gl = MT.ground(cam, gt, L.road_pts, MT.H_LED, group, sym=rp["sym"])
            r.update(px_med=rp["vis_med"], px_p90=rp["vis_p90"], px_all_med=rp["all_med"], sym=rp["sym"],
                     ground_med_cm=g["med_cm"], ground_p90_cm=g["p90_cm"], led_med_cm=gl["med_cm"], led_p90_cm=gl["p90_cm"])
            if car is not None:
                Q = cam.backproject(np.asarray(car["led_px"])[None], z=car.get("led_h_m", MT.H_LED))[0]   # the height the LED pixel was made at
                Tm = group[rp["sym"]]
                r["car_cm"] = float(np.linalg.norm(Q - (np.asarray(car["led_xy"]) @ Tm[:2, :2].T + Tm[:2, 2])) * 100)
        else:
            r.update(px_med=np.inf, px_p90=np.inf, px_all_med=np.inf, ground_med_cm=np.inf, ground_p90_cm=np.inf,
                     led_med_cm=np.inf, led_p90_cm=np.inf, car_cm=np.inf if car is not None else np.nan)
    if design == "C" and car is not None:
        q = L.denorm(o["glob"][head_tid])
        best = min(np.linalg.norm(q - (np.asarray(car["led_xy"]) @ Tm[:2, :2].T + Tm[:2, 2])) for Tm in group)
        r["car_cm"] = float(best * 100)
        r["ok"] = r["accepted"] = True
    return r, cam


def _summ(rows, key, acc_only=False):
    v = np.array([r[key] for r in rows if key in r and r[key] is not None and (r.get("accepted") or not acc_only)], float)
    v = v[~np.isnan(v)]
    v = np.where(np.isfinite(v), v, 1e6)          # failures count as very large errors
    if not len(v):
        return {}
    return dict(n=int(len(v)), median=float(np.median(v)), p75=float(np.percentile(v, 75)), p90=float(np.percentile(v, 90)),
                frac_lt_5=float(np.mean(v < 5)), frac_lt_10=float(np.mean(v < 10)), frac_lt_20=float(np.mean(v < 20)))


def load_rule(ckpt):
    p = os.path.join(os.path.dirname(ckpt), "refusal_rule.json")
    return json.load(open(p)) if os.path.exists(p) else dict(SV.DEFAULT_RULE)


def cmd_sim(a):
    net, info = load(a.ckpt, a.device)
    design = info["design"]
    os.makedirs(a.out, exist_ok=True)
    rule = load_rule(a.ckpt)
    head_for = dict(kv.split("=") for kv in a.head_for.split(",")) if a.head_for else {}
    summary = dict(ckpt=a.ckpt, design=design, trained_on=info["tracks"], rule=rule, head_for=head_for, pools={})
    allrows = []
    for name in a.pools.split(","):
        pool = Pool_(os.path.join(DATA, f"test_{name}"))
        L = T.get(name)
        head = T.TRACK_NAMES.index(head_for.get(name, name))
        group = L.symmetries if head_for.get(name, name) == name else T.get(head_for[name]).symmetries
        n = min(len(pool), a.n)
        imgs = [pool.image(i) for i in range(n)]
        t0 = time.time()
        outs = infer(net, imgs, a.device)
        t_net = (time.time() - t0) / n
        rows = []
        inter, union = np.zeros(5), np.zeros(5)
        if design == "B":
            for i in range(n):
                pr, gs = np.argmax(outs[i]["seg"], 0), np.asarray(pool.seg[i])
                for k in range(5):
                    inter[k] += np.sum((pr == k) & (gs == k))
                    union[k] += np.sum((pr == k) | (gs == k))
        t0 = time.time()
        for i in range(n):
            gt = pool.camera(i)
            lb = S.Letterbox(gt.width, gt.height)
            car = dict(led_xy=pool.led_xy[i], led_px=pool.led_px[i], led_h_m=pool.led_h_m) if pool.car_ok[i] else None
            r, _ = eval_frame(design, outs[i], gt, L, lb, head, rule, car, group)
            r.update(pose_features(gt, L), idx=i, track=name, head=T.TRACK_NAMES[head])
            rows.append(r)
        t_solve = (time.time() - t0) / n
        s = dict(n=n, net_ms_per_frame=1000 * t_net, solve_ms_per_frame=1000 * t_solve,
                 seg_iou={T.CLASS_NAMES[k]: float(inter[k] / max(union[k], 1)) for k in range(5)} if design == "B" else None,
                 accepted_frac=float(np.mean([bool(r.get("accepted")) for r in rows])))
        for k in ("px_med", "ground_med_cm", "led_med_cm", "led_p90_cm", "car_cm"):
            s[k] = _summ(rows, k)
            s[k + "_accepted"] = _summ(rows, k, acc_only=True)
        summary["pools"][name] = s
        allrows += rows
        print(name, json.dumps({k: (v if not isinstance(v, dict) else {kk: round(vv, 3) for kk, vv in v.items()}) for k, v in s.items()}, default=float), flush=True)
    import pandas as pd
    pd.DataFrame(allrows).to_csv(os.path.join(a.out, "sim_frames.csv"), index=False)
    json.dump(summary, open(os.path.join(a.out, "sim_summary.json"), "w"), indent=1, default=float)
    if design in ("A", "B"):
        plot_pose(allrows, os.path.join(a.out, "sim_error_vs_pose.png"), f"design {design}, trained on {'+'.join(info['tracks'])}")


def plot_pose(rows, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    df = pd.DataFrame(rows)
    df["err"] = np.clip(df["led_med_cm"].astype(float), 0.05, 300)
    feats = [("height_m", "camera height (m)"), ("depression_deg", "optical axis below horizontal (deg)"),
             ("dist_m", "median distance to visible track (m)"), ("hfov_deg", "horizontal FOV (deg)"),
             ("k1_true", "radial distortion k1"), ("vis_frac", "fraction of track points in view")]
    colours = {"quarter": "#1f77b4", "oval": "#ff7f0e", "reinvent": "#2ca02c"}
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    for ax, (k, lab) in zip(axs.ravel(), feats):
        for tname, g in df.groupby("track"):
            acc = g["accepted"].astype(bool)
            ax.scatter(g.loc[acc, k], g.loc[acc, "err"], s=7, alpha=0.5, color=colours.get(tname, "k"), label=f"{tname} accepted")
            ax.scatter(g.loc[~acc, k], g.loc[~acc, "err"], s=12, marker="x", alpha=0.6, color=colours.get(tname, "k"), label=f"{tname} refused")
        # binned median per layout (failures count at the 300 cm clip)
        for tname, g in df.groupby("track"):
            x = g[k].astype(float).values
            y = g["err"].values
            ok = np.isfinite(x)
            if ok.sum() > 20:
                qs = np.quantile(x[ok], np.linspace(0, 1, 7))
                mids, meds = [], []
                for lo, hi in zip(qs[:-1], qs[1:]):
                    sel = ok & (x >= lo) & (x <= hi)
                    if sel.sum() >= 5:
                        mids.append((lo + hi) / 2)
                        meds.append(np.median(y[sel]))
                ax.plot(mids, meds, "-", lw=2.2, color=colours.get(tname, "k"), label=f"{tname} binned median")
        ax.axhline(300, color="0.4", lw=0.8, ls=":")
        ax.set_yscale("log")
        ax.set_xlabel(lab)
        ax.set_ylabel("car-position error at LED height, median per frame (cm)")
        ax.grid(alpha=0.3, which="both")
    axs[0, 0].legend(fontsize=7, loc="upper right")
    fig.suptitle(f"Held-out synthetic placements: error vs camera pose ({title}); points at 300 cm = failed or > 300 cm")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def cmd_rule(a):
    """Fix the refusal thresholds on synthetic VALIDATION frames (never on real ones): the smallest
    thresholds that refuse most frames whose error is large while keeping most good ones."""
    net, info = load(a.ckpt, a.device)
    pool = Pool_(os.path.join(DATA, "val"))
    n = min(len(pool), a.n)
    keep = [i for i in range(n) if T.TRACK_NAMES[pool.track_id[i]] in info["tracks"]]
    outs = infer(net, [pool.image(i) for i in keep], a.device)
    rows = []
    for i, o in zip(keep, outs):
        gt = pool.camera(i)
        L = T.get(T.TRACK_NAMES[pool.track_id[i]])
        r, _ = eval_frame("B", o, gt, L, S.Letterbox(gt.width, gt.height), int(pool.track_id[i]), SV.DEFAULT_RULE)
        rows.append(r)
    import pandas as pd
    df = pd.DataFrame(rows)
    df = df[df["ok"].astype(bool)]
    bad = df["led_med_cm"] > a.bad_cm
    best = None
    # the loosest rule whose share of wrong frames among the accepted ones is <= max_wrong
    for mi in (50, 100, 150, 250, 400):
        for mf in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
            for mr in (2, 3, 4, 5, 6, 8):
                for me in (0.3, 0.5, 1.0, 1.5, 2.0):
                    acc = (df.n_inl >= mi) & (df.inl_frac >= mf) & (df.res_med_px <= mr) & (df.extent_m >= me)
                    if acc.sum() == 0:
                        continue
                    bad_acc = float((acc & bad).sum() / acc.sum())
                    keep_good = float((acc & ~bad).sum() / max(1, (~bad).sum()))
                    if bad_acc <= a.max_wrong and (best is None or keep_good > best[3]):
                        best = (keep_good, dict(min_inl=mi, min_frac=mf, max_res=float(mr), min_extent=me), bad_acc, keep_good)
    rule = best[1]
    rule.update(fixed_on="synthetic validation frames (seed 2)", bad_cm=a.bad_cm, max_wrong=a.max_wrong, wrong_among_accepted=best[2],
                good_kept=best[3], n_frames=int(len(df)), n_bad=int(bad.sum()))
    json.dump(rule, open(os.path.join(os.path.dirname(a.ckpt), "refusal_rule.json"), "w"), indent=1)
    print(json.dumps(rule))


# ----------------------------------------------------------------------------- real
def outline_overlay(img, cams, colours, L, labels):
    out = img.copy()
    from realtrack.trackmodel import TrackSpec, quarter_point
    spec = TrackSpec()
    ss = np.linspace(spec.s_min, 0.0, 400)
    for cam, col in zip(cams, colours):
        if cam is None:
            continue
        for d in (spec.e, -spec.e, 0.0):
            P = cam.project(quarter_point(ss, spec.R, d, spec.straight))
            ok = np.isfinite(P).all(1) & (np.abs(P) < 1e5).all(1)
            if ok.sum() > 1:
                cv2.polylines(out, [np.round(P[ok] * 4).astype(np.int32)], False, col, 3 if d else 2, cv2.LINE_AA, 2)
        for c in spec.dash_centres_s():
            p = cam.project(quarter_point([c], spec.R, 0.0, spec.straight))[0]
            if np.isfinite(p).all() and np.abs(p).max() < 1e5:
                cv2.circle(out, tuple(np.round(p).astype(int)), 9, col, 2, cv2.LINE_AA)
    y = 40
    for lab, col in zip(labels, colours):
        cv2.putText(out, lab, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(out, lab, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 2, cv2.LINE_AA)
        y += 42
    return out


def mask_view(img, cam, part):
    """Degenerate views: keep only the straight (s < -1.838) or only the arc of the tile (a band of
    +-0.55 m about the centreline, located with the ORACLE camera); the rest becomes flat grey."""
    from realtrack.trackmodel import TrackSpec, quarter_point
    spec = TrackSpec()
    joint = -spec.arc_len
    lo, hi = (spec.s_min, joint) if part == "straight" else (joint, 0.0)
    ss = np.linspace(lo, hi, 200)
    poly = np.vstack([quarter_point(ss, spec.R, 0.55, spec.straight), quarter_point(ss[::-1], spec.R, -0.55, spec.straight)])
    P = cam.project(poly)
    P = P[np.isfinite(P).all(1)]
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(np.clip(P, -1e4, 1e4)).astype(np.int32)], 1)
    out = img.copy()
    out[m == 0] = 128
    return out


def cmd_real(a):
    from . import realdata as R
    net, info = load(a.ckpt, a.device)
    design = info["design"]
    out_dir = a.out
    os.makedirs(out_dir, exist_ok=True)
    rule = load_rule(a.ckpt)
    head_name = dict(kv.split("=") for kv in a.head_for.split(",")).get("quarter", "quarter") if a.head_for else "quarter"
    head = T.TRACK_NAMES.index(head_name)
    group = T.get(head_name).symmetries
    L = T.get("quarter")
    cases = R.load_cases()
    pl = R.placements(cases)
    dash = R.dash_results()
    imgs, lbs, fulls = [], [], {}
    for c in cases:
        lb = S.Letterbox(c.cam_gt.width, c.cam_gt.height)
        full = c.image()
        if a.mask != "none":
            full = mask_view(full, c.cam_gt, a.mask)
        fulls[c.stem] = full
        imgs.append(lb.to_net_image(full))
        lbs.append(lb)
    outs = infer(net, imgs, a.device)
    rows, cams = [], {}
    for c, o, lb in zip(cases, outs, lbs):
        r, cam = eval_frame(design, o, c.cam_gt, L, lb, head, rule, None, group)
        if cam is not None and design in ("A", "B"):
            sym = r.get("sym", 0)
            if sym:
                # express the estimate in the tile's frame (undo the symmetry) before err248
                Tm = group[sym]
                A3 = np.eye(3)
                A3[:2, :2] = Tm[:2, :2]
                b = np.r_[Tm[:2, 2], 0.0]
                Rn = cam.R @ A3
                cam = Camera(cam.f, cam.cx, cam.cy, Rn, cam.t + cam.R @ b, cam.width, cam.height, k1=cam.k1)
            e = MT.err248(cam, c.cam_gt, L.eval_pts)
            r.update(err248_med=e["med"], err248_med_in=e["med_in"], err248_ground_cm=e["ground_cm"])
            cams[c.stem] = cam.to_dict()
        r.update(stem=c.stem, placement=pl[c.stem], oracle=("reused" if c.gt_reused else "own fit"), oracle_quality=c.quality,
                 portrait=c.cam_gt.height > c.cam_gt.width, session=("10-16 evening" if c.stem.startswith("20261016") else
                                                                       ("10-17 morning" if c.stem < "20261017_130000" else "10-17 afternoon")))
        for det in ("rt", "global6", "palette"):
            d = dash.get((c.stem, det))
            if d:
                r[f"dash_{det}_correct"] = d.get("correct")
                r[f"dash_{det}_px"] = d.get("err_ref_med")
                r[f"dash_{det}_ground_cm"] = d.get("err_ref_ground_cm")
        rows.append(r)
        if a.overlays:
            od = os.path.join(SCRATCH, "real_overlays", os.path.basename(os.path.normpath(out_dir)))
            os.makedirs(od, exist_ok=True)
            ov = outline_overlay(fulls[c.stem], [c.cam_gt, cam], [(0, 255, 0), (255, 0, 255)], L,
                                 ["oracle (realtrack calibration)", f"learned {design} zero-shot: {(r.get('err248_med') or float('nan')):.1f} px, "
                                  f"{'accepted' if r.get('accepted') else 'REFUSED'}"])
            if design == "B":
                pal = np.array([[0, 0, 0], [60, 140, 60], [90, 60, 60], [255, 255, 255], [0, 200, 255]], np.uint8)
                sg = pal[np.argmax(o["seg"], 0)]
                lbw, lbh = lb.size
                px, py = lb.pad
                sg = cv2.resize(sg, (S.NET, S.NET), interpolation=cv2.INTER_NEAREST)[py:py + lbh, px:px + lbw]
                sg = cv2.resize(sg, (ov.shape[1] // 3, ov.shape[0] // 3), interpolation=cv2.INTER_NEAREST)
                ov[-sg.shape[0]:, -sg.shape[1]:] = sg
            cv2.imwrite(os.path.join(od, f"{c.stem}.jpg"), cv2.resize(ov, (ov.shape[1] // 2, ov.shape[0] // 2), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "real_frames.csv"), index=False)
    json.dump(dict(ckpt=a.ckpt, head=head_name, cameras=cams), open(os.path.join(out_dir, "real_cameras.json"), "w"), indent=1)
    cols = ["stem", "placement", "session", "oracle", "accepted", "err248_med", "err248_ground_cm", "led_med_cm",
            "dash_rt_px", "dash_global6_px", "dash_rt_ground_cm"]
    print(df[[c for c in cols if c in df]].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    summ = {}
    for key, g in [("all", df)] + [(k, g) for k, g in df.groupby("placement")] + [(k, g) for k, g in df.groupby("session")]:
        e = g["err248_med"].astype(float) if "err248_med" in g else pd.Series(dtype=float)
        summ[key] = dict(n=int(len(g)), accepted=int(g["accepted"].astype(bool).sum()),
                         err248_median_px=float(e.median()) if len(e) else None,
                         err248_lt5=int((e < 5).sum()), err248_lt10=int((e < 10).sum()), err248_lt20=int((e < 20).sum()),
                         ground_median_cm=float(g["err248_ground_cm"].astype(float).median()) if "err248_ground_cm" in g else None,
                         led_median_cm=float(g["led_med_cm"].astype(float).median()) if "led_med_cm" in g else None,
                         dash_rt_median_px=float(g["dash_rt_px"].astype(float).median()) if "dash_rt_px" in g else None,
                         dash_global6_median_px=float(g["dash_global6_px"].astype(float).median()) if "dash_global6_px" in g else None)
    json.dump(summ, open(os.path.join(out_dir, "real_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


VIDEO_DIR = os.path.expanduser("~/.cache/claude-agent-scratch/video-batch-2026-10-17/videos")


def extract_frames(stems, per_video=8):
    """Real frames WITH the car (and often people): from local copies of the 2026-10-17 clips, frames
    where realtrack tracked the LED (valid), evenly spread; resized to the oracle's 1920 px; cached in
    the scratch directory (derived images never go into a repo). Returns [(stem, frame, img, led_px, led_xy)]."""
    import pandas as pd
    from . import realdata as R
    from realtrack import video
    cache = os.path.join(SCRATCH, "real_frames")
    os.makedirs(cache, exist_ok=True)
    out = []
    for stem in stems:
        path = os.path.join(VIDEO_DIR, f"{stem}.mp4")
        c = R.RealCase(stem)
        rd = [d for d in __import__("glob").glob(f"{R.RT}/runs/*/{stem}")][0]
        df = pd.read_parquet(f"{rd}/frames.parquet")
        df = df[df.valid & df.detected & ~df.occluded & np.isfinite(df.x_m)]
        if not len(df) or not os.path.exists(path):
            continue
        pick = df.iloc[np.linspace(0, len(df) - 1, min(per_video, len(df))).round().astype(int)]
        want = set(pick.frame.astype(int))
        got = {}
        todo = [f for f in want if not os.path.exists(os.path.join(cache, f"{stem}_{f:05d}.jpg"))]
        try:
            meta = video.probe(path)
        except RuntimeError as ex:          # e.g. a truncated local copy (no moov atom)
            print(f"skip {stem}: {ex}")
            continue
        if todo:
            for i, t, fr in video.iter_frames(path, 0, max(todo) + 1):
                if i in want:
                    W, H = c.cam_gt.width, c.cam_gt.height
                    got[i] = fr.shape
                    cv2.imwrite(os.path.join(cache, f"{stem}_{i:05d}.jpg"), cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA),
                                [cv2.IMWRITE_JPEG_QUALITY, 92])
        for _, r in pick.iterrows():
            f = int(r.frame)
            img = cv2.imread(os.path.join(cache, f"{stem}_{f:05d}.jpg"))
            sc = img.shape[1] / max(meta.width, meta.height) if img.shape[1] >= img.shape[0] else img.shape[1] / min(meta.width, meta.height)
            out.append((stem, f, img, np.array([r.led_u_px, r.led_v_px]) * sc, np.array([r.x_m, r.y_m])))
    return out


def _oracle_led_h(stem):
    """The LED height realtrack projected this video's x_m, y_m at (its metrics.json); MT.H_LED if the run does not say."""
    import glob
    from . import realdata as R
    for p in glob.glob(f"{R.RT}/runs/*/{stem}/metrics.json"):
        h = json.load(open(p)).get("h_led_m")
        if h:
            return float(h)
    return MT.H_LED


def cmd_frames(a):
    """Zero-shot on real frames with the car: B (camera from the frame, then realtrack's LED pixel
    through it at z = h_led) and C (the network's direct car position), both against realtrack's LED
    position (x_m, y_m: realtrack's own camera, the oracle) and B's camera against the oracle camera."""
    from . import realdata as R
    os.makedirs(a.out, exist_ok=True)
    rule = load_rule(a.ckpt)
    net, info = load(a.ckpt, a.device)
    design = info["design"]
    frames = extract_frames(a.stems.split(","), a.per_video)
    L = T.get("quarter")
    rows = []
    outs = infer(net, [S.Letterbox(im.shape[1], im.shape[0]).to_net_image(im) for _, _, im, _, _ in frames], a.device)
    for (stem, f, im, led_px, led_xy), o in zip(frames, outs):
        c = R.RealCase(stem)
        lb = S.Letterbox(im.shape[1], im.shape[0])
        r, cam = eval_frame(design, o, c.cam_gt, L, lb, 0, rule, dict(led_px=led_px, led_xy=led_xy, led_h_m=_oracle_led_h(stem)))
        if cam is not None:
            r["err248_med"] = MT.err248(cam, c.cam_gt, L.eval_pts)["med"]
        r.update(stem=stem, frame=f)
        rows.append({k: v for k, v in r.items() if not isinstance(v, (list, dict))})
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, f"real_car_frames_{design}.csv"), index=False)
    cols = [k for k in ("stem", "frame", "accepted", "err248_med", "car_cm", "led_med_cm") if k in df]
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("car_cm median", float(df.car_cm.median()), "n", len(df))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sim", "real", "rule", "frames"])
    ap.add_argument("--stems", default="20261017_113344,20261017_114940,20261017_120352,20261017_140123")
    ap.add_argument("--per-video", type=int, default=8)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--pools", default="quarter,oval,reinvent")
    ap.add_argument("--head-for", default="")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--overlays", action="store_true")
    ap.add_argument("--mask", choices=["none", "straight", "arc"], default="none")
    ap.add_argument("--bad-cm", type=float, default=20.0)
    ap.add_argument("--max-wrong", type=float, default=0.05)
    a = ap.parse_args()
    torch.set_num_threads(6)
    try:
        os.nice(19 - os.nice(0))
    except OSError:
        pass
    {"sim": cmd_sim, "real": cmd_real, "rule": cmd_rule, "frames": cmd_frames}[a.cmd](a)


if __name__ == "__main__":
    main()
