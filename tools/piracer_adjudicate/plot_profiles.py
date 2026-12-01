"""Profile plots: residual vs fixed dimension value, both toolchains, leave-one-photo-out, per-photo pulls.
Run with this folder's .venv (matplotlib). Reads data/*.json, writes plots/*.png and data/summary_ranges.json."""
import json, glob, os, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "data"); PL = os.path.join(HERE, "plots")
BLUE, ORANGE, GREEN, GREY, RED = "#1f6fb4", "#d9741c", "#2a9d5b", "#8a8a8a", "#b8323b"
PHOTO_COL = {"3": "#4c78a8", "5": "#f58518", "6": "#54a24b", "8": "#e45756", "9": "#72b7b2", "11": "#b279a2", "12": "#9d755d"}
FABLE = {"wheel_width": 27.0, "plate_top_z": 60.0, "lens_z": 119.0, "rail_top_z": 50.0, "tower_top_z": 52.0, "tub_bottom_z": 28.0,
         "pin_rear_top_z": 49.48, "rear_track": 139.0, "focal_px": 7470 / 5.78, "wheel_radius": 30.0, "wheelbase": 156.0, "deck_pitch_deg": 0.0}
LABEL = {"wheel_width": "tyre width W (mm)", "plate_top_z": "plate top z at plate centre (mm)", "lens_z": "lens-hole centre z (mm)",
         "rail_top_z": "chassis rail top z (mm)", "tower_top_z": "shock tower top z (mm)", "tub_bottom_z": "tub floor z (mm)",
         "pin_rear_top_z": "rear body-pin top z (mm)", "rear_track": "rear track (mm)", "focal_px": "focal (px at 1600-px scale)",
         "wheel_radius": "wheel radius (mm)", "wheelbase": "wheelbase (mm)", "deck_pitch_deg": "deck pitch (deg, Astra sign: - = nose down)"}


def load_astra(dim):
    out = {}
    for f in glob.glob(f"{D}/astra_profiles/{dim}__*.json"):
        d = json.load(open(f)); out[d["omit"] or "all"] = d
    return out


def astra_curve(d):
    """x, scaled delta-chi2 (2*dcost/s2) relative to the subset's free optimum; s2 = 2 cost_min / dof"""
    fo = d["free_optimum"]; dof = fo["n_res"] - fo["n_free"]; s2 = 2 * fo["cost"] / dof
    xs = np.array([p["value"] for p in d["points"]]); c = np.array([p["cost"] for p in d["points"]])
    cmin = min(c.min(), fo["cost"]); return xs, 2 * (c - cmin) / s2, s2, d


def astra_value(d, dim):
    fo = d["free_optimum"]
    if dim in ("plate_top_z", "lens_z"): return fo["derived"][dim]
    if dim == "tower_top_z": return 0.5 * (fo["params"]["tower_front_z"] + fo["params"]["tower_rear_z"])
    return fo["params"][dim]


def fable_car_curve(path, dim):
    d = json.load(open(path)); fo = d["free_optimum"]; npri = 3 if fo["chi2_prior"] > 0 else 0
    dof = fo["n_obs"] + npri - fo["n_free"]; tot0 = fo["chi2_photo"] + fo["chi2_prior"]; s2 = tot0 / dof
    xs = np.array([p["value"] for p in d["points"]]); t = np.array([p["chi2_photo"] + p["chi2_prior"] for p in d["points"]])
    if dim == "f": xs = xs / 5.78
    return xs, (t - min(t.min(), tot0)) / s2, s2, d


def fable_top_curve(path):
    d = json.load(open(path)); fo = d["free_optimum"]; nfree = 9 + 6 + 2 + 3; dof = fo["n_obs"] + 1 - nfree
    tot0 = fo["chi2_photo"] + fo["chi2_prior"]; s2 = tot0 / dof
    xs = np.array([p["value"] for p in d["points"]]); t = np.array([p["chi2_photo"] + p["chi2_prior"] for p in d["points"]])
    return xs, (t - min(t.min(), tot0)) / s2, s2, d


def interval(xs, y, lev=1.0):
    """range where the (interpolated) curve is <= lev; None-safe"""
    xf = np.linspace(xs.min(), xs.max(), 2000); yf = np.interp(xf, xs, y); ok = xf[yf <= lev]
    return (float(ok.min()), float(ok.max())) if len(ok) else (float("nan"), float("nan"))


def per_photo_panel(ax, d_all, dim, xs):
    pts = d_all["points"]; keys = list(pts[0]["per_photo"])
    for k in keys:
        c = np.array([p["per_photo"][k]["cost"] for p in pts]); c = c - c.min()
        if c.max() < 1.0: continue
        ax.plot(xs, 2 * c, color=PHOTO_COL.get(k, GREY), lw=1.6, label=f"#{k}")
    ax.set_ylabel("photo's own 2*dcost"); ax.set_yscale("symlog", linthresh=10); ax.legend(fontsize=7, ncol=4, loc="upper center")


def figure(dim, extra=None, ylim=30, fname=None, per_photo=True, title=None, markers=None):
    A = load_astra(dim)
    fig, axes = plt.subplots(2 if per_photo else 1, 1, figsize=(7.6, 7.4 if per_photo else 4.4), sharex=True, squeeze=False,
                             gridspec_kw={"height_ratios": [2.2, 1.3]} if per_photo else None)
    ax = axes[0, 0]; ranges = {}
    if "all" in A:
        xs, y, s2, d = astra_curve(A["all"]); ax.plot(xs, y, color=BLUE, lw=2.4, label=f"Astra toolchain, 7 photos (s2={s2:.2f})")
        ranges["astra_1sigma"] = interval(xs, y); ranges["astra_min"] = float(xs[np.argmin(y)]); ranges["astra_free"] = astra_value(d, dim)
        loo = []
        for k, dd in A.items():
            if k == "all": continue
            x2, y2, _, _ = astra_curve(dd); ax.plot(x2, y2, color=BLUE, lw=0.8, alpha=0.45); loo.append(astra_value(dd, dim))
        ax.plot([], [], color=BLUE, lw=0.8, alpha=0.45, label="Astra, leave one photo out (each line)")
        ranges["astra_loo"] = (min(loo), max(loo)) if loo else None
    for lab, (xs, y, s2), col, ls in (extra or []):
        ax.plot(xs, y, color=col, lw=2.0, ls=ls, label=f"{lab} (s2={s2:.2f})"); ranges[lab] = {"min": float(xs[np.argmin(y)]), "1sigma": interval(xs, y)}
    fv = FABLE.get(dim); av = ranges.get("astra_free"); tr = ax.get_xaxis_transform()
    if fv is not None:
        ax.axvline(fv, color=ORANGE, ls="--", lw=1.4); ax.text(fv, 1.01, f"Fable {fv:.1f}", color=ORANGE, ha="right" if (av or fv) > fv else "left", va="bottom", fontsize=8.5, transform=tr)
    if av is not None:
        ax.axvline(av, color=BLUE, ls="--", lw=1.4); ax.text(av, 1.01, f"Astra {av:.1f}", color=BLUE, ha="left" if av >= (fv or av) else "right", va="bottom", fontsize=8.5, transform=tr)
    for row, (lab, col, vals) in enumerate(markers or []):
        y0 = -ylim * (0.025 + 0.035 * row)
        ax.scatter(vals, [y0] * len(vals), marker="^", s=46, color=col, edgecolor="k", lw=0.5, zorder=5, label=lab)
    ax.axhline(1, color=GREY, lw=0.8, ls=":"); ax.axhline(4, color=GREY, lw=0.8, ls=":")
    ty = ax.get_yaxis_transform()
    ax.text(1.005, 1, "1 sigma", color=GREY, fontsize=7, transform=ty, va="center"); ax.text(1.005, 4, "2 sigma", color=GREY, fontsize=7, transform=ty, va="center")
    ax.set_ylim(-ylim * (0.01 + 0.035 * len(markers or [])) if markers else 0, ylim); ax.axhline(0, color="k", lw=0.6); ax.set_ylabel("delta chi2 / s2  (scaled by each fit's reduced chi2)")
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.02) if not per_photo else (0.5, 0.995), framealpha=0.92, ncol=1)
    fig.suptitle(title or f"Profile: {LABEL.get(dim, dim)}", fontsize=11)
    if per_photo and "all" in A:
        xs, _, _, d = astra_curve(A["all"]); per_photo_panel(axes[1, 0], d, dim, xs)
        axes[1, 0].set_title("Astra toolchain: each photo's own contribution along the 7-photo profile", fontsize=9)
    axes[-1, 0].set_xlabel(LABEL.get(dim, dim)); fig.tight_layout()
    fig.savefig(os.path.join(PL, fname or f"profile_{dim}.png"), dpi=130); plt.close(fig)
    return ranges


def class_markers():
    A = json.load(open(f"{D}/class_split_astra.json")); F = json.load(open(f"{D}/class_split_fable.json")); PP = json.load(open(f"{D}/astra_per_photo_sd.json"))
    tapeA = [v for k, v in A.items() if "cad+tape" in k and k.startswith("pitch-0.97") and "tape_z2.0" in k]
    tyreA = [v for k, v in A.items() if "cad+tyres" in k and k.startswith("pitch-0.97")]
    tapeF = [v for k, v in F.items() if "/tape/roll_0" in k]; rollF = [v for k, v in F.items() if "/tape/roll_free" in k]
    tyreF = [v for k, v in F.items() if k.endswith("/tyres")]
    mk = {}
    for dim in ("plate_top_z", "lens_z"):
        mk[dim] = [("deck CAD + tape only, level deck (Astra #5; Fable #3 #5 #6)", ORANGE, [v[dim] for v in tapeA + tapeF]),
                   ("deck CAD + tape, deck roll freed (Fable #3 #5 #6; roll 2.5-6.6 deg)", "#f2c48d", [v[dim] for v in rollF]),
                   ("deck CAD + tyres only (Astra #3 #5 #6; Fable 5 photos)", BLUE, [v[dim] for v in tyreA + tyreF])]
    pick = lambda dim, keys: [PP[dim][f"{k}/all"]["value"] for k in keys]
    mk["wheel_width"] = [("single photo, Astra toolchain (#3 #5 #6 #8 #9 #11 #12)", "#7a7a7a", pick("wheel_width", ["3", "5", "6", "8", "9", "11", "12"]))]
    mk["pin_rear_top_z"] = [("single photo: top views #8 #9", "#e45756", pick("pin_rear_top_z", ["8", "9"])), ("single photo: side views #11 #12", "#b279a2", pick("pin_rear_top_z", ["11", "12"]))]
    mk["rail_top_z"] = [("single photo #11 #12", "#7a7a7a", pick("rail_top_z", ["11", "12"]))]
    mk["tub_bottom_z"] = [("single photo #11 #12", "#7a7a7a", pick("tub_bottom_z", ["11", "12"]))]
    mk["tower_top_z"] = [("single photo #8 #9 #11 #12", "#7a7a7a", pick("tower_top_z", ["8", "9", "11", "12"]))]
    return mk


if __name__ == "__main__":
    FP = f"{D}/fable_profiles"; R = {}; MK = class_markers()
    R["wheel_width"] = figure("wheel_width", [
        ("Fable fit_top (#9 nadir)", fable_top_curve(f"{FP}/top_W__all.json")[:3], GREEN, "-"),
        ("Fable fit_car (5 deck photos, tape)", fable_car_curve(f"{FP}/car_W__default__all.json", "W")[:3], ORANGE, "-"),
        ("Fable fit_car, no tape", fable_car_curve(f"{FP}/car_W__no_tape__all.json", "W")[:3], ORANGE, ":")], markers=MK["wheel_width"])
    for dim in ("plate_top_z", "lens_z"):
        R[dim] = figure(dim, [
            ("Fable fit_car (5 deck photos, tape)", fable_car_curve(f"{FP}/car_{dim}__default__all.json", dim)[:3], ORANGE, "-"),
            ("Fable fit_car, no tape", fable_car_curve(f"{FP}/car_{dim}__no_tape__all.json", dim)[:3], ORANGE, ":")], markers=MK[dim])
    R["pin_rear_top_z"] = figure("pin_rear_top_z", [("Fable fit_top (#9 nadir)", fable_top_curve(f"{FP}/top_pin_z__all.json")[:3], GREEN, "-")], markers=MK["pin_rear_top_z"])
    for dim in ("rail_top_z", "tower_top_z", "tub_bottom_z"):
        R[dim] = figure(dim, markers=MK[dim], title=f"Profile: {LABEL[dim]} (Fable's toolchain has no observation of it)")
    R["rear_track"] = figure("rear_track")
    R["focal_px"] = figure("focal_px", [("Fable fit_top (#9 nadir)", (lambda c: (c[0] / 5.78, c[1], c[2]))(fable_top_curve(f"{FP}/top_f__all.json")), GREEN, "-"),
                                        ("Fable fit_car (tape)", fable_car_curve(f"{FP}/car_f__default__all.json", "f")[:3], ORANGE, "-"),
                                        ("Fable fit_car, no tape", fable_car_curve(f"{FP}/car_f__no_tape__all.json", "f")[:3], ORANGE, ":")])
    R["wheel_radius"] = figure("wheel_radius", [("Fable fit_top (#9 nadir)", fable_top_curve(f"{FP}/top_R__all.json")[:3], GREEN, "-"),
                                                ("Fable fit_car (tape)", fable_car_curve(f"{FP}/car_R__default__all.json", "R")[:3], ORANGE, "-"),
                                                ("Fable fit_car, no tape", fable_car_curve(f"{FP}/car_R__no_tape__all.json", "R")[:3], ORANGE, ":")])
    for dim in ("wheelbase", "deck_pitch_deg"):
        R[dim] = figure(dim)
    json.dump(R, open(f"{D}/summary_ranges.json", "w"), indent=1)
    for k, v in R.items(): print(k, json.dumps(v))
