"""One-figure summary: for each disputed dimension, what each toolchain / anchor / photo supports, and the envelope.
Reads data/summary_ranges.json (from plot_profiles.py) and the per-photo / class-split files. Writes plots/summary_ranges.png
and data/supported_ranges.json."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "data"); PL = os.path.join(HERE, "plots")
R = json.load(open(f"{D}/summary_ranges.json")); PP = json.load(open(f"{D}/astra_per_photo_sd.json"))
CA = json.load(open(f"{D}/class_split_astra.json")); CF = json.load(open(f"{D}/class_split_fable.json"))
BLUE, ORANGE, GREEN, GREY = "#1f6fb4", "#d9741c", "#2a9d5b", "#8a8a8a"
FABLE = {"wheel_width": 27.0, "front_track": 144.0, "rear_track": 139.0, "plate_top_z": 60.0, "lens_z": 119.0, "rail_top_z": 50.0, "tower_top_z": 52.0, "tub_bottom_z": 28.0, "pin_rear_top_z": 49.48}
LAB = {"wheel_width": "tyre width", "front_track": "front track", "rear_track": "rear track", "plate_top_z": "plate top z", "lens_z": "lens-hole z", "rail_top_z": "rail top z",
       "tower_top_z": "shock-tower top z", "tub_bottom_z": "tub floor z", "pin_rear_top_z": "rear pin top z"}


def photo_pts(dim, keys):
    return [(PP[dim][f"{k}/all"]["value"], PP[dim][f"{k}/all"]["sd"], f"#{k}") for k in keys]


rows = {}
for dim in FABLE:
    r = R.get(dim, {}); iv = []          # (lo, hi, label, colour, lw)
    if "astra_1sigma" in r: iv.append((*r["astra_1sigma"], "Astra toolchain 7 photos, 1 sigma", BLUE, 5))
    if r.get("astra_loo"): iv.append((*r["astra_loo"], "Astra leave-one-out minima", BLUE, 1.5))
    for k, v in r.items():
        if isinstance(v, dict) and "1sigma" in v:
            if dim == "wheel_width" and "tape" in k and "no tape" not in k: continue   # runaway fit (needs R = 22 mm), excluded
            iv.append((*v["1sigma"], k, GREEN if "fit_top" in k else ORANGE, 3.5 if "no tape" not in k else 2))
    if dim in ("front_track", "rear_track"):   # Fable's own nadir fitter (fit_top) and Astra's leave-one-out free optima
        ft = json.load(open(f"{D}/fable_xscore.json"))["fit_top"]["free"]["params"]
        sd = {"front_track": 2.59, "rear_track": 0.79}[dim]   # fit_top.yaml formal sd (Fable's own run, reproduced)
        key = {"front_track": "track_f", "rear_track": "track_r"}[dim]
        iv.append((ft[key] - sd, ft[key] + sd, "Fable fit_top (#9) free, 1 sigma", GREEN, 3.5))
        if dim == "front_track":
            import glob
            loo = [json.load(open(f))["free_optimum"]["params"]["front_track"] for f in glob.glob(f"{D}/astra_profiles/wheel_width__*.json") if not f.endswith("__all.json")]
            iv.insert(0, (min(loo), max(loo), "Astra leave-one-out minima", BLUE, 1.5)); r = {"astra_free": json.load(open(f"{D}/astra_profiles/wheel_width__all.json"))["free_optimum"]["params"]["front_track"]}
    pts = []
    if dim == "wheel_width": pts = photo_pts(dim, ["3", "5", "6", "8", "9", "11", "12"])
    if dim == "pin_rear_top_z": pts = photo_pts(dim, ["8", "9", "11", "12"])
    if dim in ("rail_top_z", "tub_bottom_z"): pts = photo_pts(dim, ["11", "12"])
    if dim == "tower_top_z": pts = photo_pts(dim, ["8", "9", "11", "12"])
    if dim in ("plate_top_z", "lens_z"):
        pts = [(v[dim], 0, "tape") for k, v in CA.items() if "cad+tape" in k and k.startswith("pitch-0.97") and "z2.0" in k] + \
              [(v[dim], 0, "tape") for k, v in CF.items() if "/tape/roll_0" in k] + \
              [(v[dim], 0, "tape+roll") for k, v in CF.items() if "/tape/roll_free" in k] + \
              [(v[dim], 0, "tyres") for k, v in CA.items() if "cad+tyres" in k and k.startswith("pitch-0.97")]
    lo = min([a for a, b, *_ in iv] + [v - s for v, s, _ in pts]); hi = max([b for a, b, *_ in iv] + [v + s for v, s, _ in pts])
    rows[dim] = {"intervals": iv, "points": pts, "envelope": (lo, hi), "fable": FABLE[dim], "astra": r.get("astra_free")}

fig, axes = plt.subplots(len(rows), 1, figsize=(8.6, 1.25 * len(rows) + 1.0))
for ax, (dim, row) in zip(axes, rows.items()):
    lo, hi = row["envelope"]; vals = [lo, hi, row["fable"], row["astra"]]; span = max(vals) - min(vals); x0, x1 = min(vals) - 0.12 * span, max(vals) + 0.12 * span
    ax.axvspan(lo, hi, color="#d9d9d9", zorder=0)
    for i, (a, b, lab, col, lw) in enumerate(row["intervals"]):
        y = 0.78 - 0.13 * i; ax.plot([a, b], [y, y], color=col, lw=lw, solid_capstyle="butt")
    for v, s, lab in row["points"]:
        col = ORANGE if lab.startswith("tape") else (BLUE if lab == "tyres" else "#555555")
        mk = "v" if lab == "tape+roll" else "^"
        ax.errorbar([v], [0.12], xerr=[[s], [s]] if s else None, fmt=mk, ms=6, color=col, mec="k", mew=0.4, ecolor=col, elinewidth=1, capsize=0)
    if dim in ("plate_top_z", "lens_z"):   # adapter bar must clear the shock caps under it (caps 62.0-67.9 = Astra 2-sigma)
        b = 62.0 + (8.0 if dim == "plate_top_z" else 67.0)
        ax.annotate("", xy=(b + 0.07 * span, 0.93), xytext=(b, 0.93), arrowprops=dict(arrowstyle="->", color="k", lw=1.0))
        ax.plot([b, b], [0.86, 1.0], color="k", lw=1.2); ax.text(b - 0.01 * span, 0.93, "bar over caps: >= ", ha="right", va="center", fontsize=7)
    ax.plot([row["fable"]], [0.5], "D", color=ORANGE, mec="k", ms=8, zorder=6); ax.plot([row["astra"]], [0.5], "D", color=BLUE, mec="k", ms=8, zorder=6)
    ax.set_xlim(x0, x1); ax.set_ylim(0, 1); ax.set_yticks([]); ax.tick_params(axis="x", labelsize=8)
    ax.set_ylabel(LAB[dim], rotation=0, ha="right", va="center", fontsize=9)
    ax.text(1.01, 0.5, f"{lo:.0f}-{hi:.0f}", transform=ax.transAxes, fontsize=8.5, va="center")
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
fig.suptitle("What the photos support (mm). Grey band: envelope of every fit, leave-one-out and single-photo/anchor estimate.\n"
             "Diamonds: Fable (orange), Astra (blue). Bars: blue = Astra toolchain 1 sigma (thick) / leave-one-out (thin);\n"
             "orange = Fable fit_car (thick: with tape, thin: no tape); green = Fable fit_top (#9). Triangles: single photos (grey),\n"
             "deck CAD + tape only (orange; pointing down = deck roll freed), deck CAD + tyres only (blue).", fontsize=8, x=0.02, ha="left")
fig.tight_layout(rect=(0, 0, 0.94, 0.94)); fig.savefig(f"{PL}/summary_ranges.png", dpi=140); plt.close(fig)
json.dump({k: {"envelope": v["envelope"], "fable": v["fable"], "astra": v["astra"], "intervals": v["intervals"], "points": v["points"]} for k, v in rows.items()},
          open(f"{D}/supported_ranges.json", "w"), indent=1)
for k, v in rows.items(): print(k, [round(x, 1) for x in v["envelope"]])
