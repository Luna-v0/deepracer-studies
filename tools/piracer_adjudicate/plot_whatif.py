"""Bar chart of anchor leverage: how far the plate-top estimate moves when an anchor is off, current photos vs a synthetic
straight side photo. Reads data/whatif.json, writes plots/whatif_leverage.png."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); W = json.load(open(f"{HERE}/data/whatif.json"))
cur = W["leverage"]["current deck photos (plate_top_z shift vs that class's own unperturbed value)"]
rows = [("deck photos #3 #6,\ntyres as ground", cur["tyre-anchored #3 #6 / R+1mm"], cur["tyre-anchored #3 #6 / tape 2mm higher"], cur["tyre-anchored #3 #6 / tracks+2%"]),
        ("deck photo #5,\ntape as ground", cur["tape-anchored #5 / R+1mm"], cur["tape-anchored #5 / tape 2mm higher"], cur["tape-anchored #5 / tracks+2%"])]
for k in ("side_1m", "side_0.5m"):
    L = W["leverage"][k]; rows.append((f"synthetic straight side\nphoto {k.split('_')[1]}, tape alongside", L["R+1mm"]["plate_top_z"], L["tape 2mm higher"]["plate_top_z"], L["tracks+2%"]["plate_top_z"]))
fig, ax = plt.subplots(figsize=(8, 4.6)); x = np.arange(len(rows)); w = 0.26
for i, (lab, col) in enumerate([("wheel radius +1 mm", "#1f6fb4"), ("tape lies 2 mm higher", "#d9741c"), ("tracks +2 %", "#7a7a7a")]):
    v = [r[1 + i] for r in rows]; b = ax.bar(x + (i - 1) * w, v, w, color=col, label=lab)
    for xi, vi in zip(x + (i - 1) * w, v): ax.text(xi, vi + (0.08 if vi >= 0 else -0.08), f"{vi:+.1f}", ha="center", va="bottom" if vi >= 0 else "top", fontsize=8)
ax.axhline(0, color="k", lw=0.7); ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], fontsize=8.5)
ax.set_ylabel("shift of the plate-top estimate (mm)"); ax.legend(fontsize=8, loc="upper right"); ax.set_ylim(top=ax.get_ylim()[1] + 0.4)
ax.set_title("How much a wrong anchor moves the deck height (Astra's model; everything else held)\n"
             f"formal 1-sigma of the plate top: 7 photos {W['formal_sd']['7 photos']['plate_top_z']:.2f} mm, +side photo 1 m {W['formal_sd']['+side_1m']['plate_top_z']:.2f} mm:\n"
             f"statistics are not the limit, the ground anchor is (tape and tyres disagree by ~20 mm in the deck photos)", fontsize=9)
fig.tight_layout(); fig.savefig(f"{HERE}/plots/whatif_leverage.png", dpi=130)
