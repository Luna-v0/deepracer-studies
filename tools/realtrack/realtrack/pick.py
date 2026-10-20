"""Click tool (manual fallback calibration): label points on one frame, save a .clicks.json that
`realtrack calibrate <video> --clicks <file>` solves.

Keys: 1 straight_outer | 2 straight_inner | 3 arc_outer | 4 arc_inner | 5 dash (centre of a dash)
      t  tape cross: click it, then type its floor coordinates "x y" (metres, design frame) in the
         terminal | backspace  undo last | s  save | q  save and quit.
Clicking 3-6 points along each white line's CENTRE (labels 1-4) is enough; no measuring needed,
the design fixes where the lines are. Tape crosses add ground truth where the print may deviate.
Suggested tape spots (design frame, metres; see trackmodel.py):
    straight/arc joint, centreline     ( 0.000, 1.170)
    far-wall end of the straight       ( 1.250, 1.170)
    U-bend apex, centreline            (-1.170, 0.000)
    middle of the arc, centreline      (-0.827, 0.827)
    1.00 m along the straight, outer edge of the outer line (1.000, 1.540)
"""
from __future__ import annotations

import json

import numpy as np

LABELS = {"1": "straight_outer", "2": "straight_inner", "3": "arc_outer", "4": "arc_inner", "5": "dash"}
COLORS = {"straight_outer": "red", "straight_inner": "orange", "arc_outer": "magenta", "arc_inner": "cyan",
          "dash": "yellow", "tape": "lime"}


def empty(width: int, height: int) -> dict:
    return dict(width=width, height=height, labels={v: [] for v in LABELS.values()}, measured_points=[])


def save(clicks: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(clicks, f, indent=2)


def run(bg: np.ndarray, out_path: str) -> dict:  # pragma: no cover - interactive
    import cv2
    import matplotlib
    for be in ("QtAgg", "TkAgg"):
        try:
            matplotlib.use(be, force=True)
            break
        except Exception:  # noqa: BLE001
            continue
    import matplotlib.pyplot as plt

    h, w = bg.shape[:2]
    clicks = empty(w, h)
    state = dict(label="straight_outer", history=[])
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.imshow(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB))
    title = lambda: ax.set_title(f"label: {state['label']}  (1-5 switch, t tape, backspace undo, s save, q quit)")  # noqa: E731
    title()

    def on_click(ev):
        if ev.inaxes != ax or ev.button != 1:
            return
        p = [float(ev.xdata), float(ev.ydata)]
        if state["label"] == "tape":
            txt = input(f"tape cross at px {p[0]:.0f},{p[1]:.0f} -- floor x y in metres (design frame): ")
            try:
                x, y = (float(v) for v in txt.split()[:2])
            except ValueError:
                print("skipped")
                return
            clicks["measured_points"].append(dict(px=p, world=[x, y]))
        else:
            clicks["labels"][state["label"]].append(p)
        art = ax.plot(*p, "o", color=COLORS[state["label"]], ms=6, mec="black")[0]
        state["history"].append((state["label"], art))
        fig.canvas.draw_idle()

    def on_key(ev):
        if ev.key in LABELS:
            state["label"] = LABELS[ev.key]
        elif ev.key == "t":
            state["label"] = "tape"
        elif ev.key == "backspace" and state["history"]:
            lab, art = state["history"].pop()
            (clicks["measured_points"] if lab == "tape" else clicks["labels"][lab]).pop()
            art.remove()
        elif ev.key == "s":
            save(clicks, out_path)
            print("saved", out_path)
        elif ev.key == "q":
            save(clicks, out_path)
            plt.close(fig)
            return
        title()
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()
    save(clicks, out_path)
    print("saved", out_path)
    return clicks
