# PiMount adapter for the R7 buggy

A flat bar that lets the upstream **PiMount v1.3** (use the `Plate-NoLegs` variant) sit on the
R7 buggy chassis instead of the WLToys A979 body posts. The bar drops onto the car's two body
pins and bolts under the square PiMount plate.

## Files

| File | What it is |
| --- | --- |
| `PiMount-Adapter-R7buggy-v2.gen.py` | Blender script, **source of truth**. All dimensions are named constants at the top, tagged `MEASURED` or `ESTIMATE`. |
| `PiMount-Adapter-R7buggy-v2.stl` | Output of the script, the part to print. |
| `PiMount-Adapter-R7buggy-v1.*` | First attempt. Car-side numbers were guesses and it did not fit. Kept for reference. |

Rebuild after editing a constant:

```bash
blender -b -P drawings/PiMount-Adapter-R7buggy-v2.gen.py
```

## Assembly

```
  Front / Back bracket   ← M2.5 screw bites into its blind hole (~5 mm)
  square PiMount plate   4 mm
  adapter bar            4 mm
  screw head             (underneath the bar)
```

- **Adapter to square plate:** 6 × **M2.5 × ~12 mm self-tapping** screws, going up from under the bar,
  through the bar's 6 slots and the plate's 6 existing Ø2.6 holes, into the Front/Back brackets.
  These are the same holes the brackets use upstream. Without the brackets, use M2.5 × 10 bolts
  with nuts on top.
- **Adapter to car:** the two sockets drop over the body pins. The stab-screw slots beyond each pin go
  to the car's screw holes.
- **Orientation:** the **notch** on the side edge marks the **rear**. The **front** is the tall pin /
  26 mm end, where the camera (Front) bracket goes.
- The slots run front-to-back on purpose, so the plate can slide a few mm before tightening.

## Printing

- **Print upside down:** plate top on the bed, sockets pointing up. No supports needed.
- Printer calibration, measured from the printed v1:
  - Round holes print **~0.3 mm small** (drawn 3.6 → printed 3.3).
  - Oval/slot holes printed **~1.2 mm small** in both directions (e.g. 3.0 × 7.8 → 1.8 × 6.9).
    v2 uses straight-sided slots, which probably shrink less, so v2's may come out a bit wide.
  - Hole **positions** are accurate. Across the far edges of the pin holes, v1 measured 128.3,
    exactly what the drawing predicts.
  - If holes are small only on the bed side, raise the slicer's elephant-foot compensation.

## Car measurements (caliper, 2026-09-30)

| What | Value | Notes |
| --- | --- | --- |
| Body pin diameter | 4.0 mm | |
| Car's stock hole that fits over the pin | 4.3 mm | 0.3 mm clearance |
| Pin spacing across the outer edges | 129.8 mm | → **125.8 mm** centre to centre |
| Rear pin height | 13 mm | the short one |
| Front pin height | 15 mm | the tall one |
| Rear pin → its screw hole | 22 mm | measured outward, *assumed* centre to centre |
| Front pin → its screw hole | 26 mm | measured outward, *assumed* centre to centre |

## v2 dimensions

| Feature | Drawn | Expected printed | Source |
| --- | --- | --- | --- |
| Pin bore | Ø6.6 | ~Ø6.3 | 4.3 + 0.3 shrink + **2.0 `FIT_SLACK`** (first print: gives about ±1 mm wobble) |
| Socket tube | Ø10.6, hangs 6 mm below | | 2 mm wall. The 6 mm drop is an estimate |
| Pin spacing | 125.8 c-c | 125.8 | measured |
| Pi-plate slots (6) | 4.15 × 8 | ~2.9 × 7 | M2.5 clearance. Hole pattern from upstream `PiMount v1.3.1.FCStd` Sketch004 |
| Stab slots (4) | 6.45 × 15 | ~5.2 × 14 | 22 / 26 mm from the pins. Pair at ±5 mm is an **estimate** |
| Bar | 60 × 196.8 × 4 | | 60 mm width is an **estimate**. Ends leave 4 mm past each stab slot |
| Orientation notch | Ø4 half-round, side edge at rear pin | | |

## Error budget

| Hole | Possible error | Slack | Verdict |
| --- | --- | --- | --- |
| Hole positions from printer | ±0.1–0.2 | — | verified |
| Pin spacing | ±0.2 (more if a pin leans) | ±1 with FIT_SLACK (±0.15 without) | fine for v2 |
| Pi-plate slots | width +0.5 / −0.2 | ±2 along the slot | fine |
| Stab slots | up to ~4 if 22/26 were edge to edge | ±~4.4 along the slot | at the limit, confirm the measurement |

## Open questions

1. Were the 22 / 26 mm measured centre to centre or edge to edge? If edge to edge, what's the hole diameter?
2. One screw hole beyond each pin, or a pair side by side? v2 assumes a pair at ±5 mm.
3. Screw size for those holes (M3? M4?).
4. Does the 60 mm width clear the servo, the ESC and the wheels at full steering lock?
5. Diameter of one of the square plate's small holes. It should be ~2.3 mm for M2.5 self-tappers to bite.
6. Do both pins stand on the same flat surface? If not, one socket needs a different drop.
7. Is the pin spacing the same at the pin tops as at the bases? A difference means a pin is leaning.

## After the first v2 fit, check

- How much it wobbles on the pins. Then lower `FIT_SLACK` (toward 0 for a snug fit).
- Whether the stab screws land in their slots, and where along each slot.
- Whether the M2.5 screws pass through the 6 Pi slots. Then adjust `SLOT_COMP`.
- Clearance between the tall front pin (about 5 mm above the bar) and the camera bracket.
- Across the far edges of the pin holes, it should be about 132.1 mm (125.8 + 6.3).

## History

- **v1:** pin spacing guessed as 125, bore 3.6 (printed 3.3, too small for the 4.0 pin), elliptical
  slots that printed about 1.2 mm small, symmetric stab slots at 17.5 mm. Did not fit.
- **v2:** all dimensions made named constants. Measured pin size, spacing and heights. Straight
  slots with shrink compensation. Stab slots at 22/26, so the part is asymmetric with a rear
  notch. 2 mm `FIT_SLACK` for the first print.
