# PiRacer 3D model: GPT-6-Astra (Codex) vs Fable, first read (2026-10-22)

**What ran.** The 10-18 Fable brief (16 photos with the GPS stripped from the copies, the user's PiMount CAD, tape marks, public Pi/HAT/camera docs) went to `codex exec -m gpt-6-astra` (effort xhigh, workspace-write sandbox, no network, CPU only, nice 10) on 17:48. Codex worked 37 min and stopped at 18:24 with "You've hit your usage limit ... try again at 10:46 PM" (exit 1). No Fable numbers were shown to it. Sources: `~/.SecretProjects/deepracer-studies/tools/piracer_model_astra/` (Astra) and `.../tools/piracer_model/` (Fable). Both uncommitted.

**Astra delivered before the limit:** `build_model.py` (parametric), `piracer_params.yaml` (value/sd/source photos), `out/piracer.blend`, `piracer.glb`, `piracer_collision.stl` (metres, 15 closed shells), `simulator_params.yaml`, 7 overlays (photos #3 #5 #6 #8 #9 #11 #12 at 50 %, I looked at the contact sheet: outlines sit on tyres, shocks, motor, plate and upright), clean front/side/top/iso renders with the wired assembly, residual and leave-one-out files. Its own fit residuals are 1.4–2.3 mm RMS in the image plane (same photos it was fitted on, so not independent), leave-one-out wheelbase 155.3–157.3 mm. **Missing:** `REPORT.md` (no dimension write-up, no wish-list), the stage renders (normal / exploded / complete, strip, hero).

## Dimensions (mm; sd = each model's own 1-sigma)

| dimension | Fable | Astra | difference | in combined sigma |
|---|---|---|---|---|
| wheelbase | 156 ± 2 | 156.3 ± 4 | +0.3 | 0.1 |
| overall width (outer tyres) | 171 front / 166 rear | 171.1 | 0 / +5 | |
| tyre width | 27 ± 3 | 20.6 ± 4 | −6.4 | 1.3 |
| wheel radius | 30 ± 1 | 29.0 ± 1.3 | −1.0 | 0.6 |
| front track (centre-to-centre) | 144 ± 4 | 150.5 ± 5 | +6.5 | 1.0 |
| rear track (centre-to-centre) | 139 ± 4 | 150.1 ± 4 | +11.1 | 2.0 |
| ground clearance (tub floor) | 28 ± 6 | 22.3 ± 5 | −5.7 | 0.7 |
| shock tower top z | 52 ± 8 | 65 ± 5 | +13 | 1.4 |
| plate top z | 60 ± 4 | 77.8 ± 5 | **+17.8** | **2.8** |
| camera lens x / z | 218.5 / 119 | 228.8 / 133.1 | +10.3 / +14.1 | 1.2 / 1.4 |
| camera pitch (CAD face) | 15.9 ± 2.3 | 16.0 ± 8 | +0.1 | 0 |
| tail LED (guess) | (−16, 0, 76) | (−13, 0, 102) | | guess both |

Differences are Astra minus Fable. Track definitions are the same (tyre-centre planes), so Fable's narrower tracks come with its wider tyre (27 vs 20.6), while both read the same ~171 mm over the front tyres.

## Reading (mine, untested)
- **Horizontal geometry agrees** (wheelbase, overall width, wheel radius); the rear track is the one 2-sigma miss, and it follows from the tyre width.
- **The vertical stack is the real disagreement:** Astra puts the deck 14–18 mm higher (plate top 77.8 vs 60, lens 133 vs 119, towers 65 vs 52). Neither model has a straight side photo, so heights come from low 3/4 views with an unknown pitch; both stated sigmas (4–8 mm) are too small for this. Weak external hint: the 10-16 onboard calibration read the lens at 135 mm (known to read lengths short), nearer Astra's 133 than Fable's 119. Not a proof.
- So neither is shown "better". The camera height drives the sim's perspective, so this one matters.
- **Three measurements settle most of it (about 5 minutes with a ruler or calipers):** tyre width, ground to the plate's top face at its side edge, ground to the centre of the camera lens. A straight side photo at car height from 1 m with the tape along the centreline would pin the whole vertical stack.

## Left / next
- Finish with Codex after the limit resets (22:46): `REPORT.md`, the three stage renders, strip, hero. Continuation brief prepared: `piracer_model_astra/CONTINUE.md`. Quota is the user's; not launched.
- Optionally cross-check both models on the same hold-out photo once the ruler numbers exist.

## Side-by-side renders (2026-10-22 20:50, agent report, GPU Cycles/OptiX, same rig for both)
Images in `2026-10-22-astra-vs-fable-piracer-model/` (this folder's sibling): `overlay_all.png` (collision silhouettes, Fable orange, Astra blue, 10 mm grid), `contact_A.jpg` (complete), `contact_B.jpg` (geometry only), `A_/B_{iso,side,front,top,rear}.jpg`. Sources, scripts and raw renders: `~/.SecretProjects/deepracer-studies/tools/piracer_compare/` (uncommitted; `.gitignore` keeps the rebuilt Fable scene out because it embeds the unlicensed rpi4 mesh). Both scenes and both collision STLs are in base_link (rear axle at x 0, mid-y 0, ground 0; Fable's tread blocks sit 0.2 mm above z 0; Astra's .blend is in metres, Fable's in mm).
- **Deck:** the same CAD moved as one piece, 17.8 mm up and 5.5 mm forward in Astra; the lens is 14.1 mm higher and 10.4 mm further forward, of which about 4 mm of x is a mounting choice (Astra puts the camera board on the upright's front face, Fable the lens centre in the CAD hole), not a measurement.
- **Chassis height, not in the table above:** Fable's tub is a box z 28–50 over x −20..190 with the plate 10 mm above it; Astra's runs z 22–32 over x 22..141 with a 45 mm gap to the plate bridged by pins and towers. Rail top 50 vs 32 mm. One more ruler reading to take: ground to the chassis rail top.
- **Wheels:** outer tyre faces coincide (front 85.5 mm in both); the track difference is the tyre width.
- **Modelling errors found (not measurement differences).** Fable: re-running its documented `--assembly --detail` command overwrites `out/piracer_collision.stl` with a 371-shell version (loose tread blocks, 25.4 mm tyres) instead of the delivered 9-shell 27 mm one; in detail mode the tyres render 25.4 mm wide, not 27; the CSI ribbon is turned 90°; the `camera_lens` cylinder points horizontally while the board is pitched 15.9° (cosmetic); the +y rear post passes through the adapter bar; the adapter sockets overlap the tub collision box by 4 mm. Astra: the collision tub hull covers only x 22..141, z 22..32, so the visible differentials and front gear cover have no collision shape and nothing fills the 36 mm between the hull and the adapter; the upright's base tab is left out of the collision beams (acceptable). Nothing floats and no wheel is offset in either.
