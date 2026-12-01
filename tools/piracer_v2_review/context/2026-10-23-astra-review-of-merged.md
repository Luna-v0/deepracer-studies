<!-- Written by GPT-6-Astra (Codex), session 2, 2026-10-23 00:00-00:27; stopped by the usage limit during task 5 (stage renders). Copied by the manager; sources and artifacts: ~/.SecretProjects/deepracer-studies/tools/piracer_merged_review/ -->
# PiRacer merged model review

DONE: Tasks 1–4 complete; geometry/residual comparison, wiring audit, roll/#13 fitting, and parameter proposal.

CHANGED: Review-only scripts, analyses, overlays and proposal in out_review/; source assets preserved.

VERIFIED: Dimensions block identical; seven saved-mesh overlays inspected; electrical geometry and CAD holes checked; fits and YAML proposal validated.

LEFT: Task 5 stage renders and final verification.

DECISIONS: Preserve inputs/, merged/, context/, and out/; write review artifacts only to out_review/ and this report. No network. All estimates will distinguish measured values from assumptions.

BLOCKED: Exact final electronics installation and disputed dimensions remain unmeasured; no blocker to requested review artifacts.

## Task 1 — geometry and seven fixed-camera overlays (complete)

**DONE:** Loaded `out/piracer.blend` and a copy of `merged/out/piracer_merged.blend`, compared every evaluated object, reran the analytical landmark/tyre-support residual machinery using the original seven solved camera poses, and rendered the actual merged meshes with those cameras. Inspected all seven full overlays. No camera refitting was allowed in this comparison.

**VERIFIED:** All **77 entries of the dimensions block are identical**, including values, SDs and provenance. Core CAD, wheel and chassis geometry is retained. Residuals below reproduce `measurement_audit.py`'s unweighted RMS across feature RMS values, converted to image-plane millimetres at each feature's depth. They are fitting residuals, not independent accuracy or 3D errors. Merged rounded parameter values change the results by less than 0.000007 mm; the main saved meshes were checked separately so this is not merely a YAML comparison.

| Photo | Original RMS (mm) | Merged RMS (mm) | Visual review |
|---|---:|---:|---|
| 3 | 1.383 | 1.383 | Plate, upright and wheel outlines closely align; rear support details are approximate. |
| 5 | 2.283 | 2.283 | Main deck agrees; visible doubled deck edge and rear tyre mismatch remain. Tape/ground conflict is not cured by the merge. |
| 6 | 1.456 | 1.456 | CAD perimeter and near wheels agree; far wheels are partly occluded. |
| 8 | 1.750 | 1.750 | Tyres and motor broadly align; suspension/internal details are illustrative. |
| 9 | 1.730 | 1.730 | Same conclusion as #8; rear pin/support detail is imperfect. |
| 11 | 2.947 | 2.947 | Near wheels align; lower shock anchors and rear supports have conspicuous mismatch. |
| 12 | 2.206 | 2.206 | Wheels and tub outline broadly align; front tyre and shock detail have residual mismatch. |

The earlier comparison's “1.4–2.3 mm” description missed #11: the archived data and this rerun give **2.95 mm** there, dominated by the lower front shock feature (7.69 mm feature RMS).

**CHANGED (merge versus original, not edits made here):** 391 original versus 494 merged objects in the audited types; 266 names in common, 160 exactly unchanged in evaluated vertex hash/transform. Of 106 changed common objects, 77 have world bounds changes above 0.001 mm and 29 are smaller float differences or internal mesh changes. The complete per-object position/extent deltas and added/removed inventories are in [object_changes.md](out_review/analysis/object_changes.md), with machine-readable snapshots alongside it. Main changes are the transverse Pi/HAT, ports, headers, cables, connectors, LED and expanded collision compound. Small unadvertised core changes: two rear support curves shrink about 0.165 mm in X / 0.059 mm in Z; two battery retainer curves about 0.014 / 0.146 mm; steering drag link about +0.012 / −0.103 mm; four spring envelopes change at most 0.029 mm; twelve deck screw-cross grooves shrink 0.016 mm in Z. These do not change the fitted landmarks, but “all geometry kept wholesale” is too strong.

**Artifacts:** [residual comparison](out_review/analysis/fixed_pose_residuals.json), [overlay contact sheet](out_review/overlays/overlay_contact.jpg), seven `out_review/overlays/overlay_*.jpg`, rendered RGBA layers, object snapshots, `audit_blend.py`, `residual_audit.py`, `compose_overlays.py`. OPTIX then CUDA were attempted: neither exposed a GPU. CPU Cycles, 16 samples, OIDN; approximately 7–9 seconds per overlay. The first visibility pass was corrected to hide the deck on bare-chassis photos and rerendered before review.

**LEFT:** Tasks 2–5.

## Task 2 — electronics and cabling review (complete)

**DONE:** Read the supplied Pi instructions, inspected photos #14/#15 and source code, extracted the plate's actual top-face boundary loops from STL, and probed conductor endpoints and the full ribbon width in the saved scene. This is an offline review: the directory does not contain a Waveshare schematic or Pi 4 mechanical drawing. Exact revision-dependent terminal positions cannot be certified from the nominal model or its own comments.

**Electrical assignments:** The documented connections are right: PCA9685 **ch0 → ESC signal + ground, ch1 → servo signal/power/ground, ch2/3/4 → tail LED R/G/B**, with a common ground (using the unused ch5 GND is valid). Removing the ESC red/BEC conductor is right for the documented stock DeepRacer ESC and a prudent provisional model for the unspecified final ESC; its actual BEC arrangement needs identification. Battery **outer red → VIN+, outer black → VIN−**, centre cell-tap wire insulated/unconnected; main two-wire lead → ESC; two brushed motor leads → motor. VIN polarity labels match the modeled red/black nets, but assigning plus/minus to physical screw locations remains an assumption until the real HAT silkscreen is checked. Wire colour alone does not establish battery polarity.

The Pi's standard 40-pin interface uses **physical pin 3 = BCM2/SDA1, pin 5 = BCM3/SCL1, pins 2/4 = 5 V, pin 6 = GND** (other grounds also exist); physical pin 1 is 3.3 V logic supply, not VIN. The supplied doc says the HAT's buck supplies the Pi through the header. The modeled header is a 2×20 mechanical pin array with no per-pin netlist or pin-1 marking, so it does **not** demonstrate correct I²C/power pin numbering or header orientation. The tail channels are PCA9685 channels, not BCM GPIO 2/3/4. The doc's BCM9–17 side-LED outputs refer to other LEDs, absent from this model.

| Merge assumption or claim | Verdict | Evidence and what settles it |
|---|---|---|
| Transverse Pi on three real holes | **Right** | Independently extracted STL holes at (−42.8,−4), (15.2,−4), (−42.8,45) mm, diameter 2.4 mm; pitch 58×49 mm. These match the three modeled standoffs. The fourth (15.2,45) is absent. |
| Fourth corner rests on an unscrewed spacer | **Plausible** | Mechanically sensible; not photographed. A fitted-board photo or assembly inspection settles it. The box PCBs do not actually have drilled hole geometry. |
| USB end car-right / GPIO edge front | **Plausible** | Consistent with the selected nominal board registration and holes; the deck photos have no Pi. Confirm with a top photo of the installed stack. |
| Pi 4 end-port ordering | **Wrong for the standard Pi 4 B layout** | Code puts Ethernet nearest GPIO and USB2 nearest HDMI/audio; Pi 4 B has Ethernet nearest the audio/HDMI side and USB2 nearest GPIO. This is a nominal-layout review from standard board knowledge, not a locally archived manufacturer drawing; verify the board revision before dimensioning replacement boxes. |
| Pi CSI at 45 mm from non-USB end, width along short axis | **Plausible and materially better** | Position between micro-HDMI1 and audio is consistent with Pi 4; the original 19.5 mm placement was not. Exact 45/12.25/21.5 mm values are nominal assumptions here; no local manufacturer drawing verifies their ±1 mm SD. Confirm against board or drawing. |
| Ribbon route and 234.2 mm length | **Plausible route, clearance claim wrong** | Length meets local doc's 200–250 mm. No installed-camera photo verifies route, face/contact orientation, bendability or strain relief. Full-width probing finds clearance failures missed by the centreline checker (below). |
| HAT PWM row order, ch0 at left, VIN terminal position | **Plausible, unverified** | The doc fixes channel functions but not their physical board locations. Code uses PWM/V+/GND rows at 2.54 mm; exact direction, ch0 end and screw polarity need the actual board silkscreen/schematic. Routing convenience is not evidence of channel numbering. |
| Pi 8 mm spacers; HAT 22 mm board separation and four spacers | **Plausible** | Matches the model's selected mounting pattern and clears its small cooler. Heights are guesses (existing SD 3/5 mm), and the recommended active Armor cooler/fan is not modeled. Measure installed stack/cooler. |
| ESC front-left slot, servo rear-right slot, balance rear-left slot | **Plausible** | Slots exist in CAD outside most of the bar; final installation unphotographed. YAML's servo `opening: window` is **wrong/stale**, contradicted by builder and README. The central window is over the solid adapter bar (its edge reaches about 0.1 mm beyond the nominal bar, not a usable wire passage). |
| Servo brown/red/orange from photo #14 | **Unproven; plausible only for a replacement JR-style lead** | Photo shows the stock receiver/controller and multicolour servo harness, not the final HAT wiring. It does not establish a standard three-wire pinout. The supplied doc itself says “4-pin servo”; this conflicts with the modeled 3-pin JR assumption. Identify replacement servo, connector and controller compatibility. |
| ESC type and colours | **Plausible placeholder** | Final controller is unspecified; the tub photos show stock electronics. Do not infer the final ESC signal-pin order from those photos. |
| Pack rear-end exits, two-pin housing on pack, motor bullets and tie | **Right qualitatively** | Visible in #14/#15. Exact housing family, bullet diameter, lead lengths and polarities remain estimated. Motor colour does not prove rotation direction. |
| Tail KY-016 on bracket rear pad | **Plausible** | Fits a rear-facing LED illustration but is unphotographed and lacks a modeled fastening method; retain 15 mm position SD and “estimated”. Confirm real holder/module and its pin labels/resistors. |
| Mass, CoM and steering lock placeholders | **Right to leave unset** | Equal-density collider centroid is not a measured CoM. Weigh/balance the complete car and measure steering limits. |
| Bend radius ≥1.5×wire OD | **Plausible screening rule, not a validated cable specification** | Original checks already fail ten wires. Material/cable data and a physical trial are needed; enlarge those loops and add strain relief. |

**New geometric failures:** `electronics_geometry_audit.json` checks actual saved conductor endpoints against their intended header contact axes. Ch0's two wires enter side-by-side across the *channel* direction at ±0.75 mm, instead of the separated GND/PWM rows: each misses its intended row by **2.65 mm laterally**. Ch1 red aligns with V+, but the brown/orange ends are reversed relative to the model's own GND/PWM rows and only spaced at 1.5 mm; each misses the intended row by **4.04 mm**. Thus the **net descriptions are right but the detailed plug-entry geometry is wrong**. A solid black housing hides this visually; a correct repair must fan the ends to individual contacts at 2.54 mm pitch, leaving ch0's V+ cavity empty. The original “23/23 connected” test allows offsets from a shared plug-centre anchor and cannot catch this.

The original ribbon check treats a **16 mm ribbon as a 0.1 mm-radius centreline**. Sampling nine points across each strip section (excluding the same terminal 6 mm) finds its mid-surface only **0.0065 mm from the front CAD upright** and **0.414 mm from a cooler fin**; the requested 0.5 mm clearance plus 0.075 mm half-thickness is violated. There were no inside samples, so this does not establish gross penetration; it does disprove “clear of every solid part” for the ribbon. Face-wide collision and bend/twist checks are required. Cables versus cables and contact orientation also are not covered by the archived checker.

**Artifacts:** [electrical geometry probe](out_review/analysis/electronics_geometry_audit.json), [CAD hole loops](out_review/analysis/plate_top_boundary_loops.json), `electronics_audit.py`, `cad_holes.py`. No changes under `merged/`.

**LEFT:** Tasks 3–5. **BLOCKED:** Exact board-revision layouts and actual final wiring cannot be verified without the missing physical board/photo/schematic; this does not block the requested proposal or renders.

## Task 3 — deck roll and the unused rear view (complete)

**CHANGED:** Added `deck_roll_deg` to a review-only version of the original perspective fit in `out_review/fit_roll.py`. The original solver, annotations and outputs remain untouched. Positive roll is right-handed about vehicle +X (left edge rises); the transform is `Ry(−deck_pitch) Rx(deck_roll)` about the original deck datum. All seven camera poses, tape poses and shared fit parameters are re-solved with the same robust loss and feature weights. Tyre width is allowed down to 14 mm, so the old 20 mm lower bound cannot force the result. Roll has a broad ±12° search bound and no zero-roll penalty.

**VERIFIED — roll does not settle the height dispute:**

| Fit / sensitivity | Roll (degrees) | Plate top at centre (mm) | Lens height (mm) | Robust cost |
|---|---:|---:|---:|---:|
| Zero-roll refit, seven photos | 0 fixed | 77.782 | 133.145 | 750.518 |
| Shared free roll, seven photos | 0.888 ± 1.354 formal | 77.822 ± 2.026 formal | 132.655 ± 3.730 formal | 749.142 |
| Force the reported 5.25° and refit everything else | 5.25 fixed | 77.514 | 129.236 | 779.387 |
| Drop only #5's tape constraints | 0.648 | 80.915 | 135.054 | 709.766* |
| #5 only, including tyres, chassis/focal conditional | 2.018 ± 2.987 formal | 76.687 | 133.806 | 144.735* |
| #5 deck + tape only; no tyre support | 3.461 ± 0.635 formal | 59.364 ± 1.993 formal | 117.223 ± 3.798 formal | 1.374* |

\* Costs from different observation sets are not directly comparable. All formal SDs are local, robust-Jacobian estimates with residual-scale correction; they omit systematic model error. Lens height transports the original **assumed 4 mm optical-centre offset** from the CAD front-face aperture `(0,149.5,63)` through the new deck rotation. The photographed hole-centre landmark is a different datum; it is not an observed installed lens.

The actual effect of adding one shared roll parameter is **+0.040 mm plate height and −0.490 mm lens height**, far below their uncertainty. The new joint left/right plate-top edges at the transverse centre section are **78.65 / 76.99 mm**. Roll cannot be equated to the camera's viewing pitch; it also moves the off-plane lens laterally and changes its orientation. A separate test allowing each deck photograph its own roll gives #3 **+2.73±1.93°**, #5 **+2.06±2.42°**, #6 **−2.80±2.02°** formal, showing that a common mechanical roll is not securely identified.

I do **not reproduce 5.25° as a unique shared-fit answer** with this workspace's observations. The earlier adjudication's exact additional picks/toolchain are outside this directory and were not accessed. Its reported 4046→137 chi-square uses a different objective/selection from this robust bundle. The #5 deck+tape-only result still prefers a low deck; adding tyres returns the high branch. That is the important unresolved contradiction. A tilted/curved tape blade, suspension pose, manually picked tread silhouette and assumed wheel radius remain confounded. Fixing radius 1.3 mm below/above the joint estimate moves the plate to **74.93 / 81.73 mm** and lens to **128.13 / 137.92 mm**. A small formal error would therefore be misleading. For a provisional high-deck model I recommend **plate top 77.8 ± 12 mm and lens 133.1 ± 15 mm**, explicitly engineering uncertainty allowances, not Gaussian confidence guarantees. Keep the competing low-height branch in the report rather than average incompatible fits.

**New photo #13 measurement:** Digitised all four rubber silhouettes, six chassis landmarks and eight actual metric tick positions on `20261018_170716.jpg` (1200×1600 EXIF-transposed analysis frame). Tick positions were checked on native-resolution crops rotated to make the tape readable; initial picks at number centres were corrected to the major ticks before the final runs. The photo is a new held-out image, **not a completely independent calibration**: focal length and chassis dimensions either stay fixed to the seven-photo solution or receive explicit broad priors. Rear track and tyre width receive **no size priors**. Tape is modeled at z=2 mm, straight and planar—an assumption tested by removing it.

| #13 method | Tyre width (mm) | Rear outer width (mm) |
|---|---:|---:|
| Original calibration fixed; new pose and tape solved | 21.03 ± 1.31 formal | 161.64 ± 2.67 formal |
| Calibration allowed to move with stated priors | 20.98 ± 0.93 formal | 158.92 ± 1.90 formal |
| No shoulder rounding (cylinder) | 18.70 | 156.87 |
| Shoulder radius drop 1.2 / 3.6 mm | 19.51 / 22.22 | 157.31 / 160.20 |
| Tape omitted, original calibration fixed | 22.74 ± 1.25 formal | 168.41 ± 3.37 formal |
| Rear tyre silhouettes only, plus chassis/tape | 21.30 | 159.10 |

A second estimator avoids tyre-width silhouette fitting: manually pair the visible tread edges at image rows **950, 1000, 1050**, back-project rays onto the assumed circular rolling surface, and measure the resulting transverse distances. It gives **23.24–24.24 mm** across the two tyres/three chords with flexible calibration, **23.76–24.95 mm** with fixed calibration, and **24.85–25.90 mm** without tape. Corresponding outer spans are **158.13–170.99 mm**. These are *visible tread-edge* estimates, not guaranteed maximum sidewall width; the soft shoulder and camera/radius assumptions limit them. The chord overlay exposes precisely which boundaries were measured.

My practical **#13-only summary is tyre width about 23 ± 4 mm and rear outer width about 164 ± 10 mm**. These are rounded engineering estimates spanning the method/calibration alternatives, not pooled statistical posteriors. The 4 mm width allowance includes manual edge/shoulder ambiguity, the 18.7–25.9 mm method range and calibration variation; the 10 mm outer-width allowance includes the tape-sensitive 157–171 mm range. Compared with the earlier **20.6±4**, 23 differs by **2.4 mm (0.42 combined SD)**; compared with **27±3**, it differs by **−4 mm (0.80 combined SD)**. Those SD ratios are descriptive because the error sources are not independent. #13 slightly favours the narrower tyre but **does not exclude 27 mm** once the surface/model ambiguity is admitted. The older rear outer width 170.61 mm and Fable's 166 mm both fit the conservative #13 range.

**DECISION:** Neither new analysis independently settles the disagreement. Retain the merged geometry provisionally; expand/document the uncertainties and expose roll as a fit/model parameter. Do not replace the well-supported seven-photo tracks using this one tape-sensitive rear view. Direct measurements still needed: maximum tyre width and tread-face width with calipers, rear outer width at hub height, ground-to-left/right plate top, and ground-to-lens centre. The two plate edge readings also measure roll directly.

**Artifacts:** `fit_roll.py`, `roll_sensitivity.py`, `fit_photo13.py`, `photo13_tread_chords.py`; JSON fit results and observations under `out_review/analysis/`; [roll comparison overlays](out_review/analysis/roll_review_contact.jpg), [#13 silhouette overlay](out_review/analysis/photo13_calibration_free_overlay.jpg), [#13 direct tread chords](out_review/analysis/photo13_tread_chords_overlay.jpg). All generated overlay variants and the native-resolution annotation crops were visually inspected; final refreshed contact sheets are reviewed again at completion.

**LEFT:** Tasks 4–5.

## Task 4 — proposed parameter changes (complete)

**DONE / CHANGED:** Wrote and YAML-parsed [out_review/proposed_params.yaml](out_review/proposed_params.yaml), a 21-entry change list with paths, values, SDs, reasons, source photos and explicit assumption flags. It retains `dispute_set: astra`, adds a zero-default deck-roll parameter with a 4° engineering SD, widens deck/lens uncertainties, fixes the stale servo-slot description, and specifies contact-anchor, Pi-port-order and full-width ribbon-check repairs. #13's 23±4 mm tyre / 164±10 mm rear-width estimates are evidence entries, not forced replacements for the seven-photo geometry. The near-zero joint-roll improvement does not justify changing the nominal mechanical pose.

**VERIFIED:** Every proposal has provenance and `rests_on_assumptions`; all engineering sigmas are labelled assumed allowances. Categorical changes have `sd: null`. This is a reviewable change list, **not a complete drop-in builder input**: new roll/contact/clearance controls require the corresponding code changes. Proposed fixes have not been applied to the merged artifact or the presentation copy; the stage renders show the reviewed merged assembly. Nothing under `merged/` was edited.

**LEFT:** Task 5 and final report/artifact verification.
