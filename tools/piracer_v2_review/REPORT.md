# Independent final audit of merged model v2

Completed 2026-10-27. Work follows `BRIEF3.md`; independent probes and new artifacts are in `out_review2/`. No network or new stage renders. CPU-only audit and seven diagnostic overlays completed in approximately 30 minutes, within the 1.5-hour budget.

## DONE

1. Independent saved-scene wiring/ribbon and exported STL audit completed. Findings and precise scope below.
2. Read and visually inspected the local manufacturer drawing; retracted the earlier Pi 4 Ethernet/USB ordering finding.
3. Compared dimensions and saved objects, reproduced and inspected all seven fixed-camera overlays, and independently measured a four-degree-roll build.
4. Inspected the existing stage strip, labelled exploded image, and hero; critique recorded below.
5. Wrote and validated the 77-row dissertation appendix, with explicit ranges, uncertainty types, source links, statuses, and measurement follow-ups.
6. Final recommendation and a reusable proposal caption completed. All six brief tasks are finished.

## CHANGED

Created review-only scripts and JSON evidence under `out_review2/`; source models and earlier outputs are untouched.

## VERIFIED

26/26 contact assignments align; ribbon face clearance and regular-leg bend/twist pass; the disclosed motor-wire bend failure reproduces. Five within-bundle wire-pair overlaps are newly identified. STL has 50 closed surface shells, grouped into 49 vertex-connected components.

## LEFT

No unfinished audit tasks. Model repairs and physical measurements are follow-up work, not silently applied here: repair the five within-lead overlaps and motor-lead bend; validate physical FFC length/folds/strain relief; qualify the collider topology; correct the exploded hole label and stale tail coordinates; obtain plate/lens/tyre measurements and final hardware identification. None of `inputs/`, `v2/`, `context/`, or earlier outputs was edited.

## DECISIONS

Use actual saved spline/mesh geometry and independently computed distances/topology. Named contact properties specify intent, not proof of real hardware pinouts. Treat finite sampling and design-path quantities explicitly; do not equate them with physical cable validation.

## BLOCKED

None for this audit. Actual final installation, connector pinouts, cable specifications, and disputed dimensions remain physically unmeasured.

## Task 1 — independent re-check (complete)

Read `v2/out/piracer_merged.blend` with an independent Blender probe, adapting the earlier review approach without importing/calling v2's checker. Round-wire endpoints and paths come from actual POLY splines; ribbon sections come from actual sheet vertices. Rebuilt evaluated-object BVHs in millimetres. The STL is parsed independently. Scripts run under `nice -n 10`, with Blender runtime directories inside `out_review2/runtime`.

| v2 claim | Verdict | Independent result |
|---|---|---|
| 26/26 contact ends on their own axes, lateral 0.000 mm | **Confirmed at stated precision** | 26/26; maximum lateral error **0.0000121 mm**, numerical float noise. This count includes **24 round-conductor ends and two ribbon connector endpoints**, not 26 separately resolved FFC conductors. JR/DuPont/LED/bullet endpoints were additionally compared to the actual modeled metal-pin axes. Physical pin numbering/polarity is still unverified. |
| Ribbon full-width clearance, 0.5 mm margin, zero violations | **Confirmed for the sampled geometry** | **2,853** native sheet samples, **2,466** after the same 6 mm terminal exclusions: zero violations. A denser independent interpolation over every sheet quad gives **35,037** samples / **31,922** after exclusions: also zero. Threshold is **0.575 mm** from mid-surface to solids (0.5 margin + 0.075 half-thickness). Includes the upright and cooler. Drawing guides are not solids. This is not a proof about the unsampled continuum or insertion regions. |
| Ribbon folds 90.0 / 37.5 / 37.7° | **Confirmed for the defining route; qualified for the final mesh** | Recomputed design-path direction changes **90.000 / 37.526 / 37.654°**. Actual mesh trims portions near the creases: adjacent mesh headings give **90.000 / 37.723 / 37.562°**. These are route turns, not measured physical fold dihedral angles. |
| Ribbon twist 0° | **Confirmed to reported precision on regular legs** | Width frames recomputed from actual mesh: maximum absolute net parallel-transport twist **0.000011°**. Does not establish real connector contact-face orientation or crease durability. |
| Ribbon minimum flatwise radius 2.05 mm | **Confirmed on regular legs** | **2.0464 mm** from actual mesh-section centres. Sharp crease junctions are excluded; no finite physical crease radius is modeled. |
| Ribbon length 249.9 mm | **Confirmed as design-path length, not exact sheet-centreline length** | Re-summing the defining samples gives **249.8662 mm**; all actual mesh section centres match those samples within **0.0000074 mm**. Trimming near folds shortens the final mesh centreline to **249.0651 mm**. Neither length includes demonstrated insertion/strain-relief allowance: a nominal 250 mm cable remains marginal. |
| Zero cable-vs-cable clearance violations | **Confirmed only between different named leads; not confirmed for all conductors** | Dense mesh probes find zero between-lead violations; exact segment distances for all **231** round-wire pairs independently agree. Closest different-lead round-wire surface gap is **0.9503 mm**, above 0.5. However, the checker exempts entire same-lead groups, concealing **five penetrating wire pairs**, listed below. Allowing touching does not justify penetration. |
| Bend radius ≥1.5×OD: 22/23 pass | **Confirmed under the stated screening convention** | **21/22** round wires pass; regular ribbon legs pass their separate 2 mm rule, giving **22/23**. `Motor_lead_neg`: **2.3236 mm**, required **3.3000 mm** (OD 2.2). Discrete polyline circumradii are a screening approximation, not a manufacturer's cable qualification. |
| Collision compound: 49 shells | **Not confirmed as a surface-shell count; confirmed as vertex-connected components** | **50 edge-connected closed surfaces**. Two shells share **one exactly matching vertex**, producing **49 vertex-connected components**, the definition used by v2. This pinches the mesh connectivity at a vertex; it is not one ordinary manifold surface shell. Geometrically, the two boxes abut over a coplanar face patch, but those interface faces have not been removed/welded into a union. |
| Collision compound: zero non-manifold, all volumes positive | **Qualified confirmation** | **0 non-manifold edges**, 0 inconsistently oriented edges, 0 degenerate triangles; all **50** surface-shell signed volumes positive, smallest **1.55999984×10⁻⁷ m³**. There is nevertheless the shared non-manifold vertex above. Closed positive-volume pieces do not establish a non-overlapping union or a measured mass/CoM. |

The newly found within-lead overlaps are independently checked both against evaluated cable surfaces and with exact segment-to-segment distances. A negative surface gap is overlap of the nominal insulation volumes:

| Wire pair | Minimum centreline separation (mm) | Surface gap (mm) |
|---|---:|---:|
| `PWM0_ESC_lead_0` / `_1` | 0.2158 | **−1.0842** |
| `PWM1_steering_lead_0` / `_1` | 0.0202 | **−1.2798** |
| `PWM1_steering_lead_0` / `_2` | 0.0380 | **−1.2620** |
| `PWM1_steering_lead_1` / `_2` | 0.0202 | **−1.2798** |
| `VIN_pigtail_black` / `VIN_pigtail_red` | 0.2548 | **−0.8452** |

Keeping conductor offsets fixed in the vehicle frame does not keep them transverse to a bending cable. Repair requires a transported cross-section or separately routed nonintersecting conductors; retain endpoint contact alignment while doing so. No model edits were authorized by this audit brief.

Evidence: [independent electronics results](out_review2/analysis/electronics_geometry_audit.json), [exact wire-pair distances](out_review2/analysis/wire_pair_audit.json), [STL topology/volumes](out_review2/analysis/collision_audit.json). Probe sources: [electronics_audit.py](out_review2/electronics_audit.py), [wire_pair_audit.py](out_review2/wire_pair_audit.py), [collision_audit.py](out_review2/collision_audit.py). The first exploratory single-ray inside test was replaced by three-direction voting with a 0.001 mm ray advance to eliminate floating-point repeated-face hits; the final results above are from the corrected probe. Cable penetration findings also have an independent analytic distance check.

## Task 2 — the rejected Pi 4 port finding (complete)

**I was wrong in the earlier review. I now agree with v2 about the Ethernet/USB order.** I read the locally archived Raspberry Pi Ltd whitepaper, *Transitioning A Product From Raspberry Pi 3 To Raspberry Pi 4*, RP-003475-WP-1, and rendered and inspected its **printed page 5 (PDF page 6)**. The Pi 4B drawing places the **Z=13.5 mm RJ45 socket at 45.75 mm from the USB-C/HDMI edge**, beside the 40-pin GPIO header. The two stacked USB sockets are at **27 and 9 mm**. In contrast, the Pi 3B drawing above it puts RJ45 at **10.25 mm**, beside the audio/HDMI edge. My previous finding described that older arrangement, not the Pi 4B.

The drawing confirms the end-socket positions and the disputed Ethernet side. Its dimension drawing does not itself label the two USB stacks by generation; that detail should not be presented as text read from this drawing. The decisive review finding—moving Pi 4 Ethernet away from GPIO—must be withdrawn. V2 was right to reject it and to correct the old USB centre offsets from 29/11 to 27/9 mm.

Evidence: [original local PDF](v2/inputs/docs/RP-003475-WP-1-Transitioning-from-Pi3-to-Pi4.pdf), [inspected drawing page](out_review2/analysis/pi4_drawing_printed_page5.png), [extracted text](out_review2/analysis/pi4_drawing_printed_page5.txt). No network was used.

## Task 3 — unchanged geometry, overlays, and deck roll (complete)

**Dimensions: all 77 original nominal values are identical; the full entries/block are not.** V2 has **78** entries after adding `deck_roll_deg = 0`, SD 4°. Five original entries have widened SDs and new uncertainty notes, exactly as v2 declares: `deck_bottom_z` **5→12 mm**, `plate_top_z` **5→12 mm**, `camera_y` **3→6 mm**, `camera_z` **8→15 mm**, `camera_roll_deg` **3→5°**. The other 72 entries are identical in full. Thus “77 identical entries” is only correct if “entries” means their nominal values.

The seven residuals reproduce. The original solved camera poses were fixed, with no refitting. The numerical metric is the unweighted RMS of feature RMS values, converted to local image-plane millimetres; it is **not a measured 3D accuracy**. New saved-mesh overlay layers were rendered on CPU (16 samples), composited with the original photo copies, and all seven full overlays were visually inspected.

| Photo | Earlier RMS (mm) | v2 RMS (mm) | Inspection of new overlay |
|---|---:|---:|---|
| 3 | 1.383 | **1.383** | CAD plate/upright and principal wheel outlines align; rear support tips remain approximate. |
| 5 | 2.283 | **2.283** | Doubled plate/support edges and rear wheel mismatch remain visible; tape/tyre ground-reference conflict persists. |
| 6 | 1.456 | **1.456** | CAD outline and near wheels agree; far-side occlusion limits comparison. |
| 8 | 1.750 | **1.750** | Overall wheels/tub/motor layout agrees; modeled internal boxes and supports are simplified. |
| 9 | 1.730 | **1.730** | Same broad agreement; rear support tips extend beyond the photographed ones. |
| 11 | 2.947 | **2.947** | Wheel sizes align reasonably; suspension anchors and rear supports still mismatch. |
| 12 | 2.206 | **2.206** | Tub and wheels broadly agree; front tyre/suspension shape remains approximate. |

Largest original-to-v2 RMS difference before rounding: **0.00000636 mm**, attributable to rounded resolved parameters. This reproduces the earlier residuals, including #11's 2.947 mm, without implying that the original fit's systematic uncertainty disappeared.

**Object differences:** audited evaluated world geometry and transforms from `out/piracer.blend` and `v2/out/piracer_merged.blend`, including presentation cameras/lights. **395→515** objects; **270** names in common; **151** unchanged in the recorded geometry/transform test; **119** changed; **245** additions and **125** removals/replacements. Of the changed common objects, **90** have bounding-centre or extent changes above **0.001 mm**. Electronics, cables, collision shapes, stage camera and cyclorama changes are within the declared scope. The earlier rear-support, battery-retainer, spring and steering-link differences reproduce.

**Additional changes beyond the specific declared core-change list:** all **24** deck fastener parts below change at roll zero. They now follow the deck pitch; the declaration that screw-cross Z extents merely shrink by 0.016 mm is stale for v2.

| Objects (each suffix denotes a separate object) | Bounding-centre delta XYZ (mm), approximately | World-extent delta XYZ (mm), approximately |
|---|---|---|
| `Deck_M2p5_screw_0`, `_1`, `_2`, `_3`, `_4`, `_5` | −0.0846, 0, +0.0007 | **+0.2026, 0, +0.0406** |
| `Deck_screw_head_0`, `_1`, `_2`, `_3`, `_4`, `_5` | +0.0110, 0, −0.0001 | **0, +0.0213, +0.0810** |
| `Deck_screw_cross_0_-1`, `_0_1`, `_1_-1`, `_1_1`, `_2_-1`, `_2_1`, `_3_-1`, `_3_1`, `_4_-1`, `_4_1`, `_5_-1`, `_5_1` | +0.0237, 0, −0.0002 | **−0.0003, ≈0, +0.0249** |

These are small, sensible orientation corrections, not changes to the fitted plate/wheel datums. [The explicit 24-name table](out_review2/analysis/undeclared_object_changes.md) avoids ambiguity in the abbreviated names above. [Full object inventory and deltas](out_review2/analysis/object_changes.md) include every addition/removal and significant common-object change.

**Roll parameter: confirmed for the requested datums.** Built a separate roll-4 scene into `out_review2/roll4/` using the v2 builder as the system under test, with its checking/export routines bypassed. Independently fitted the actual plate top-face plane and compared actual transformed CAD vertices and lens marker to the saved roll-zero scene:

| Quantity at roll +4° | Independent result |
|---|---:|
| Plate top, left edge at centre longitudinal section | **81.5116 mm** |
| Plate top, centre datum | **77.7628 mm** |
| Plate top, right edge | **74.0139 mm** |
| Lens lateral displacement | **−4.60147 mm** (vehicle right) |
| Lens vertical displacement | −0.16068 mm |
| Camera roll / pitch / yaw | **4.15946 / 15.93163 / 1.07582°** |

These round to the claimed **81.5 / 77.8 / 74.0 mm**, **−4.6 mm**, and 4.16°/15.93°. Maximum CAD vertex-set rigid-transform discrepancy is **0.0000217 mm**; maximum deck-part vertex-centroid discrepancy **0.0000237 mm**. Core chassis meshes stay fixed. The 24 round-wire contact assignments still align to within **0.0000093 mm**. Rebuilding cylindrical/hexagonal primitives changes their facet phase about their own axes, so the entire detailed mesh is not a bitwise rigid rotation: maximum nearest-vertex discrepancy is **0.6833 mm** on a hex standoff, despite its correct centre. This does not invalidate the checked deck/lens positions. No claim is made here that every roll-4 cable clearance was re-audited.

Additional topology identification: the collider surfaces sharing one exact STL vertex in Task 1 are `COLLISION_battery` and `COLLISION_esc` (matching their independently measured bounds). Their boxes abut on the plane X≈98 mm; the shared graph vertex does not mean the actual geometric contact is limited to a point. Treat them as separate collision pieces, not one manifold union shell.

Evidence: [fixed-pose residuals and dimension differences](out_review2/analysis/fixed_pose_residuals.json), [seven-overlay contact sheet](out_review2/overlays/overlay_contact.jpg), individual `out_review2/overlays/overlay_*.jpg`, [roll measurements](out_review2/analysis/roll_audit.json), [roll probe](out_review2/roll_audit.py).

## Task 4 — existing stage renders (complete)

Visually inspected [the strip](v2/out/renders/stages_strip.png), [labelled exploded view](v2/out/renders/stage_2_exploded_labelled.png), and [hero](v2/out/renders/hero_complete.png). No new stage renders were made.

The **hero is usable and readable**: soft contact shadows ground the tyres, the neutral background separates the car, and the CAD deck/board stack hierarchy is clear. The narrow tyres and tall deck remain plausible provisional choices, not visually proven dimensions. The very smooth rectangular electronics and clean plastic/metal finish should read as a CAD illustration rather than a photograph of an installed assembly.

- The long ribbon has unsupported spans and sharp folds; the high jumper loops and loose side pigtails have no evident strain relief. Nothing in a static collision test establishes vibration resistance, snag clearance, steering/suspension swept clearance, or that a 250 mm FFC can be inserted and retained. The within-bundle overlaps from Task 1 are largely hidden by the viewing angle and housings.
- The tail module's attachment is not demonstrated, and the photographed stock controller/servo should not be mistaken for verified final hardware. The labels help by saying “estimated,” “nominal,” and “final type unknown.” Preserve those qualifications in the proposal caption too.
- The assembled panels in the strip leave a large empty upper area because they share the exploded framing. The hero is a better lead figure; the exploded view is useful for explaining the hierarchy, but its extended cables are a presentation reroute, not measured installed lengths or a disassembly sequence.
- **Correct the exploded label** “transverse on 3 of the plate's 4 holes”: three plate holes match three of the Pi board's four mounting positions; the fourth matching plate hole is absent. Say **“transverse on three matching plate holes; fourth board corner on an unscrewed spacer (assumed).”** The current label conflates board holes with plate holes.
- The pale deck surfaces lose some edge contrast, and small labels/leader lines will need adequate printed size. Lighting otherwise does not conceal gross geometry or introduce an obvious scale inconsistency. The exploded footer's implementation expression `assembly_lift_mm × 0.42` could simply say “illustrative separation; not to scale.”

## Task 5 — dissertation parameter appendix (complete)

Created [appendix_car_parameters.md](out_review2/appendix_car_parameters.md): **77 scalar/count quantities** with value/range, stated uncertainty, one of the four requested statuses, local source references, and a concrete way to settle each. This is a curated appendix, not a one-to-one dump of the 77 original dimension keys. It contains **28** photo-derived entries, **18** user-CAD/documented-caliper entries, **25** assumptions, and **6** explicitly unmeasured placeholders. All local links were checked.

Plate top remains **55–80 mm**, tyre width **17–27 mm**, and aperture height **111–136 mm**. The actual lens is **unobserved**; its candidate range is conditional on the assumed offset. Mass, CoM and steering lock remain unknown, with any simulation guesses clearly separated. The original SDs are distinguished from engineering allowances, sensitivity envelopes and conditional derived ranges. Small formal fitting errors are not promoted into physical confidence bounds.

Re-ran the independent CAD top-boundary extraction: the three Pi-matching holes are at **(−42.8,−4), (15.2,−4), (−42.8,45) mm**, nominal diameter **2.4 mm**, pitch **58×49 mm**. The fourth matching position is absent. Read the user's adapter documentation and generator constants to distinguish actual caliper datums from author-marked design estimates. Inspected #13–15 in addition to the seven fit-photo overlays.

One appendix consistency issue: the unchanged legacy `tail_led_x` / `tail_led_z` dimension values (**−13 / 101.7822 mm**) do not describe the saved v2 tail marker (**−9.0231 / 105.6993 mm**). The appendix uses the saved placement with broad assumed uncertainty and flags the stale fields. This is within the declared tail-installation redesign, but the parameter file should not be treated as an exact specification of that marker.

## Task 6 — final recommendation (complete)

**Yes: v2 is good enough to show in a proposal as a “photo-measured model with stated uncertainties,” provided the assumed installation is identified explicitly.** The CAD registration, retained nominal chassis dimensions, reproduced overlays and functioning deck-roll parameter support that description. The hero is the strongest presentation image. It is not evidence of a built, electrically validated, collision-free or dynamically calibrated vehicle.

The figure/caption and nearby appendix must retain these qualifications:

1. **Unresolved dimensions:** plate top **55–80 mm**, tyre width **17–27 mm**, aperture height **111–136 mm**; actual installed lens centre remains unmeasured and offset-dependent. Do not hide the low-height branch behind the high-branch nominal/SD.
2. **Fit versus accuracy:** the **1.383–2.947 mm** residuals are image-plane fitting discrepancies, not independent 3D accuracy or manufacturing tolerances.
3. **Assumed installation:** Pi/HAT/camera/LED mounting, physical connector pinouts and cable routes are unphotographed. The nominal three-wire servo representation is not proven by the stock harness; the supplied document's “4-pin servo” requires hardware identification.
4. **Known model limitations:** five same-lead conductor overlaps, `Motor_lead_neg` radius **2.324 < 3.300 mm**, and a near-250 mm ribbon without demonstrated insertion/slack allowance. “Zero cable collisions” is not an acceptable blanket claim. State the STL as **50 closed surface shells / 49 vertex-connected components, zero non-manifold edges**, rather than an unqualified manifold union. Correct the three-hole label if using the labelled exploded image.
5. **Unknown dynamics:** mass, CoM and steering lock are placeholders; the equal-density collider proxy is not a measured CoM. No dynamics or handling validation follows from these renders.

**Single most valuable measurement:** ground-to-plate-top height at the plate's longitudinal midpoint with the complete car settled on a flat surface. If possible, read both side edges in that same operation: their mean settles centre height and their difference reveals roll. This resolves the dominant tape-versus-tyre height branch and improves the lens-height estimate more directly than another unconstrained photo fit. Aim for about ±0.5 mm reading precision; this is a target, not a claimed achieved uncertainty.

A concise [proposal figure caption](out_review2/proposal_figure_caption.md) is supplied. Final verification: all audit JSON files parse with finite values; all report/appendix local links resolve; all seven generated overlays, the manufacturer drawing, the three requested stage images and supplemental photos #13–15 were inspected. Earlier assets were preserved. **Finished.**

