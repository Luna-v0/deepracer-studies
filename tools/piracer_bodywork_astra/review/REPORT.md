# DONE

Cross-review completed offline with writes confined to `review/`. Both source packages remain unchanged. **Neither design meets the full brief. Fable is a better starting point for the camera nose and assembly simplicity; Astra contributes broader coverage and a more conservative verification/manufacturing discipline.**

The intended Fable geometry was recovered from its saved Blender body-frame meshes because all 18 supplied print STLs and all three assembled STLs contain zero triangles. Recovered meshes are review artifacts; the nose remains nonmanifold. No ready-to-print merged design is claimed.

# VERIFIED

Numbers in each cell are **astra / fable / roll4 car variants**, in that order. These are different car models, not the names of the two design columns. For finite sweeps the denominators are **7431 / 6390 / 8202 identical paths for each pair**. See [protocol](PROTOCOL.md) for what each number can establish.

| Common-protocol metric | Astra design | Fable design |
|---|---:|---:|
| Finite paths failed, cables as modelled | 760 / 517 / 774 | 4310 / 3615 / 4747 |
| Finite paths failed, optimistic dressed filter | 755 / 493 / 769 | 2661 / 2031 / 3073 |
| Pi/HAT/cooler/connectors/camera/ribbon failures, as modelled | 716 / 508 / 725 | 1644 / 1549 / 1998 |
| Same fragile subset, dressed filter | 714 / 486 / 723 | 680 / 594 / 777 |
| Camera-only failed paths (same universe) | 390 / 250 / 405 | 5 / 3 / 5 |
| PETG total g, including 11.44 g hardware | 173.47 / 176.58 / 173.92 | 131.38 / 127.89 / 130.73 |
| Printed-material uncertainty ±g; hardware extra | 8.10 / 8.26 / 8.12 | 6.00 / 5.82 / 5.96 |
| Solid PETG + hardware g | 180.32 / 183.42 / 180.64 | 147.58 / 143.78 / 146.97 |
| Volume mm³ used for mass | 132973.85 / 135417.75 / 133225.71 | 107199.41 / 104205.39 / 106719.10 |
| Lowest static protected-object bound mm | 8.63 / 4.96 / 8.42 | 0.00 / 0.00 / 0.00 |
| Protected objects with triangle intersections | 0 / 0 / 0 | 5 / 5 / 5 |
| Broad-wall families passed / 5 | 5 / 5 / 5 | 0 / 0 / 0 |
| Extra FOV half-angle at nominal origin, exact ° | 9.31 / 1.64 / 8.97 | -2.76 / -2.77 / -2.76 |
| Original Astra FOV conservative sample bound ° | 8.30 / 0.86 / 8.02 | -7.27 / -7.30 / -7.27 |
| Extra FOV half-angle at modelled lens glass, exact ° | 10.16 / 2.33 / 9.82 | 0.08 / 0.08 / 0.08 |
| Steering/suspension lower bound mm | 2.13 / 2.09 / 2.13 | 0.00 / -1.94 / 0.00 |
| Lowest added bodywork point mm | 30.00 / 30.00 / 30.00 | 65.34 / 48.40 / 65.75 |
| Printed parts | 39 / 39 / 39 | 6 / 6 / 6 |
| Parts flagged by support/bridge screen | 0 / 0 / 0 | 5 / 5 / 5 |

**Mass qualification:** Astra uses closed meshes, after excluding collapsed zero-area export triangles. Fable uses five recovered closed parts and a closed voxel-column volume proxy for the malformed nose. Thus **131.38 / 127.89 / 130.73 g are conditional estimates, not verified masses of valid delivered print files**. The exact original Fable closed-solid mass cannot be certified. Its ~120 g claim does not survive this common estimate, even before allowing for heavier actual screws/inserts or supports. All 180³ mm bed bounds pass for intended/recovered parts; Fable delivery topology does not.

The raw Astra runs reproduced its published 760/517/774 failures exactly. All six supplementary raw counts also match the saved contact-path recomputation. This is a sampled geometric test, not a probability of failure or a crash comparison. In particular, it credits only the bodywork: tyres, original car parts and floor may stop some low paths in reality. Per-object AABBs also overfill space around bent cables. Fable has far fewer camera failures (5/3/5 versus 390/250/405), despite more failures over the whole protected set. That difference supports keeping its nose concept.

Fable’s remaining camera failures here are front spheres (4/2/4 paths) and one front-right 45° transverse capsule per variant. Roof-family camera paths in this particular common set pass; Fable’s distinct 60°-from-horizontal mouth approach remains a recorded failure in its original test. Neither result implies all roof angles pass.

## Keep-out groups

| Minimum conservative bodywork gap mm | Astra a/f/r | Fable a/f/r |
|---|---:|---:|
| Pi | 9.29 / 9.33 / 8.72 | 3.93 / 3.76 / 3.79 |
| Pi_connectors | 8.90 / 8.96 / 8.42 | 11.65 / 11.65 / 11.65 |
| HAT | 18.99 / 13.93 / 19.20 | 7.90 / 7.68 / 7.73 |
| cooler | 41.69 / 37.73 / 42.32 | 30.80 / 30.80 / 30.80 |
| camera | 18.18 / 32.53 / 17.79 | 7.93 / 7.87 / 7.93 |
| ribbon | 15.11 / 15.15 / 16.13 | 0.00 / 0.00 / 0.00 |
| battery | 26.85 / 11.54 / 29.55 | 23.66 / 0.84 / 26.47 |
| ESC | 43.15 / 43.15 / 43.15 | 32.64 / 15.42 / 35.59 |
| servo | 27.78 / 11.38 / 24.85 | 27.89 / 11.54 / 24.93 |
| wiring | 8.63 / 4.96 / 9.01 | 0.00 / 0.00 / 0.00 |

Fable has source-mesh intersections with **CSI_white_16mm_ribbon, PWM0_ESC_lead_1 and PWM1_steering_lead_0/1/2** in every variant. Those are intersections, not just a pessimistic clearance bound. The rigid camera and Pi fit without these intersections; the routed harness does not.

## What the 63/64 claim actually establishes

| Fable’s recorded original family test | astra car | fable car | roll4 car |
|---|---:|---:|---:|
| As-modelled passes / 64 | 50 | 51 | 50 |
| Filtered wiring, original bars | 64 | 64 | 64 |
| Filtered wiring, geometrically crushed bars | 63 | 63 | 63 |

These counts match its saved JSON and implementation, **not a fresh rerun of Fable’s cloud algorithm**. Each case summarizes a grid of contacts; it is not one trajectory. In the crushed set the failing roof-pitch mouth sphere has effective clearance **8.61 / 8.86 / 8.83 mm**, below the 10 mm roof requirement.

The source filter deletes 1760/5361 ribbon points and 60990/113260 cable points in the astra car (about 33% and 54%), including **100% of both battery leads**. That is not a continuous installed cable route. Moreover, `pass_` checks fragile points but ignores `cable_raw_mm`. Two astra-car cases marked PASS have cable gaps **0.45 mm** (right sphere) and **3.54 mm** (rear-right sphere), already below 5 mm before any deflection. Counting just these would reduce that reported 63 to **at most 61**; the original edge checks do not provide equivalent cable guarantees either.

Our dressed result is explicitly the same optimistic filtering operation for both designs, with exact source membership (22 wire curves plus CSI) and unchanged target paths. Rigid connectors stay protected. It is not a verified physical dressed configuration. See the per-object deletion audit in `supplement/*.json`.

## Camera, motion and manufacture

The nominal camera parameter origin lies about 1 mm behind Fable’s chosen barrel-front apex. Exact clipping finds Fable **clear at the nominal 120×80 view**, but inside the extra 5° margin from that nominal origin: extra reserve −2.76/−2.77/−2.76°. At its chosen barrel-front origin the extra reserve is effectively zero (numerical contact at approximately −0.0001°); at the modelled glass centre it is only about **+0.076°**. The original Astra certificate’s −7.27° bound is deliberately more conservative and must not be described as 7° of visible image obstruction. Astra’s tight variant also deserves care: its original extra margin is only **0.86°** on the fable car, versus 8.30/8.02° on the other two. Real optical origin, FOV and installation tolerance must be measured.

Fable fails the common conservative motion screen: front shock envelopes in all variants; fable-car tyres have bounds −0.04 mm rear-left and −1.94 mm front left/right. Its own 25° steering sweep cannot establish clearance at the common 35°. These are guessed envelopes, especially inflated shock boxes; perform a real full-lock/bump test or measured linkage simulation before declaring a physical clash.

All Astra flat-stock ray minima are about **2.40 mm**, and its support screen flags no parts. Fable’s six parts fit the bed, but five are flagged for bridges/overhangs in the supplied orientations. Default Fable areas above 55° are: CAGE **233.5 mm²**, NOSE **1284.0**, each bumper **72.0**, KEEPER_L **1273.2**, KEEPER_R **0**. The left keeper is supplied lip-down, suspending a broad web; its orientation or lip needs revision. Nose shoulder ledges and long window bridges need a slicer decision. An overhang flag is not a blanket claim that every bridge requires support.

Normal-ray screening finds local thin terminations: default cage minimum **0.055 mm**, nose flat-face minimum **0.333 mm** (all-face minimum about 0.102 mm); all-face 5th percentiles are **1.43 mm cage / 1.33 mm nose**. These include lips/notches and malformed nose faces, so they are **not uniform wall thicknesses**. The broad nominal 1.6 mm sides/2.0 mm roof still need a continuous ≥2.4 mm load-bearing frame. Strength and corner ligaments remain unvalidated.

The common mass model leaves about **82% / 64%** material in the default lower/upper bumper, rather than Fable’s blanket 45% factor. Four perimeters and four top/bottom layers make these small parts substantially solid. Exact settings, all part values, convergence and conditional nose proxies are in [mass_common.json](mass_common.json).

# FINDINGS

## Visual inspection and protection concepts

LOOKED at Fable’s default hero, mouth front, longitudinal section, top, rear, camera POV and expanded-POV renders, and both alternate heroes; also Astra’s hero, section and worst-contact views. Fable’s camera genuinely sits behind a close mouth frame; the broad central cage protects the Pi stack, with a lattice roof and a separate narrow camera nose. It is not lower-body armor. Its rear view exposes tail electronics/leads and its section shows battery/ESC regions below the shell. Astra’s much wider/taller grille surrounds more of those hazards but makes the large front opening and joint count unmistakable. No new render was made for this review.

| Hazard | Astra concept | Fable concept |
|---|---|---|
| Hard frontal wall | Wide sacrificial strips can contact first and spread a broad hit; many cleats and plate-clamp joints carry it. | Close mouth bars and nose give a shorter, more direct protective load path around the camera; narrow bars concentrate load into the nose and its tongue joint. |
| Front post/lip | Open aperture admits a post toward camera/ribbon/Pi before rear-shell contact; major demonstrated weakness. | Much better camera exclusion, but not complete after the common 3 mm allowance; thin/oblique objects and mouth tolerance remain problems. |
| Rear | Rear grille gives a barrier outside the LED/lead region and broad-wall clearance. | Cage rear wall protects stack rear connectors; remote LED, rear wiring and lower components remain outside that barrier. Tyres help for some full-wall contacts, not every projecting lip. |
| Side scrape | Larger skirts/interception area; wheel/bottom openings still admit some narrow objects, and tyre margin is small. | Tyre sidewalls intercept broad flat scrapes at their height, but a protruding lip above/between them reaches exposed wiring/lower regions. Ribbon currently intersects the shell. |
| Rollover | Broad roof and larger stand-off pass this finite roof set, but spliced thin lattice and high added mass are mechanical liabilities. | Compact roof/side cage and nose keep rigid upper components off a flat plane in the intended model; roof lattice bending, nose joint, exposed cables and the recorded oblique mouth-sphere case remain weaknesses. |

## Likely first damage — engineering judgment, not a test result

**Astra, hard front hit:** for a narrow object aligned with the open mouth, the lens/board mount or ribbon can be struck before the shell. For a broad wall, expect the sacrificial strip/cleat fastening, clamp slip, or the original plate/adapter/body-pin path to fail before assuming the whole cage stays rigid. The 52-screw/52-nut structure supplies many stress concentrations and assembly opportunities; the modeled 3 mm deflection is unproven.

**Fable, hard front hit:** the crush-slot bars should deform first if their material and orientation behave as intended. After their stroke is consumed, the front-wall insert bosses, thin nose rails or two-screw tongue connection are plausible first structural failures; the original plate/keeper/body-pin path may fail instead. A stiff nose cannot guarantee the camera upright remains unloaded once it buckles or rotates. No force–stroke curve justifies the source’s numerical energy-absorption story.

**Astra, rollover:** the local roof lattice, roof splice or its cleat/fastener interface is a plausible first break, followed by cage racking or plate-clamp rotation. The 173–177 g addition is high, and a large contact stand-off increases leverage on joints. Geometry has reserve; joint strength is untested.

**Fable, rollover:** expect local 2 mm roof lattice/skid rib bending or fracture, or nose/tongue peeling in a nose-first landing. Cable loops may be abraded or pinched before a board is touched. Its smaller structure and lower mass are advantages, but do not prove its assumed 1 mm hull deflection. Which member actually breaks first depends on print direction, material, clamp preload and impact energy, none measured here.

**Concrete Astra defects:** open frontal intrusion, remaining lower-side intrusion, mass well above target, 39 parts and 52 nuts, small FOV reserve on the low-camera variant, small conservative motion reserve, and untested loaded joints/plate attachment. SD extraction, practical port access with retained clamps, cooling and sub-minute service remain unverified.

**Concrete Fable defects:** empty delivered STLs/assembly STLs, nonmanifold nose, routed CSI and four leads intersecting the body, remote/lower wiring outside protection, optimistic cable deletion and omitted cable pass criteria, common motion-envelope failures, almost zero optical tolerance reserve, local thin features/unsupported print orientations, common mass above 120 g, and untested bumper/roof/joint strength.

# RECOMMENDATION

Adopt the **Fable upper-shell/nose architecture**, redraw it as valid solids with optical tolerance, continuous ≥2.4 mm loaded rails and replaceable tested bars. Add **Astra-inspired targeted lower side and rear guards**, plus a continuous supported ribbon/wire route. Keep the no-drill plate-edge mounting principle and simplify the release/fastener system. Drop the full Astra box, its many separate cleats/splices and the assumption that deleting cable points is dressing.

The concrete [merge specification](MERGE_SPEC.md) budgets **10 parts (10–12 contingency), roughly 150–165 g including the same hardware guess**, and details parameters, load paths and required measurements. This is a budget, not a CAD mass. It does not meet 120 g. A credible merged print was not feasible in a quick ~30-minute Blender pass because it requires new lower/rear attachments, a repaired/tolerance-aware nose and preserved cable routing. No speculative mesh is presented as a checked solution.

# LEFT

Measure camera entrance pupil/FOV/pose, plate and pin geometry, real cable routes and bend/strain limits, full steering/bump/droop, stack/connector dimensions, and actual hardware/print mass. Validate strength with controlled bumper/roof tests, then cooling, handling, live camera view, battery/SD/port access and timed removal. Resolve the nonmanifold nose before printing. A physical dressed-route validation and a merged-design rerun remain future work, explicitly allowed by the specification-only branch of the request.

The finite grid, conservative cable AABBs, added-bodywork-only contact, guessed suspension and conditional nose volume are the material limits of this review. The report does not turn any screen into a crash guarantee.

## Files

- [COMPARISON.csv](COMPARISON.csv), [comparison.json](comparison.json): common summary numbers.
- [PROTOCOL.md](PROTOCOL.md): algorithms, caveats, frame recovery and reproduction.
- [MERGE_SPEC.md](MERGE_SPEC.md): proposed parts, dimensions, mass budget and real-car measurements.
- [mass_common.json](mass_common.json), `mass_proxies/`: common process mass and reproducible closed-column nose volume proxies.
- [CLEARANCES.csv](CLEARANCES.csv), [IMPACT_FAMILIES.csv](IMPACT_FAMILIES.csv), [PRINT_AUDIT.csv](PRINT_AUDIT.csv): detailed common audits.
- `checks/`, `supplement/`, `trajectories/*_audited.csv`, [camera_audit.json](camera_audit.json): raw evidence and every sampled path.
- `recovered_fable/`, `geometry/`: review-only source recovery, not approved print parts.
- `common.py`, `run_checks.py`, `run_mass.py`, `finalize_mass.py`, `supplement.py`, `camera_audit.py`, `recover_fable.py`, `soft_names.py`, `make_report.py`, `validate_review.py`, `run_blender.sh`: reproducible offline tools.
- [LOG.md](LOG.md), [input_sha256.json](input_sha256.json), [integrity.json](integrity.json): step log and unchanged-source verification. Earlier diagnostic failures and abandoned repair probes remain in their named logs; they do not feed final results.
