# DONE

**Lifeboat is a reviewable FDM prototype, not a design that passes the full protection brief.** The geometry, print files, model-derived keep-outs, scripts, renders and reports are complete. Narrow-object intrusion and the added-mass target fail. SD access, timed removal, crash strength, thermal performance and handling remain unverified. These failures are preserved in `checks.json`.

Provenance is explicit: **measured** means supplied caliper evidence; **CAD** means nominal/computed geometry or a count from it; **photo_fit** means the disputed source fit; **estimate** means a process/design assumption or calculation using one; **guess** means an unmeasured mechanism/hardware assumption. No new physical measurements were made. All distances use millimetres in the source rear-axle/ground frame: forward x, left y, up z. STL is in millimetres; Blender and GLB are in metres. Labels such as M3, USB-C and variant names identify interfaces, not new measurements.

The concept in five lines:

- A detachable, perforated PETG enclosure gives broad walls and the ground a contact surface outside the electronics.
- Segmented side/roof/tail grilles preserve airflow; separately replaceable orange nose strips take the first broad frontal contact.
- Asymmetric jaws grip the existing PiMount plate edges; shell release leaves the jaws on the car, with no drilling or new metal.
- An open camera aperture preserves the assumed field of view, but admits narrow frontal objects: this is an explicit failure.
- Rejected alternatives: a solid hood adds weight/heat retention; a bare hoop misses side scrapes; an opaque lens grille blocks the view; an FDM optical window has unverified clarity/reflections.

![Assembled prototype](renders/hero.png)

# CHANGED

The resumed review added a perimeter/skin/infill mass calculation, individual obstructing-clamp reports for ports, a straight-lift removal screen, and a complete manufacturing audit for every supplied clamp variant. Earlier adapter-end jaws were replaced by side-edge PiMount plate clamps. The final clamp stations are x = **[44, 44, 76, 114] mm (estimate)**, respectively left/right/right/right, avoiding the source ribbon and wheel envelopes.

The removal screen exposed a clamp/splice clash that source-to-body checks cannot catch. The lower side splice moved to **z 114 mm (estimate)**, above the clamp, while the upper remains at **z 146 mm (estimate)**. A **0.2 mm slip gap (estimate)** now separates shell and clamp attachment faces before tightening. Both changes are in the exported meshes. No source model was modified.

All required renders were inspected visually. Overexposure was corrected; the section is a real longitudinal mesh cut. In the failure render, the magenta sphere marks closest keep-out approach, the amber wire sphere marks the later first contact with the rear grille, and the yellow line shows the path through the open front. The near side and roof are hidden only in that explanatory view; the sweep used complete bodywork. New purchased fasteners are specified in the BOM but not modelled in the pictures or collision tests.

![Exploded assembly](renders/exploded.png)
![Longitudinal section through electronics and camera](renders/section.png)
![Failed frontal trajectory and later shell contact](renders/worst_contact.png)

# VERIFIED

These are geometric screens of the supplied models, not physical crash tests. [CHECKS.md](CHECKS.md) gives the short result tables and every impactor/direction row. [CLEARANCES.csv](CLEARANCES.csv) and [checks.json](checks.json) retain each individual protected mesh, including individual leads; the table below reports the minimum within each group.

<!-- AUTO_SUMMARY_START -->
| CAD screen / result | astra | fable | roll4 |
| --- | --- | --- | --- |
| Static protected-object noninterference | PASS | PASS | PASS |
| Broad-wall sweep | PASS | PASS | PASS |
| Finite-impactor failed / tested paths (CAD) | 760 / 7431 — FAIL | 517 / 6390 — FAIL | 774 / 8202 — FAIL |
| FOV minimum extra angular margin (CAD degrees) | 8.30 | 0.86 | 8.02 |
| Wheel/suspension conservative minimum (CAD mm; guessed motion) | 2.13 | 2.09 | 2.13 |
| Bodywork lowest point (CAD mm) | 30.00 | 30.00 | 30.00 |
| Bed fit / closed print meshes | PASS | PASS | PASS |
| Sampled shell lift (CAD; timing UNKNOWN) | PASS | PASS | PASS |
| SD-card extraction | UNKNOWN | UNKNOWN | UNKNOWN |
| Mass target | FAIL | FAIL | FAIL |

| Protected group — minimum shell gap (CAD mm) | astra | fable | roll4 |
| --- | --- | --- | --- |
| Pi | 9.29 | 9.33 | 8.72 |
| Pi_connectors | 8.90 | 8.96 | 8.42 |
| HAT | 18.99 | 13.93 | 19.20 |
| cooler | 41.69 | 37.73 | 42.32 |
| camera | 18.18 | 32.53 | 17.79 |
| ribbon | 15.11 | 15.15 | 16.13 |
| battery | 26.85 | 11.54 | 29.55 |
| ESC | 43.15 | 43.15 | 43.15 |
| servo | 27.78 | 11.38 | 24.85 |
| wiring | 8.63 | 4.96 | 9.01 |

| Variant | PETG, perimeters/20% core, total g (estimate) | PLA, same process, total g (estimate) | PETG, 100% solid, total g (estimate) | Solid printed centroid x/y/z mm (CAD) |
| --- | --- | --- | --- | --- |
| astra | 173.47 ± 8.10 | 169.64 | 180.32 | 92.16 / -2.75 / 123.17 |
| fable | 176.58 ± 8.26 | 172.68 | 183.42 | 91.74 / -3.27 / 121.53 |
| roll4 | 173.92 ± 8.12 | 170.08 | 180.64 | 92.17 / -3.01 / 123.00 |

All static clearances above are conservative CAD lower bounds to the **bodywork**, not distances to a contacting impactor. Individual objects and worst-object names are retained in the CSV/JSON. The source dimensions remain nominal CAD/photo_fit.

The smallest sampled flat-stock normal-ray thickness is **2.40 mm (CAD)** against the **1.6 mm minimum (estimate requirement)**; loaded stock is **2.4 mm nominal (CAD)**, with chamfered edges. This does not establish loaded-joint strength. Roof projected free area is **36083 mm² / 74.26% (CAD)**. Cooler gap is in the table; airflow/temperature is unmeasured. All default and alternate clamp overhang screens pass, excluding numerical sliver facets below **0.0001 mm² (estimate algorithm threshold)**; slicing still needs inspection.

The lens-height endpoint screen's smallest extra angular margin is **0.78 degrees (CAD)** beyond the assumed frustum and its margin. Source-pose tyre sweeps use **27 mm width (photo_fit upper bound)**. The lift screen tests **81 poses (CAD count)** over **0–160 mm translation at 2 mm intervals (estimate sampling)**, with no surface intersections; intervals, hands and added fastener heads are not certified.

All mass totals include **11.44 g nylon hardware (guess)**. Printed-material uncertainty is **±5% (estimate)** or the larger grid discrepancy; hardware uncertainty is additional. The largest voxel-grid disagreement is **0.31 g (estimate)**. These estimates exclude brim/support/purge. The **120 g target (estimate)** fails in every variant. Centroids describe printed bodywork only; the total car CG and handling have not been measured.

<!-- AUTO_SUMMARY_END -->

The static clearance calculation subdivides evaluated protected surfaces and subtracts its coverage error before reporting a lower bound. Finite impactors use actual printed triangle surfaces for contact and model-object AABBs for keep-outs; AABBs are conservative and may overstate collisions around bent wires. A negative clearance means an impactor entered a keep-out, not a simulated material penetration. Flat-wall checks use support planes over the actual vertices and an angular interpolation bound. They do not substitute a solid convex hull for the finite-impactor test.

The finite sweep uses a **40 mm sphere (estimate)** and a **15 mm diameter, 60 mm long capsule (estimate)** representing a wall lip in either transverse orientation. It covers front, rear, left, right, roof and diagonal approaches, with **18 mm trajectory spacing (estimate)** plus protected-object and camera-centre paths. Contact is found by conservative advancement; clearance is checked over the whole inward path through contact plus **3 mm deflection allowance (estimate)**. Capsule centreline spacing is **3 mm (estimate)** and its **1.5 mm sampling bound (CAD)** is subtracted. This sampled set is not a proof against every possible trajectory or edge length.

The wall orientations cover **±45 degrees (estimate)** about each principal horizontal direction and roof roll, with **0.5 degree sampling (estimate)** and a continuous angular bound. Required remaining impactor clearances are **5 mm front/side and 10 mm roof (estimate)**. Strength or stiffness sufficient to stay inside the assumed deflection is not verified.

The FOV screen uses a rectangular perspective frustum, not a circular cone that misses image corners: **120 × 80 degrees plus 5 degrees per half-angle (estimate)**. The offline camera documentation supplied no angular value. Bodywork clearance passes at the supplied poses and lens-height endpoints. There is no window or reflective glazing.

# LEFT

- **Narrow frontal/angled impacts fail.** A post can pass the camera opening and reach the camera/ribbon/electronics before touching the shell. A rearward baffle was considered and rejected: it cannot protect the lens along the optical axis, adds mass, and conflicts with the existing forward bracket/ribbon corridor. The roof/rear finite-object results must not be generalized to the open front.
- **Lower side intrusion also fails** for some paths through wheel/bottom openings. Broad-wall side clearance passes, but the full side-scrape requirement includes projecting lips and is not met.
- **Mass fails with realistic printing as well as solid printing.** Thin ribs are nearly solid with the specified perimeters. A large infill discount would be misleading. Reaching the target requires a different/lighter structure or changed camera layout, with a new verification cycle; simply thinning loaded stock below the brief is not an accepted fix.
- **SD access is unknown.** There is no SD socket/card extraction geometry in the source model. The safe service default is shell removal, with any obstructing jaw removed using the same hex key; the stock plate may still obstruct the card. No slot location, extraction stroke or access pass has been invented.
- **Removal time is unknown.** Withdraw the shell's **four thumb screws (CAD count)**, then lift the shell. The geometric screen passes the sampled straight lift; handling the shell and loose/open-top captive nuts still needs a timed physical trial against **60 seconds (estimate requirement)**. Tool-free shell release does not imply tool-free access to every port.
- **Some retained clamps obstruct plug or battery corridors.** The per-port table identifies the jaw station(s) to remove with the same hex key. The second service mode passes only the *added-bodywork* corridor check after these jaws are removed. Actual plug backshells, fingers, battery retention and original-car obstructions are not validated by it.
- **Strength, energy absorption and handling are not established.** No speed, collision energy, filament properties, print calibration or measured car mass/CG was supplied. The printed-body centroid is high. Asymmetric plate clamps introduce bending/torsion into the original plate, adapter and body pins; their load capacity, friction and fastener preload are unknown. A geometric rest-on-roof/side pass does not prove survival under impact.
- **Existing source failures remain.** The fable source reports **17 of 23 cable-clearance failures and 10 bend failures (CAD source counts)**, and a **251.8 mm ribbon against 250 mm nominal length (CAD source result)**. The roll4 source has a pigtail/standoff clearance failure. These were not caused or repaired by the bodywork. Full independent combinations of plate height, lens position, deck roll and rerouted cables remain unverified; fitting endpoint models does not establish that entire space.

# DECISIONS

## Hazard-by-hazard argument

| Hazard | Intended contact/load path | Result and limit |
|---|---|---|
| Head-on broad wall | Nose strips/side front edges → grilles and cleats → shell mounts → existing plate/adapter/pins | Geometric wall clearance passes. Replaceable strips may flex or fracture; deflection and joint strength are unverified. |
| Angled broad wall | Outer corner shares load across nose, roof and side panels | Wall sweep passes; a narrow diagonal object can pass the opening and fails. |
| Cone/post or projecting lip | Small grille openings usually intercept the defined probes away from the camera/wheel openings | Front, diagonal and some lower-side paths fail. An open optical axis cannot exclude an opaque object on that axis using opaque FDM material. |
| Side wall scrape | Flat side borders/ribs hold a plane off the Pi, ribbon and connectors | Broad-plane clearance passes. Tyres and cut-outs remain exposed; narrow lip intrusion fails. |
| Rear impact | Tail grille and rear cleats transfer load into side/roof shell | Defined finite and broad-wall rear checks pass geometrically; LED/wires remain inside the tested envelope. |
| Roof/side rollover | Roof/side grilles and corners create stand-off from the ground | Roof and roof-diagonal probes pass; roof/side support-plane clearance passes under the assumed allowance. Joints, plate clamps and buckling are untested. |
| Cooling and debris | Open grilles allow air; no closed bonnet or lens window | Geometric vent area only. Not sealed against grit, water or debris smaller than apertures; operating temperature unmeasured. |

Energy can go into panel/rib bending, abrasion, joint slip and sacrificial-strip fracture. No crush stroke, force curve or absorbed-energy value is claimed. The lower orange bumper is a possible TPU experiment, but none of the reported deflection or impact assumptions is validated for TPU. Keep roof, jaws, cleats and splices rigid in the baseline build. PLA is an alternative material estimate, not a demonstrated impact-equivalent substitute for PETG.

## Assumptions and adjustment points

| Input / parameter | Default and provenance | Consequence / fit action |
|---|---|---|
| `FIT_PLATE_TOP_Z`, `PLATE_TOP_RANGE` | Source pose by default; disputed **55–80 mm (photo_fit)** | Optional override adjusts clamp heights only. Does not move or reroute the source car. Measure plate top and choose/rebuild jaws; full independent range not verified. |
| `FIT_DECK_ROLL_DEG` | Source roll; roll4 is **4 degrees (photo_fit scenario)** | Adjust jaw slope after measuring; recheck all source and cable clearances. |
| `LENS_HEIGHT_RANGE` | **111–136 mm (photo_fit)** | FOV endpoint screen. Changing actual camera placement also requires a new camera/FFC fit. |
| `TYRE_WIDTH_RANGE` | **17–27 mm (photo_fit)** | Motion screen uses the larger width. Measure sidewall/spikes; enlarge openings and rerun if needed. |
| `STEERING_LOCK`, `SUSPENSION_BUMP`, `SUSPENSION_DROOP` | **±35 degrees, +12/−8 mm (guess)** | Measure real swept motion. They are not measured steering geometry or linkage kinematics. |
| `MOTION_XY_ALLOWANCE` | **3 mm (guess)** | Accounts for unmodelled lateral motion, in addition to sample bounds; replace with measured envelopes. |
| `SLIP_ALLOWANCE`, `M3_CLEARANCE_DIAMETER` | **+0.2 mm (estimate)**; **3.4 mm bore (CAD)** | Calibrate coupons; inspect purchased nylon hardware. Jaws also have nominal slip above/below the existing plate. |
| `M3_NYLON_NUT_AF`, `M3_NYLON_NUT_THICKNESS` | **5.5 mm across flats, 2.4 mm thickness (CAD nominal)** | Confirm actual polymer nuts, including molding flash and tool/head access. |
| `CONTACT_DEFLECTION_ALLOWANCE` | **3 mm (estimate)** | Kinematic reserve only. Needs load testing; changing it changes impact clearance results. |
| `SIDE_CENTRE_Y`, `ROOF_CENTRE_Z` | **82 mm, 168 mm (estimate)** | Governs width/roof protection; widening raises mass and may affect handling. |
| `SIDE_JOINT_Z`, `CLAMP_GLOBAL_X` | Tagged in `parameters.json` | Keep lower splice above mounts; rerun removal and body-to-source checks after changing stations. |
| `REAR_X`, `FRONT_X`, arch constants | Tagged in `parameters.json` | Nose/FOV and wheels are coupled; do not move walls or arches without repeating both screens. |
| Densities / process / hardware mass | Tagged in `mass_print_estimate.json`; hardware **11.44 g (guess)** | Weigh actual parts and hardware. Reported centroid excludes hardware and the original car. |

Every primary design input is in `parameters.json` and the named `par(...)` table in `build_bodywork.py`. Numerical mesh algorithms and drawing placements are not physical measurements. Overrides are a JSON mapping from parameter name to value; use `--parameters out_bodywork/fit_overrides.json`. Source dimensions remain untouched.

## BOM and printing

<!-- AUTO_BOM_START -->
| Item | Installed count (CAD) |
| --- | --- |
| Perforated/solid panels | 9 |
| Corner cleats | 16 |
| Lap splices | 6 |
| Upper/lower clamp pieces | 4 + 4 |
| Printed parts total | 39 |
| M3 × 10 mm nylon socket screws (CAD nominal) | 44 |
| M3 × 12 mm nylon thumb screws (CAD nominal) | 4 |
| M3 × 16 mm nylon socket screws (CAD nominal) | 4 |
| M3 nylon hex nuts | 52 |
<!-- AUTO_BOM_END -->

Use purchased **nylon** M3 screws and nuts: no new metal fasteners or heat-set inserts. Original car fasteners stay unchanged. Verify head diameter, nut size, thread engagement and tip protrusion before installing; only nominal bores and nut pockets are modelled. A single matching hex key services the socket screws. The thumb screws release the shell. Open-top captive-nut pockets require care during removal so nuts are not lost.

The supplied STL files already lie on the bed in the intended orientation. [PRINT.md](PRINT.md) lists **every part's CAD size**, solid and process-aware grams estimates, orientation and estimated time, including the alternate jaws. Print only one complete jaw set. Top-level STL contains the default astra assembly; `stl/mounts_fable/` and `stl/mounts_roll4/` replace its jaws. `stl/mounts_astra/` duplicates the default jaws for convenience.

Baseline process (estimate): PETG, **0.4 mm nozzle/line width**, **0.2 mm layers**, **four perimeters**, **four top and four bottom layers**, **20% core infill**. Structural stock is **2.4 mm nominal (CAD)** with **0.2 mm first-layer chamfers (CAD)**; minimum flat-face ray thickness and the edge/overhang limitations are reported separately. Open grille apertures are geometry, not slicer infill. A **180 × 180 × 180 mm bed (estimate requirement)** fits every supplied part. A larger bed could merge the roof halves or side halves, but merged parts were not supplied or checked.

Print sequence:

- Print a jaw/cleat fit sample, check nut/bolt fit and plate slip, then print the remaining parts. Do not use an excessive tightening load to force a bad fit.
- Lay all panels with the broad face on the bed. The xz/yz/xy labels in `PRINT.md` describe their vehicle plane; the STL coordinates already apply the required rotation.
- Lay splices flat with nut bosses upward. Print cleats with the seam direction vertical and the L-profile on the bed. Print jaws on their yz silhouette, with their vehicle x direction vertical: jaw bending then primarily follows extrusions within the layers.
- Inspect the slicer's thin-wall paths, nut openings and teardrop holes. The triangle overhang screen allows only sub-extrusion bridges at hole apices/chamfers, not internal supports. Numeric zero-area slivers are excluded explicitly. A geometric support screen is not a slicer guarantee.
- Remove bed adhesion material, clear stringing from apertures and test each nut pocket. Keep roof, cleats, splices and clamps in rigid material. An optional TPU lower bumper needs separate fit, stiffness and deflection validation.

Initial assembly:

- Identify left/right and front/rear parts using `bodywork.blend` and the exploded view. Fit nuts into the cleats and splice bosses before covering them.
- Join the side halves and roof halves with the lap splices; attach roof, tail, lower nose and eyebrow through the corner cleats. Keep each panel square and check no fastener tip reaches inside a protected keep-out.
- Select the correct jaw set. Place upper/lower jaws around the existing PiMount plate edges at the documented stations, keeping every wire outside the grip. Tighten their M3 jaw screws lightly and evenly; no drilling, adhesive or PCB contact is intended.
- Lower the assembled shell over the car and align the removal pads. Insert the thumb screws into the upper-jaw captive nuts. Take up the nominal slip gap without distorting the panels or plate. There is no validated torque specification.
- Check full wheel travel, actual plugs, all cables and the camera image before powering the car. Existing battery retention and the source fable cable conflicts need separate resolution.

For maintenance: support the shell, withdraw its thumb screws fully and lift vertically. For a blocked connector, also remove the jaw station(s) named in `CHECKS.md`. Reinstall jaws at their recorded stations before driving. A battery-swap or SD-access claim requires the physical tests below.

## First-print fit-check checklist

- [ ] Caliper-check the supplied body-pin evidence: **4.0 mm diameter and 125.8 mm pitch (measured, supplied)**. Confirm the existing plate/adapter and original hardware are sound; this design uses plate edges, not new pin bores.
- [ ] Measure plate width, thickness, edge accessibility, top height, pitch and roll. Compare `CLAMP_GRIP_INNER_Y`, `CLAMP_WIDTH_X`, `FIT_PLATE_TOP_Z`, `FIT_DECK_ROLL_DEG` and `SLIP_ALLOWANCE`; verify jaws grip plate, never a wire or board.
- [ ] Measure lens position/height/pitch and actual image FOV. Photograph a clear edge-to-edge scene with bodywork installed. Adjust `FRONT_X`, `EYEBROW_BOTTOM_Z` or roof/side positions only with repeated FOV and impact checks; do not mask the intrusion failure by blocking the image.
- [ ] Measure maximum tyre width, actual steering lock and bump/droop. Move each wheel through the full range by hand, including asymmetric suspension poses. Compare motion/arch constants; allow for tyre deformation and loaded chassis movement.
- [ ] Inspect the entire ribbon, its fold/bend and every lead. Probe the reported minimum spaces physically; resolve inherited source clashes and ensure no wire can drift into a grille, jaw or wheel.
- [ ] With the shell off and specified jaws removed where needed, insert/remove the actual USB-C, micro-HDMI, USB and Ethernet plugs; reach GPIO, switch and battery connector. Complete a battery swap without pulling wires. Locate the actual SD socket, insert/eject a card, and check plate obstruction and finger/tool approach. Record failures; SD remains unknown until this succeeds.
- [ ] Check each screw length, head/tool clearance, nut retention and protruding tip. Confirm printed holes, bosses and jaw faces fit the purchased nylon hardware. Do not rely on the unmodelled screw-head clearance.
- [ ] Time shell removal and replacement with the car unpowered. Record whether the **60-second removal requirement (estimate)** is met, whether nuts stay captured and whether any splice/jaw rubs the lift path.
- [ ] Weigh the finished bodywork and hardware; compare the **120 g target (estimate)**. Measure whole-car CG/handling before and after. The CAD prototype already fails the mass target; printing it does not remove that failure.
- [ ] Measure Pi temperature under the user's actual workload and ambient conditions, with and without the shell. Geometric vent area alone does not establish sufficient cooling.
- [ ] On an unpowered car, verify roof/side stand-off with a flat surface and manually present the defined probe shapes. Expect the documented front/lower-side failures. Establish clamp retention and deflection with controlled loads before making any crash-survival claim; stop if the plate, jaw, nut pocket or layer bond moves or cracks.

## Files and reproduction

- `build_bodywork.py`, `parameters.json`: parametric geometry and provenance.
- `bodywork.blend`, `assembly.glb`: assembled default astra scene; GLB excludes studio.
- `stl/`: print-oriented parts and alternate jaw sets. `bodywork_assembled_mm.stl` is a checking assembly, not a single-bed print.
- `assembled_on_car_mm.stl`: car plus bodywork in the source frame; overlapping original-car components are not boolean-unioned.
- `checks.json`, `CHECKS.md`, `CLEARANCES.csv`: complete checks, short tables and individual source-object clearances.
- `mass.json`: solid default estimate. `mass_print_estimate.json`: realistic process/solid comparison for every variant, numerical method and uncertainty.
- `parts.json`, `PRINT.md`, `bom.json`, `printing_audit.json`: sizes, orientations, topology, thickness/overhang screens, masses and BOM.
- `assembly_audit.json`, `removal_audit.json`: source/body static intersections and sampled lift results.
- `renders/hero.png`, `exploded.png`, `section.png`, `worst_contact.png`, `worst_contact.json`: visually reviewed images and exact failure-witness data.
- `extract_evidence.py`, `verify_bodywork.py`, `audit_assembly.py`, `audit_removal.py`, `audit_printing.py`, `estimate_print_mass.py`, `render_review.py`, `write_tables.py`: independent executable checks/report stages.
- `analysis/`: evaluated per-object meshes/AABBs, actual body and variant-jaw meshes, panel data, source hashes and release hashes. `objects_*.json` are source inventories.
- `LOG.md`, `*_release.log`, `*_audit.log`, `mass_estimate.log`, `render_final_review.log`: work and execution evidence. Earlier diagnostic scripts/logs record superseded iterations.
- `run_blender.sh`, `rebuild.sh`: contained-runtime CPU runner and full rebuild. Runtime/cache files stay under `out_bodywork/runtime/`.

From the workspace root, run `out_bodywork/rebuild.sh`. It uses only the supplied models and local Blender/Python, writes only under this output folder and replaces generated outputs. The scripts flush after completed saves and explicitly exit to avoid this sandbox's audio-teardown hang. For a geometry-only alternate assembly use `out_bodywork/run_blender.sh out_bodywork/build_bodywork.py -- --variant fable` (or `roll4`); then regenerate all checks/renders with matching variant choices. `rebuild.sh` produces the default astra scene and all variant checks. Inspect regenerated renders again after any change.

# BLOCKED

No tooling, network, permissions or file-generation task remains blocked. **Full brief acceptance is blocked by the documented intrusion and mass failures, plus physical fit/load/thermal/timing evidence that an offline model cannot supply.** The outputs are suitable for review and a cautious fit prototype; they do not establish electronics survival in track crashes.
