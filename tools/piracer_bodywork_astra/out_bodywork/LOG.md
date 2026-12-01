# Astra bodywork work log

All dimensional/design numbers in this package carry provenance: measured = supplied caliper evidence; CAD = computed geometry or nominal CAD; photo_fit = source model fit; estimate = engineering choice/calculation; guess = unmeasured hardware/motion. Algorithmic indices and file-format versions are not dimensions. No new physical measurements have been taken.

## Step A — brief and evidence
Read BRIEF.md completely before other workspace files. Read model/README.md, supplied camera/Pi documentation, adapter notes, model parameters and build transforms. Independent work: no other designer's workspace read, no network, no credentials, no model edits.

Found: supplied docs do not give angular FOV. Use the brief fallback (estimate: horizontal 120 deg, vertical 80 deg, additional 5 deg per half-angle). Existing lower-deck model has cable/solid and bend failures; rolled model has a pigtail/standoff clash. These must remain visible as inherited failures.

Working concept: removable FDM exoskin/cassette, smooth sacrificial contact strips, protected Pi roof and side skirts, open camera aperture. A narrow impactor aligned with the unobstructed optical axis is intrinsically difficult to exclude with opaque FDM material. Test this explicitly, do not claim full protection from a convex envelope alone.

## Step B — evaluated source geometry
Extracted the evaluated meshes (CAD) for astra, fable, and roll4 into analysis/evidence_*.npz and object inventories. Included Pi/HAT/cooler, camera/FFC, wiring, battery, ESC and servo, plus wheel/suspension meshes. Source files remain read-only. Keep-outs retain per-object identity; wiring AABBs are deliberately conservative in impact sweeps.

## Step C — first manufactured geometry and failures
Built segmented grilles, captive-nut corner cleats, lap splices and adapter jaws. Initial CAD solid PETG + guessed nylon hardware mass: 229.7 g (estimate), above 120 g target (estimate). Checked the actual triangulated parts, not merely their convex hull. First CAD sweep showed front aperture failures and passed broad support-plane walls; camera FOV failed the fable pose. Actual meshes found a ribbon/front-clamp intersection, a lower-jaw/steering-link intersection in fable, and a rear cleat in the bumped tyre envelope.

## Step D — corrective geometry
Moved the rear wall and cleats behind the rear tyre sweep; moved the nose rearward to clear the lower corners of the rectangular camera frustum. Raised the forward clamp bridge above the ribbon, moved its riser inward, and moved captive jaw nuts above the adapter to clear the low steering link. Reduced unnecessary full-height arch ribs and increased grille pitch (all main loaded stock remains CAD 2.4 mm). Revised solid mass is still over target: do not hide this with an unrealistic infill discount.

## Step E — first visual inspection
LOOKED at renders/hero.png. The shape and wheel openings are visible, but the lighting is overexposed and hides the PETG colours and small details. Will reduce exposure/light power and inspect every final required image. The front aperture visually confirms the narrow-impactor limitation; add a secondary rearward baffle to reduce exposure of the Pi behind the camera.

## Step F — final mechanical layout before resumed review
Replaced the earlier adapter-end jaws with asymmetric side-edge clamps on the existing PiMount plate. Earlier adapter/bridge notes describe abandoned iterations, not the final assembly. Clamp stations x = [44, 44, 76, 114] mm (estimate), left/right/right/right; the model-derived ribbon and wheel envelopes dictated these locations. Fixed detached grille islands, captive-nut openings, print transforms and reflected STL winding. Actual source/body intersection audit passed in all supplied variants. Loaded plate capacity, screw preload and clamp retention remain unverified.

The proposed secondary front baffle in Step E was **rejected, not built**: it would not protect the lens along its optical axis, risks the source ribbon/forward bracket and adds to an already overweight assembly. Front/angled finite-object exclusion remains failed. Open wheel cut-outs also leave lower side components vulnerable.

## Step G — resumed render review
Read the same brief completely again and retained the independent/offline/workspace-only scope. Re-rendered and LOOKED at hero, exploded, true longitudinal section and worst-sweep images. Corrected overexposure using weaker lights and exposure; teal panels, orange replaceable strips and graphite joints are now readable. The true cut shows the Pi/HAT/cooler, standoffs and camera bracket. The initial failure view showed only closest keep-out approach, not shell contact; added a second amber wire sphere at the recorded first-shell-contact position and a path witness. Magenta marks the prior keep-out entry. These are CAD witnesses, not a crash simulation.

## Step H — process-aware mass
Implemented estimate_print_mass.py using the actual print-oriented STL. Process assumptions (estimate): nozzle/line width 0.4 mm, layer 0.2 mm, four perimeters, four top and bottom layers, core infill 20%; PETG density 1.27 g/cm3 and PLA 1.24 g/cm3. XY perimeter and Z skin erosion of a ray-cast voxel occupancy leaves only the core eligible for infill. Normalize the resulting fraction to exact CAD volume; compare voxel steps 0.2 / 0.4 mm (estimate). The grids agree within approximately 0.4 g (estimate); allow at least ±5% printed-material uncertainty (estimate), plus uncertain hardware mass. Preliminary PETG totals around 173–176 g (estimate) still fail the 120 g target (estimate); final figures are regenerated after the clamp correction. No 80% mass discount applied to thin ribs.

## Step I — removal and access audit
Added actual source-mesh straight-lift checks and per-port obstructing-clamp identities. The first lift test caught nominal coplanar clamp/panel contact, including at the initial pose. Added a 0.2 mm nominal panel-to-clamp slip gap (estimate), consistent with the fit allowance; shell bolts take up this gap when tightened. Rechecking all meshes, motion, ports, wall/finite sweeps, mass and print screens after the change. Some ports need removal of additional jaw screw(s) using the same hex key. SD socket is absent from the source model: no SD access pass can be claimed. Shell release uses four thumb screws (CAD count); actual under-60-second removal (estimate requirement) remains unverified even if the lift screen passes.

## Step J — removal audit exposed an internal joint clash
After opening the nominal clamp/panel gap, the lift audit isolated a real clash between the forward-right upper clamp and the lower side splice. Source-to-body checks could not detect a body-to-body clash. Moved the lower side splice station from z 86 mm to z 114 mm (estimate), above the clamp attachment, retaining the upper splice at z 146 mm (estimate). This preserves the wheel opening and keeps both splice bolts in supported panel stock. Rebuild and rerun all affected checks; the removal screen includes the retained clamps and therefore checks this interface directly.

## Step K — final thickness correction
The normal-ray audit reported 2.38 mm minimum (CAD), slightly below the nominal 2.4 mm loaded wall (CAD). Cause: the nut-pocket Boolean cutter's 0.04 mm exit overtravel (estimate algorithm choice) was centred through the boss and shaved the bearing floor. Shifted the overtravel toward the open mouth for cleats and splices, preserving the full bearing wall. Added a separate loaded-stock ray pass instead of conflating it with the 1.6 mm general-wall check (estimate requirement). Rebuild/check/render pipeline repeated after this real geometry change. Chamfered corners remain intentionally bevelled; this is a flat-stock screen, not an all-feature strength certificate.

## Step L — final geometric and visual review
The complete rebuild finished successfully. All supplied variants pass static source/body noninterference, broad-wall clearance, assumed steering/suspension motion, bed fit, closed single-component print meshes, general and loaded flat-stock thickness, support screen, and the sampled shell-lift path. Flat-stock ray minimum is 2.40 mm (CAD, rounded). Finite-object intrusion and mass target still fail, as recorded, and SD/time/load/thermal/handling verification remains open.

Refined the FOV coverage bound: normalized rectangular-frustum halfspaces, including the back plane, now test the entire surface-sample coverage ball. Horizontal and vertical image-angle margins use their own projected-plane error bounds. The completed independent run in fov_preview.log was integrated into checks.json and the main verifier now uses the same corrected function. All variants and lens-height endpoints still pass; the tightest extra endpoint angular margin is 0.78 degrees (CAD). These are margins beyond the assumed FOV plus its 5-degree allowance (estimate), not a measured camera calibration.

LOOKED AGAIN at every final regenerated image: hero, exploded, section and worst_contact. Accepted the readable colour/exposure and complete framing. Section exposes the stock standoffs and camera bracket. Failure view now visibly distinguishes the magenta keep-out approach from the amber wire sphere touching the rear shell, connected by the yellow path through the front. The apparent openings in the explanatory cutaway are identified in README; actual sweep uses the full shell. No further visible artefact required a geometry correction.

README now includes the concept/rejections, hazard load paths, assumptions and parametric defaults, failure limits, BOM, print/assembly/service instructions and first-print checklist. CHECKS.md / PRINT.md / CLEARANCES.csv are generated directly from current JSON. Final PETG totals with realistic perimeters/skins/core infill: astra 173.47 g, fable 176.58 g, roll4 173.92 g (estimate, including 11.44 g guessed hardware). Solid figures: 180.32 / 183.42 / 180.64 g (estimate). Finite sweep failures: 760 / 7431, 517 / 6390, 774 / 8202 trajectories (CAD counts). Physical confirmation is explicitly not claimed.

## Step M — delivery integrity
Final artifact checks passed: all required images/exports exist; README links resolve; scripts parse; recorded artifact hashes match; source-model hashes match the saved source manifest. Confirmed 39 default print STLs and 8 replacement jaw STLs per variant (CAD counts), 223 protected source objects per variant (CAD count), balanced screw/nut BOM, loaded-stock and support screens, and explicit retained FAIL/UNKNOWN results. Reports contain no pending placeholders. All task writes stayed in out_bodywork; no other designer folder, network or credential source was accessed.
