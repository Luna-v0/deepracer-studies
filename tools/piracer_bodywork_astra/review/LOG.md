# Cross-review log

## 1. Scope and inspection
- Offline; source inputs read only within this workspace. All new outputs go under review/. No credentials, network, sudo, commits or pushes.
- Read BRIEF.md and both packages; no workspace AGENTS.md found.
- Astra harness uses added-bodywork triangle contact, finite capsules, full-path clearance, 3 mm deflection, conservative object AABBs. Fable uses whole-car sample clouds, infinite edge cylinders, 1/5 mm deflection, and deletes outboard cable/ribbon sample points for its dressed claim. These are not comparable pass counts.
- Plan: rerun Astra algorithms for both designs and all three car variants, pin common trajectories per variant, audit source and dressed assumptions separately, recompute print-process mass and inspect renders.
- The supplied root Blender launcher creates runtime/ outside the permitted output folder. A review-local copy redirects runtime and keeps CPU-only execution, with no source changes.

## 2. Visual and protocol review
- LOOKED at Fable hero, mouth, longitudinal section, top and rear renders; Astra hero, section and worst-contact renders. Fable protects the high stack/camera but does not enclose tub/low wiring. Astra has broad skirts and rear coverage but an unobstructed frontal intrusion route and many joints.
- Fable's saved 64-case results are 50/51/50 passes as modelled, 64/64 for filtered cables with original bars, and 63/64 for filtered cables with geometrically crushed bars. Its pass decision ignores cable_raw_mm. This is a substantive scope limitation beyond its point-deletion assumption.
- Started fresh common Astra geometry runs, preserving the original trajectory grid and testing all protected classes, with both original and identically filtered cable keep-outs. Full per-path CSVs are saved.

## 3. Export defect and recovery
- First mass run stopped on an empty STL. All six default review_fable/stl/*.stl are 84-byte binary headers with zero triangles. These are unusable print files, not zero-mass parts.
- Recovering geometry from the read-only saved Blender assemblies, reproducing Fable's stated print orientations, writing only review/recovered_fable/. The mass/printing audit will explicitly use recovered meshes; delivery integrity remains failed.

## 4. Resume after usage limit (2026-11-04)
- Completed Astra/astra run was saved: 760/7431 failures as modelled, reproducing the released result exactly. The interrupted Astra/fable run is being restarted; completed results are skipped.
- Geometry recovery initially assumed the saved *_on_car transforms were live. Frame inspection showed those objects have identity transforms and body-frame millimetre vertices in the saved .blend. This caused a scale sanity failure before any Fable result was accepted. Corrected recovery to BODYWORK_B_mm plus the explicit deck-to-vehicle transform from each source variant. Recovered part sizes now match the design's millimetre dimensions.
- All 18 Fable per-part STLs and the default assembled STL are empty. Recovery is an explicit alternative source for reviewing intended geometry, not verification of the delivered STLs. Nose triangulation contains degenerate/nonmanifold features under coordinate welding; investigating before calling its signed volume a closed-mesh volume.
- Both background jobs from the interrupted turn stopped. Restarted common checks and mass jobs with the corrected geometry. Earlier failure logs remain as diagnostic records.

## 5. Completed common raw checks and mass
- Fresh raw trajectory results: Astra 760/7431, 517/6390, 774/8202; Fable 4310/7431, 3615/6390, 4747/8202 (astra/fable/roll4 cars). All use the same added-bodywork-only contact protocol; existing car protection is intentionally not credited.
- Source-type audit identified 22 flexible wire CURVEs plus the CSI ribbon. Initial dressed metadata included some rigid wiring fittings and missed the battery leads. The final supplementary pass reuses recorded contact paths, corrects membership to these explicit curves, retains rigid endpoints/connectors, and writes authoritative *_audited.csv and supplement/*.json. Raw results are unchanged.
- Astra closed-mesh audit passes after excluding collapsed zero-area STL facets. Fable nose has substantive nonmanifold faces; trial normal cleanup/self-union did not repair it and was not adopted. Five other recovered Fable parts close.
- For common mass, replaced invalid nose signed volume with an explicitly documented closed voxel-column reconstruction (0.2/0.4 mm convergence); kept the same union perimeter/skin/infill algorithm. Saved reconstructible proxies. Final totals including 11.44 g hardware: Astra 173.470/176.576/173.917 g; Fable conditional estimates 131.383/127.890/130.727 g. Fable's ~120 g total does not survive the common assumptions. Malformed nose interpretation remains additional uncertainty.
- Static Fable collisions are real triangle overlaps with CSI ribbon, PWM0_ESC_lead_1 and all three PWM1 steering leads, in all variants. Motion screen flags shock envelopes in all variants and negative tyre clearance bounds in the fable car; these conservative bounds are not measured collisions.
- Wrote PROTOCOL.md and MERGE_SPEC.md. Chose a specification-only merge because manifold/optical/routing/attachment corrections cannot credibly be completed as a reviewable print within a quick 30-minute CAD pass. Proposed 10 parts (10–12 contingency), 150–165 g planning budget on the same hardware guess; no manufactured or checked merged geometry claimed.

## 6. Final supplementary results and visual checks
- Final dressed-filter failures (same source CURVE membership, same target paths): Astra 755/7431, 493/6390, 769/8202; Fable 2661/7431, 2031/6390, 3073/8202. This is an optimistic deletion sensitivity, not a measured or continuous dressed route.
- Camera-only failures on the same complete trajectory universe: Astra 390/250/405; Fable 5/3/5. Fable is materially better at the principal camera hazard even though its full protected-set counts are worse. The aggregate score must not hide that distinction.
- Exact nominal-origin FOV extra reserve: Astra +9.309/+1.638/+8.969 degrees; Fable −2.761/−2.771/−2.762. No nominal 120×80 view obstruction was found. Fable's chosen barrel-front origin is about 1 mm forward and sits effectively on the requested margin; lens-glass-centre extra reserve is only ~0.076 degrees. Original sample bounds and these different optical origins are separately reported.
- LOOKED at Fable's camera POV and expanded-margin POV plus fable/roll4 variant heroes. The POV images show a clear nominal scene, consistent with the analytic finding that the concern is margin/tolerance, not a large current image obstruction. No new render was generated.

## 7. Report and completion validation
- Wrote REPORT.md with DONE / VERIFIED / FINDINGS / RECOMMENDATION / LEFT, side-by-side common numbers, per-group clearance table, Fable 64-case audit, manufacturing/mass qualifications, hazard/load-path review, likely first damage and specification-only merge recommendation.
- Wrote COMPARISON.csv and comparison.json; CLEARANCES.csv has 1338 object rows, IMPACT_FAMILIES.csv 324 rows, PRINT_AUDIT.csv 135 part/variant rows. Per-path authoritative evidence is trajectories/*_audited.csv.
- Final validation passed: all 181 captured source-package files unchanged; identical paired trajectory-target hashes for all three car variants; raw Astra reproduction; six complete raw/dressed result pairs; mass consistency; 18 empty Fable print STLs and three empty assembly STLs confirmed; authored Python parses and report links resolve.
- Work completed without network, sudo, git commit/push, credential reads or source edits. All authored artifacts are under review/. No usage limit prevented completion on this resumed turn.
- Remaining work is explicit: real-car dimensions/routing, valid printable Fable nose, physical strength/thermal/service/handling tests, and construction/testing of the recommended merge. No physical validation or merged mesh was claimed.
