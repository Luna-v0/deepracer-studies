# Common protocol and reproduction

This is a geometric cross-review, not a crash-strength certification. All dimensions are millimetres in the supplied vehicle frame. Model dimensions retain their original CAD/photo-fit/guess status; no real-car measurements were added.

## Inputs and recovery

Astra: `out_bodywork/analysis/bodywork_geometry.json`, the variant clamp geometry, print-oriented STLs and evaluated source meshes in `evidence_*.npz`. Fable: all 18 delivered part STLs and all three assembly STLs are empty binary headers. Read-only `BODYWORK_B_mm` meshes in the saved Blender files therefore supply the intended geometry. We explicitly apply each model's deck transform and plate-top origin, following Fable's builder. Saved `*_on_car` objects have identity transforms in these files and must not be interpreted as metre-based vehicle coordinates. Recovered sizes match Fable's reported part dimensions. Recovery writes only under `review/`.

`input_sha256.json` captures source packages before review; `integrity.json` records final verification. The harness imports only definitions from the original scripts; it never invokes their writing entrypoints.

## Impactors

- Same Astra implementation of BVH contact/conservative advancement for both designs. Only added bodywork arrests an impactor; tyres, chassis, floor and other existing car parts are not credited. Thus this measures protection contributed by the bodywork, and intentionally penalizes Fable's uncovered lower/rear regions. It does **not** imply every flagged path reaches a component on the complete real car.
- 40 mm sphere and 15 mm diameter × 60 mm centreline capsule, in both transverse orientations. A capsule's overall end-to-end length is 75 mm. Centreline sampled every 3 mm; subtract 1.5 mm from capsule clearance.
- Front, rear, left, right, roof, front-left/right 45°, roof-left/right 45°. Transverse grid 18 mm, plus all protected-object centres and the nominal camera centre. Identical target coordinates and counts for each pair: 7431 / 6390 / 8202 for astra / fable / roll4 car variants. Different variants have different source extents, so counts differ between variants.
- Each path starts 30 mm plus radius ahead of that body's support plane. Contact search tolerance 0.02 mm; maximum inward search 650 mm. Test minimum keep-out clearance over the entire approach through first body contact **plus 3 mm**, equally for both designs. A path with no shell contact still tests intrusion; contact absence alone is not a failure.
- Keep-outs are conservative per-object AABBs from evaluated source meshes, including Pi, connectors, HAT, cooler, camera, ribbon, battery, ESC, servo and wiring. Boxes can fill space between bends in long wires. Required gap: 5 mm horizontal, 10 mm for roof-family directions. This sampled set is not exhaustive and contains no elasticity, speed, material or energy model.
- Broad walls: actual-vertex support planes over ±45° yaw families and roof roll, 0.5° angular steps with the original continuous interpolation bound; same 3 mm deflection. Full-wall support is appropriate here; no convex hull substitutes for finite-object sweeps.

The fresh Astra raw runs reproduce **760 / 517 / 774** failures exactly. `trajectories/*_audited.csv` is authoritative for final raw and dressed numbers. The earlier CSVs retain contact distances; their initial dressed classification was superseded by explicit source CURVE membership. `supplement/*.json` verifies raw failure counts are unchanged and adds fragile-only and camera-only counts. These subset failures use the same trajectory universe, not a new easier sweep.

## As modelled versus dressed

The as-modelled screen retains every protected object. The dressed sensitivity applies Fable's 11 mm inboard/rearward/below-roof filter to the **same** 22 flexible wire curves and CSI ribbon for both designs, then builds AABBs of the retained surface samples. Rigid connectors, jumper housings and tail LED remain. All original trajectories remain, even where a wire is entirely removed by the filter.

This is an optimistic *point-deletion scenario*, not a geometrically dressed harness. It can delete entire battery leads, break continuity and discard fixed endpoints. A real dressed route was not supplied and has not been invented. `dressed_filter_audit` records all deletions. A real route must preserve endpoints, cable lengths, bend radius, retention and clearance from moving parts before its pass counts can be used as an installation claim.

Fable's saved 64 cases are **direction/impactor families**, each summarizing grids, not 64 individual rays. Their algorithm differs: sampled whole-car contact clouds, infinite-cylinder edges, surface-point fragile distances, 1 mm hull/5 mm bumper assumptions, and cable distances excluded from pass decisions. We inspected its recorded counts and implementation; we did not describe them as a fresh rerun of that original algorithm. Our independent tests run the common Astra trajectories instead.

## Clearance, view and motion

Static clearance: original Astra subdivided source-surface samples at maximum 2 mm edge, 1.1547 mm coverage bound, triangle intersections and the original signed nearest-face check. Report conservative lower bounds and separately list actual triangle intersections. A zero bound is not itself proof of collision.

FOV: rectangular 120° × 80° plus 5° per half-angle. The original sample-coverage certificate uses the nominal model parameter origin, identically for both designs. It is supplemented by exact triangle/frustum clipping at that origin and at the modelled lens-glass centre and Fable's barrel-front apex. Those origins differ by about 1 mm along the optical axis. Negative conservative angular bounds alone do not prove an image obstruction. Fable's actual 120×80 view remains clear; its nominal-origin 5° margin does not. At its chosen barrel-front origin the mouth sits essentially exactly on the 5° boundary. Physical entrance-pupil location, lens/FOV and assembly tolerances remain unmeasured.

Motion: ±35° front steering (5° steps), +12/−8 mm suspension (2 mm steps), 27 mm worst-case tyre width, 3 mm lateral allowance and original sampling bounds. Arms/shocks use inflated AABBs, not measured linkage kinematics. Fable's own 25° and +15/−10 assumptions are different. A failed conservative envelope requires a physical/kinematic check; it is not automatically an actual tyre collision.

Ground numbers are lowest added-bodywork points, not a remeasurement of chassis ground clearance.

## Common mass and print audit

Both: PETG 1.27 g/cm³; 0.4 mm line width; four perimeters; 0.2 mm layers; four top and bottom layers; 20% infill **only in the residual core**; exactly 11.44 g hardware added. No arbitrary whole-part 20% multiplier. The original Astra print-oriented occupancy/XY erosion/Z skin estimator runs at 0.2 and 0.4 mm grids. Uncertainty is at least ±5% of printed mass, or grid disagreement if larger; hardware uncertainty is additional. Supports, brim and purge are excluded.

Astra meshes close after excluding collapsed zero-area export triangles. Five Fable parts also close. Its NOSE has substantive nonmanifold faces (and roll4 boundary edges); its signed volume changes with translation, so it cannot supply a valid exact solid-volume mass. Final Fable totals use exact summed volumes of **closed, non-overlapping voxel-column meshes** reconstructed from the nose's print-orientation ray occupancy, retaining the same union perimeter/skin/core calculation. Both grids and the reconstructible closed-column NPZ files are supplied. This is a conditional estimate of the intended nose, not repair of the delivered nose or a watertight print approval. The discrepancy between grids is reported, but does not bound every possible interpretation of malformed surfaces.

Print screening: per-part 180 mm bounds, topology, original flat-face thickness rays and >55° unsupported-face screen, plus all-face ray percentiles and thin-region area. Short rays at hole lips and taper terminations are not interpreted as the thickness of an entire wall. Overhang flags include bridges; they require slicer inspection. Fable's nominal 1.6 mm sides and 2.0 mm roof also require a deliberate 2.4 mm load-bearing frame; geometric thickness does not establish strength.

## Reproduce (CPU, offline, review-only writes)

Run from the workspace root:

```sh
bash review/run_blender.sh review/soft_names.py
bash review/run_blender.sh review/recover_fable.py
bash review/run_blender.sh review/run_checks.py -- astra fable
bash review/run_blender.sh review/run_mass.py -- fable astra
bash review/run_blender.sh review/finalize_mass.py
bash review/run_blender.sh review/supplement.py
bash review/run_blender.sh review/camera_audit.py
python -B review/make_report.py
python -B review/validate_review.py
```

Completed cases and mass-part hashes are cached. Remove only the corresponding review output/cache if deliberately rerunning after a changed input. `review/run_blender.sh` is a review-local copy of the supplied launcher, with runtime redirected under review and CPU forced. No source package or source model is changed.
