# Cross-review log (Fable reviews Astra's bodywork), 2026-11-03

Everything in this folder is written by Fable's review session. Astra's package is read only. mm, vehicle frame unless "B:".

## 0. Setup (done)
- Read both READMEs, CHECKS.md, both reports, Astra's build_bodywork.py export section, parameters.json, parts.json.
- Astra geometry source for my harness: `astra/out_bodywork/analysis/bodywork_geometry.json` (31 common parts: vertices in vehicle mm +
  triangles) + `analysis/mounts_variants.json` (the 8 jaws per car variant). Panels are fixed in the vehicle frame (same for all variants);
  only the jaws change per variant. Astra's envelope: x -52.4..244.4, |y| <= 83.2, z 30..169.2 (whole car inside, tyres inside the skirts).
- Looked at Astra's hero / section / worst_contact renders: full-car bar cage, front face open between the lower strip (z 30..49) and the
  eyebrow (z 154..167): ~105 mm tall x 160 mm wide opening straight onto the camera upright and the Pi stack.
- Plan: (1) wrapper `harness_on_astra.py` builds Astra's parts as Blender objects in my body frame B and calls my unchanged
  `bodywork_checks.run_all` (+ `renders`); names mapped to my six part names so the harness's deflection/material rules apply
  (bumper_lower + eyebrow -> BUMPER_* = Astra's declared sacrificial strips; jaws -> KEEPER_*; rear module -> CAGE; front module -> NOSE).
  (2) `mass_common.py` = Astra's voxel method (copied, same settings) on my STLs; Astra's own per-part numbers reused for its parts.
  (3) compare.py -> side_by_side.md. (4) merged variant if time allows.

## 1. Harness on Astra's geometry (done; `harness_on_astra.py`, logs/astra_*.log, astra_<variant>/checks.json)
- Three car variants ran (115-177 s each); the astra variant also rendered `astra_astra/renders/{hero_front34,sweep_worst_front,sweep_front_front}.png`.
  Looked at them: the hero shows the whole-car bar box with the open front; the sweep render shows the red 40 mm sphere resting ON the camera
  lens with nothing in front of it (the "eyebrow" strip is 30 mm above, the lower strip 70 mm below).
- Results (set dressed_bumpers_crushed, astra/fable/roll4): Astra 5 / 6 / 5 of 64 fail, all 40 mm spheres from the front family reaching the
  lens glass/barrel (eff 0.0: the sphere's first contact IS the camera) + in the fable set the 60-deg-from-above sphere through the open front
  at 5.35 mm from the ribbon. Fable 1 / 1 / 1 (the 60-deg sphere on the mouth, 8.6-8.9 vs 10).
  As modelled (cables where the model routes them): Astra 5 / 6 / 5 (its hull is 25 mm outboard of the plate edge, so every modelled lead is
  inside it: 0 cable points outside its hull); Fable 14 / 13 / 14 (ribbon/VIN/ESC leads cross my walls: 1760 ribbon + 61k cable points outside).
- Other numbers: Astra FOV margin 15.3 / 7.5 / 14.9 deg (my point-vs-pyramid check), tyre envelope at 25 deg + 15 mm: 8.8 / 7.8 / 8.9 mm
  (Astra's own 35 deg / 27 mm tyre gave 2.1), body lowest point z 30 (the skirts), ports: USB/RJ45 0.67 / 0.42 / 0.25 (the jaws 2_R, 3_R),
  switch 0.0 (behind the skirt grille), SD 0.33 / 0.78 / 0.67; static: jaws touch the plate (0.1, intended), fragile 10.1, cables 9.8 / 6.1 / 10.2.
- compare.py -> side_by_side.md (both designs, 6 columns).

## 2. Mass on the common basis (done; `mass_common.py` = Astra's voxel method verbatim, logs/mass_common.log, mass_common.json)
- Reproduces Astra's own numbers exactly (printed 162.0 g astra set; first run double-counted the default jaws that sit in Astra's top-level stl/).
- Fable: printed PETG 4 perimeters / 20 % = 119.8 g; + 11.44 g hardware = 131.3 g. Solid 136.2 (+hw 147.6). My README's 119.9 was PETG-solid
  hull + the two bars at 0.45 x solid as TPU + NO hardware (the method reproduces it as 121.6 from the STLs). So ~120 g survives only without
  the hardware; on the common basis the design is 131 g: FAILS the 120 g target by 11 g (Astra by 53-57 g: 173.5 / 176.6 / 173.9).
- Side note found on the way: my BUMPER_*.stl are exported standing on end (58 mm tall on a 12.5 x 11 footprint), not "mounting face down"
  as the README says: PRINT_ORIENT matrix error, to fix in out_bodywork (not fixed here: review writes only into review/). NOSE.stl has 16
  non-manifold edges (checks.json parts.NOSE.manifold = false).

## 3. Merged variant: specified, not built
- Checked whether a visor/eyebrow could fix my one miss (60-deg sphere on the mouth): the sphere rests at B (183.4, 44.9); any feature outside
  the +5 deg cone at that X is >= 28 mm from the centre (> R 20), so no bar can intercept it 1.4 mm earlier. Only a smaller mouth (real FOV
  narrower than 120 x 80) changes it. Astra's geometry has nothing that helps here.
- A replaceable face plate (Astra's strip idea on my nose) does not change any check number and the joint has to thread between the nose's
  vent-slot columns: > 30 min of CSG. Specified in REVIEW.md with parameters instead.

## 4. Write-up (done)
- REVIEW.md: side-by-side, defects, hazard coverage, merged spec + measurement list. side_by_side.md from compare.py. Stopped here; nothing
  pending except the two package fixes noted in step 2 (bar STL orientation, NOSE non-manifold), which belong in out_bodywork, not in review/.
