# merged_v1 — the cross-review's merged design (review/REVIEW.md section 4), built on the first Fable design

Built by `../build_bodywork.py --profile merged --out merged_v1 --variant astra|fable|roll4`; the first design in `../` is untouched.
Everything said in `../README.md` (concept, hazard argument, assumptions, fit-check checklist) still applies; this file lists only what
changed and the side-by-side numbers. Step log: `LOG.md`. Per-variant tables: `checks_table.md` (made by `../make_report.py merged_v1`).
STL verification without Blender: `verify_exports.log` (made by `../verify_exports.py merged_v1`).

## What changed (RULE, from the review)

| item | first design | merged_v1 |
|---|---|---|
| nose side walls | 1.6 | 2.0 |
| front wall | 2.4 | 3.2 (now its own part: FACE) |
| roof (cage and nose) / cage roof lattice bars | 2.0 / 2.5 | 2.4 / 3.0 |
| sacrificial front | 2 bars | FACE part (front wall + mouth + bar bosses + 10 mm outer sleeve over the nose, 2 x M3 x 20 from the front at Y +-25, Z 19 into bosses on the nose's inner walls) + 2 bars |
| keeper screws | 4 x M3 x 14 steel | 4 x M3 x 14 nylon thumb screws (tool-free) |
| checks | 64-case sweep x 3 cable sets, FOV, ports, steering, bed, print, mass | the same + the lens-height endpoint screen (lens at z 111 / 136) |
| parts / inserts / screws | 6 / 10 / 10 | 7 / 12 / 12 (4 thumb) |

A frontal crash now costs FACE (24 g common basis) + bars (16 g), not the nose; the nose and the cage stay on the car.

## Side-by-side (astra set unless stated; merged numbers from the m2 run, see checks_table.md)

| number | first design (../) | merged_v1 | Astra's design (review/side_by_side.md) |
|---|---|---|---|
| impactor sweep, pass set (dressed, bars crushed) | 63/64 (miss: sphere 60 deg from above onto the mouth, 8.6 vs 10) | see checks_table.md (m1: 64/64, min 5.9; fable 63/64) | see review |
| sphere on the mouth, head-on, effective | 6.4 | 5.9-6.4 | n/a (open front) |
| FOV + 5 deg: body points inside | 0 (min margin 5.0) | 0 (min margin 5.0) | see review |
| lens-height screen (lens at 111 / 136 instead of 132.9) | not run | lips 39 / 7 deg inside the FOV: a rebuild from the measured lens height is mandatory | - |
| ports (USB/RJ45, rear, SD) | 83 / 100 / 78 % | same | - |
| steering/suspension envelope to body | 9.2 | 9.2 | - |
| parts in 180 mm | 6, all | 7, all (FACE 66 x 88 x 23) | - |
| mass, common basis (+ 11.44 g hw) | 129.0 g | ~153 g (cage 63, nose 31, face 24, bars 16, keepers 7) | 131 g was the review's number for mine; Astra's own in the review |

The merged design is 24 g heavier than the first on the common basis (review estimate was +8: the face sleeve and the 3.2 wall cost more
than estimated; the thicker roof adds 7 g on the cage). Its benefit is the replaceable face and the thicker roof bars; its one remaining
sweep miss in the fable set is the same 60-deg mouth case as before.

## Files

`merged_v1/`: `bodywork.blend`, `stl/{CAGE,NOSE,FACE,BUMPER_LOWER,BUMPER_UPPER,KEEPER_L,KEEPER_R}.stl` (print orientation, mm),
`bodywork_only.glb`, `bodywork_assembly.glb`, `bodywork_on_car_mm.stl`, `checks.json`, `checks_table.md`, `verify_exports.log`,
`renders/` (hero_front34, front_ortho_mouth, section_y0_through_pi_and_camera, section_y-15_through_pi_standoffs, exploded,
sweep_worst_*, sweep_front_front, camera_pov_* from m1), `variant_fable/`, `variant_roll4/` (same set, fewer renders), `LOG.md`.

## Print notes specific to merged_v1

- NOSE prints open front end down (the FACE now carries the front wall): bed contact is only the wall rims and the two joint bosses
  (~5 % of the footprint): use a brim. Alternative: roof-down with supports under the ramp.
- FACE prints mouth-face down like the first nose (sleeve walls vertical).
- Assembly adds: slide the FACE sleeve over the nose's front end until it seats, 2 x M3 x 20 from the front (heads sit between the lower
  bar and the mouth), then the bars onto the face.

## What still needs a real-car measurement (both designs)

Camera FOV (the 120 x 80 fallback drives the mouth; CM2 62 x 49 would lift the sphere margin to ~12-15 mm), lens front x and centre z
and the plate top z (the two ruler readings: the lens-height screen shows the mouth is wrong by 7-39 deg at the ends of the disputed
range), the ribbon / VIN / ESC routes (the model's routes cross the hull), steering lock and bump, plate thickness and 3 mm of free edge,
tyre width, and the printed parts' weight.
