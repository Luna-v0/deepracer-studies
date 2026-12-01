# merged_v1 log (Fable, 2026-11-03 evening) — the cross-review's merged recommendation (review/REVIEW.md section 4) built on the first design

Built by the same `../build_bodywork.py` with `--profile merged --out merged_v1`; nothing of the first design (`../`) is overwritten.

## 1. What the profile changes (all RULE, from REVIEW.md section 4)
- WALL_NOSE 2.0 (nose side walls; first design 1.6), FACE_WALL 3.2 (front wall; first 2.4), WALL_ROOF 2.4 (cage + nose roof; first 2.0),
  VENT_BAR_ROOF 3.0 (cage roof lattice bars; first 2.5). Cage walls, taper, slots, keepers, bars, mouth unchanged.
- FACE part: the nose is split at FACE_SPLIT = X_front_in - 10 (B X 150.8 astra). FACE = front wall + mouth + the four bar bosses + an
  outer 10 mm sleeve (2.0 thick, 0.2 slip) that slides over the nose's end; two M3 x 20 from the front through the face wall (Y +-25,
  Z 19: between the lower bar's top 15.5 and the mouth's bottom 36.8) into bosses on the nose's inner side walls (X 140..150.5, below the
  upright's bottom 30.5, ahead of beam 3). A crash costs face + bars, not the nose. The nose-roof skid ribs now sit on the face only
  (the sleeve roof would clash with ribs on the nose).
- Keepers on nylon M3 thumb screws (BOM); steel for bars and face.
- Checks: the lens-height endpoint screen (lens centre at vehicle z 111 and 136, the disputed range) added to the FOV check in
  `bodywork_checks.py` (`fov_lens_height_screen`): the mouth is cut for the modelled lens, so the screen reports how far the lips would
  intrude if the real lens sits at either end; the fix is a rebuild with the measured value, not a wider mouth.
- Same 64-case sweep, three cable sets, ports, steering/suspension, bed fit, print checks; mass on the common basis via
  `../verify_exports.py merged_v1` (numpy re-implementation of review/mass_common.py, + 11.44 g hardware).

## 2. Runs
- m1: first merged build of astra / fable / roll-4 (`runtime/logs/merged_*_m1.log`). Results and what was looked at: see section 3 below
  (filled after the run).
- m1 result: astra 64/64 sweep pass (min 5.9 mm; the 60-deg-from-above sphere now 10.6 against 10 with the 3.2 face wall), FOV 0 points
  inside, parts fit (FACE 66 x 88 x 23), common basis 152.8 g (cage 63.2, nose 31.4, face 24.3, bars 16.1, keepers 7.0, + 11.44 hw).
  Looked at hero/exploded/section/front: face sleeve seam visible, two face screws above the lower bar, mouth unchanged.
  DEFECT: the FACE/NOSE split by boolean (intersect with a box) left the astra/fable NOSE open (97/166 unpaired edges, STL volume 2.8 cm3
  under the scene volume) and collapsed the roll-4 nose and face to 7-9 cm3 (13 sweep "failures" that are just missing geometry).
  Fix m2: the split is a bmesh bisect at X = FACE_SPLIT with the cut capped (`bodywork_csg.plane_split_x`), no boolean.
- Lens-height screen (astra, lens modelled at z 132.9): at z 111 the lips would sit 39 deg inside the FOV (1773 points), at z 136 7.3 deg
  (43 points): the mouth must be rebuilt from the measured lens height; the build does that (the cut follows the model's camera).
