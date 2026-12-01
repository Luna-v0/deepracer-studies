# Cross-review: Astra's "Lifeboat" vs Fable's "ribcage" bodywork, and a merged proposal (Fable, 2026-11-03)

Numbers: `side_by_side.md` (both designs, my harness, same protocol), `mass_common.json`, `astra_<variant>/checks.json`. Tags: CAD/harness
numbers are geometric screens of the model, not tests on the real car; "estimate" where marked. Nothing in Astra's folder was changed.

## 1. Same protocol, both designs (car variant astra / fable / roll4)

| | Fable | Astra |
|---|---|---|
| impactor sweep, cables dressed, bars crushed: failed / 64 | 1 / 1 / 1 | 5 / 6 / 5 |
| worst case | 40 mm sphere 60 deg from above onto the mouth: 8.6 / 8.9 / 8.8 mm to the lens glass vs 10 | 40 mm sphere from the front: 0.0 mm, it rests ON the lens (5 front directions); fable set also the 60-deg sphere 5.3 mm from the ribbon through the open front |
| cables as modelled: failed / 64 | 14 / 13 / 14 (ribbon, VIN pigtail, ESC lead run through my walls) | 5 / 6 / 5 (hull 25 mm outboard of the plate: all leads inside) |
| flat wall 0-45 deg, min after deflection | 18.5 / 18.0 / 18.5 (lens behind the crushed bars) | 12.4 / 22.8 / 12.4 (lens behind the eyebrow strip) |
| side scrape (60-90 deg) | 39 (tyres first; body 27 mm inboard) | 21 (tyres first; skirts 2-5 mm inboard of the tyre faces) |
| roof planes / roof sphere / roof edge | 18.3 / 8.6 FAIL (the mouth case) / 12.6 | 20.9 / 16.3 (5.3 FAIL fable set) / 20.9 |
| rear sphere / edge | 10.4 / 21.3 | 14.9 / 94 |
| FOV margin (req 5 deg) | 5.0 (lips on the margin cone by construction) | 15.3 / 7.5 / 14.9 |
| tyre envelope (25 deg, +15/-10) to body | 9.2 / 7.1 / 10.0 | 8.8 / 7.8 / 8.9 (Astra's own 35 deg + 27 mm tyre: 2.1) |
| body lowest point z | 65 / 48 / 66 | 30 (skirts; chassis 19) |
| ports: USB/RJ45, SD, switch, GPIO | 0.83, 0.78, 1.0, 0.5 | 0.67-0.25 (jaws), 0.33-0.78, 0.0 (skirt), 0.5 |
| mass, common basis (PETG 4 perim / 20 %, + 11.44 g hw) | **131.3 g** (printed 119.8; solid+hw 147.6) | **173.5 / 176.6 / 173.9 g** (printed 162; solid+hw 180-183) |
| printed parts / fasteners | 6 / 10 inserts + 10 M3 | 39 / 52 nylon screws + 52 nuts |

Mass, frankly: my README's "~120 g" was PETG-solid hull + the two bars as TPU at 0.45 x solid, and no hardware. On the common basis it is
131 g: it fails the 120 g target by 11 g (Astra by 54-57 g). The method (Astra's voxel script, same settings) reproduces Astra's 162 g printed
exactly and my 121.6 g on my own basis.

## 2. Defects, each design

Astra (whole-car perforated box, 9 panels + 16 cleats + 6 splices + 8 jaw pieces):
- Open front: a ~105 x 160 mm hole between the lower strip (z 30-49) and the eyebrow (z 154-167). Every narrow frontal object (cone, post,
  wall lip, another car's bumper) reaches the camera upright, the lens, the ribbon and the HAT corner before touching the shell. Astra reports
  this itself (760 / 7431 paths). It is the fatal flaw for the user's stated goal (cones and posts are the normal track obstacles).
- Mass 173-177 g and 39 parts / 52 nuts in open-top pockets: assembly and every removal are long; nylon M3 screws in 2.4 mm PETG panels carry
  the whole box; 4 jaw stations (1 left, 3 right) load the plate edges asymmetrically, so a front hit twists the box about the plate.
- Tyres inside the skirts with 7-9 mm static clearance and 2 mm at Astra's own lock/tyre assumptions; the skirt edges trail the tyre faces by
  only 2-5 mm, so a rough wall catches the arch edge in a side scrape; skirts at z 30 reduce the usable approach angle and cover the ESC switch
  (reach through a 13.6 mm grille opening).
- Camera margin 0.86 deg (own check) in the fable set; the roof is ~20 mm above the camera board (static 18.2), which is why the box is so tall (169 mm).
- Protection concept is "stand-off everywhere": big broad-wall and rollover margins (20-35 mm), but no sacrificial crush element (the orange
  strips are rigid 2.4 mm PETG) and the strength of the cleat corners is unverified.

Fable (cage over the Pi stack + nose box with a FOV mouth + 2 bars + 2 keepers):
- Covers only the deck: the tub (battery, ESC, servo), the rear bracket, the tail LED and the chassis front are left to the chassis itself.
- Cable routes: the model's ribbon leg (y 64.5), VIN pigtail and ESC lead cross my walls; the pass numbers assume they are dressed >= 11 mm
  inside. If the real routes are like the model's, nothing inboard of the tyres encloses them (the wall would sit in the tyre's swing).
- The one miss (60-deg sphere onto the mouth, 8.6 vs 10) is a geometric limit of a +5 deg mouth; only a narrower real FOV fixes it.
- Strength unverified: 1.6 mm slotted PETG nose walls are the load path for a post hit on the mouth lips; a hard hit will deflect more than
  the 1 mm assumed; the roof lattice (2 mm, 9 mm slots, 2.5 mm bars) is what a rollover onto a stone lands on.
- Package defects found during this review: `BUMPER_*.stl` are exported standing on end (58 mm tall), not mounting-face-down as the README
  says (PRINT_ORIENT rows wrong); `NOSE.stl` has 16 non-manifold edges; the fable-set motor can touches the cage foot (model inconsistency).

## 3. Hazard coverage and what breaks first

| hazard | Fable | Astra |
|---|---|---|
| head-on flat wall | bars crush 5 mm, lens 18 mm behind; nose box -> tongue -> cage -> plate edges | eyebrow/lower strips, lens 12-23 mm behind; side panels in-plane -> cleats -> jaws |
| 40 mm cone / post, front | lips stop it 5.4-6.4 mm from the glass (tight but closed) | reaches the lens (0 mm): camera, then ribbon, then HAT corner |
| 15 mm lip, front | 10 mm | 10 mm (the eyebrow) |
| angled wall 15-45 | 28-32 raw | passes (box corner) |
| side scrape | tyres; body 27 mm inboard | tyres, then the skirt arch edges |
| rear | sphere 10.4, edge 18-22 (rear wall, dressed ribbon) | sphere 12-19, edge 20-94 (tail grille) |
| rollover flat / on an object | nose ribs + cage lattice, 15-30 / 11-13 mm | roof grid, 21 / 16-20 mm (more margin) |
| on its side | tyres only | side panel + tyres |

Hard front hit: Fable keeps both the Pi (40 mm behind the nose, under the roof) and the camera; what breaks first is the mouth frame / nose
walls (replaceable, 40 g). Astra keeps the Pi behind 170 mm of box but loses the camera to anything narrower than the opening; what breaks
first is the camera itself, then the user's PLA upright. Rollover: both keep the Pi and camera off the ground; Astra with more margin, Fable
with the roof lattice bars as the first thing to crack (replaceable cage). Astra's box has the better rollover concept, Fable the only
workable front.

## 4. Merged recommendation ("ribcage + lifeboat ideas"): specified, not built

Keep from Fable: the whole hull (CAGE, NOSE with the FOV mouth 11 mm ahead of the lens, two 12 mm sacrificial bars, two plate-edge keepers),
the lattice ventilation, the 6-part count, the B-frame parametric build. Keep from Astra: (1) the replaceable sacrificial strip idea applied
to the nose: split a FACE part (front wall + mouth frame + the 4 bar bosses, X > X_front_in - 10 in B, ~10-12 g estimate) on a 10 mm tongue
with 2 M3 through the nose side walls (shift the nose vent columns so a solid land exists at X_front_in - 6); a crash then costs face +
bars (~25 g, ~1.5 h), not the nose; (2) nylon M3 thumb screws for the 4 keeper screws (tool-free removal; keep steel for the bar screws);
(3) the lens-height endpoint screen (111 and 136 mm) added to my FOV check; (4) Astra's whole-car roof margin is not worth 40 g: instead
raise my cage roof lattice bars to 3 mm wide x 2.4 thick (+2 g estimate) for the rollover-on-a-stone case. Drop from Astra: skirts, tail
grille, cleats/splices, jaws (the keepers do the same with 4 screws), the open front. Parameter changes on my build: WALL (nose zone) 1.6 ->
2.0, WALL_LOADED 2.4 -> 3.2 for the face, VENT_BAR on the cage roof 2.5 -> 3.0, new FACE_SPLIT = X_front_in - 10, TONGUE_L 10. Estimate:
7 printed parts, 12 inserts, 14 screws (4 thumb), mass on the common basis ~128 printed + 11.4 hw = ~140 g (estimate; +8 g over today's
131). Checks expected unchanged except the roof-edge case (+1 mm).

Measurements on the real car before any print (both designs depend on them): (a) the camera's real FOV (CM2 62 x 49 vs the 120 x 80
fallback: a narrower FOV shrinks the mouth and lifts the sphere margin from 6 to an estimated 12-15 mm, and removes my one miss); (b) lens
front x and centre z, plate top z (the two ruler readings, QUESTIONS 8o); (c) the actual ribbon / VIN / ESC lead routes (does the ribbon
cross the plate's left edge?); (d) steering lock and bump/droop; (e) plate thickness and 3 mm of free edge on both sides (both designs clamp
the plate edges); (f) tyre width; (g) weigh the printed parts and the car.

## 5. Files (all written by this review)
`review/REVIEW.md` (this), `review/side_by_side.md`, `review/LOG.md`, `review/harness_on_astra.py`, `review/mass_common.py`,
`review/mass_common.json`, `review/compare.py`, `review/astra_{astra,fable,roll4}/checks.json`,
`review/astra_astra/renders/{hero_front34,sweep_worst_front,sweep_front_front}.png`, `review/logs/*.log`.
