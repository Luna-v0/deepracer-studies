# Bodywork log (Fable, 2026-11-03)

Per-step log. All mm, vehicle frame unless "B:" (body frame = plate top centre, X fwd, Y left, Z up).

## 1. Read the brief and the model (no edits to model/)
- BRIEF.md, model/README.md, piracer_params.yaml (77 dims), the stack/disputed/collision blocks, pimount_cad notes, docs.
- `dump_scene.py` -> `scene/dump_{out,out_fable,out_roll4}.json` (513 objects each, world bboxes). `dump_cables.py` -> `scene/cables_out.json`.
- Landmarks (astra set): plate 19.5..129.5 x +-53.8 y, top z 78.7; Pi+HAT stack box x 66.8..124, y -33.7..51.3, z 77..121.5; jumper housings to z 126.5;
  ports face car-right at y -40.4 (USB2/3 x 68.7..102, RJ45 x 105..121, z 86.6..103); USB-C/HDMI/audio on the rear edge x 65.7..74 facing -x;
  camera board x 216..224, z 124..147; lens front x 231, centre z 132.9; front bracket upright x 215..231, y +-27, z 112..156.7 (= overall height);
  rear bracket x -7..35, z 78..101; tail LED x -9. Tyres: front x 127..185, |y| 65..85.5, OD 57.9. Shock envelopes |y| 10..45, z <= 70.6; towers z <= 64.6.
- Cable service loops above the HAT reach z 143.9 (PWM1 steering lead), 137 (tail-LED jumpers), 136 (ESC lead). Ribbon lies on the plate's LEFT
  edge and crosses it (y 47..64.5 at x 100..120, z 80..81), then climbs over the bracket beam (z 97..113, x 140..215). VIN pigtail loops to y 54.1.
- Fable set: everything deck-mounted ~18 mm lower (plate top 60), tub rail at 50, tyres 27 wide (inner face |y| 58.5), lens x 218.5.
- Roll 4: deck rolled about x; camera at y -19..8.

## 2. Concept chosen (see README for the argument)
Two-piece rigid open-lattice hull ("ribcage") clamped to the PiMount plate's side edges + replaceable bumper bars:
- CAGE: inverted-U over the Pi/HAT stack (walls at |Y| 55 inner, roof above the cable loops), rear wall with the USB-C/HDMI slot, right wall port
  window, left foot window (SD card + ribbon pass), vent slots <= 8 mm wide (a 40 mm sphere intrudes 0.4 mm through 8 mm; a 15 mm edge cannot enter).
- NOSE: tapered hull around the front bracket beam + camera upright, front wall 11 mm ahead of the lens with the FOV(+5 deg) pyramid cut as the "mouth"
  (mouth height 26 mm < 40 mm sphere: a sphere resting on the mouth lips stays 6.2 mm from the lens front, the optimum for an 80+10 deg cone).
- BUMPER BARS: two bars (above/below the mouth, outside the cone) 10 mm proud, TPU or PETG crush section, screwed on (sacrificial).
- KEEPERS: two strips under the plate edges, 2 x M3 each, clamp the cage's foot flange to the plate edge: no chassis change, 4 screws to remove.
Rejected: full solid shell (mass > 200 g, no cooling, no access), tube roll-cage (FDM tubes weak across layers, 40 mm sphere passes the gaps),
bumper+hood only (sides and rollover unprotected), window over the lens (reflections, no clear FDM material).

## 3. Mouth geometry (analytic, verified later by the sweep)
Cone +5 deg: upper ray 29 deg above horizontal, lower ray 61 deg below (axis 16 deg down). Mouth height at distance d from the lens front = 2.36 d.
Sphere (R 20) resting on a slot of height h intrudes 20 - sqrt(400 - (h/2)^2). Lens clearance f(d) = d + sqrt(400 - 1.39 d^2) - 20, max 6.3 mm at d = 11.
So FRONT_WALL_AHEAD_OF_LENS = 11 mm (outer face). The margin cannot exceed ~6 mm with a +5 deg mouth; with a 0 deg margin it would be 8.8 mm.

## 4. Build iterations (astra set; runtime/logs/build_astra_*.log)
- geo1-3: body frame. First took the plate object's matrix (wrong: the CAD vertices are baked). Now the frame is the model's own deck pose
  (deck_matrix in build_merged.py: Ry(-pitch) Rx(roll), t = (rear_pin_x + 62.9 + deck_offset_x, 0, deck_bottom_z)) read from the variant's
  resolved piracer_params.yaml (JSON-formatted); cross-check: the plate mesh lands at B x +-55, y +-53.75, top z 0.000.
- geo4-5: concatenated overlapping cutters broke the EXACT boolean (empty result). Now one guarded boolean per cutter (safe_bool restores the
  mesh and records a failure if the volume collapses); no failures recorded since.
- chk1: hull 2.0/2.4 walls = 134 g (over). Sweeps: every left/roof case touched the RIBBON, which the model routes 10.7 mm outside the plate
  edge (y 64.5) and over the taper wall line; the ESC lead and VIN pigtail also sit on the plate strip under the foot flange. A 15 mm edge
  dropped into the 15.6 mm gap between the rear bracket and the rear wall and sat on the plate 7.6 mm from the balance JST.
  Fixes: walls 1.6 / roof 2.0 / front 2.4; taper-wall and nose-roof slots; cage roof ribs dropped (they would have lifted the bed face);
  rear wall moved to 21 mm behind the port faces (gap to the rear bracket 6.6 < 15); foot arches in the rear wall for the leads that rise
  through the plate's rear slots; left keeper moved behind the SD notch; FLANGE_IN 3 -> leaves 4.5 mm of plate strip for the ESC lead.
- chk2: cage 62 g / nose 51 g; mouth lips feathered (cone cut through the wall at 61 deg) -> mouth = the cone's section at the OUTER face
  extruded straight through the wall (full-thickness lips; the straight hole is larger than the cone everywhere behind the outer face, so
  nothing enters the cone: verified by the FOV check, min margin 5.0 deg, 0 points inside). Tongue/shoulder stair for the nose joint.
- r1: renders looked at (hero, top, side, sections, exploded, sweep): geometry as intended; the cage roof lattice, the taper, the nose with
  the two bars, the mouth with the lens behind it, the standoffs in the y = -15 section. Sweeps in the dressed set: roof-family spheres
  grazing the outside of the left wall were 6-9 mm from the ribbon/HAT through the wall -> the brief's distance rule needs ~10 mm inside
  a 1.6 mm wall: FOOT_GAP 1.2 -> 3.0 (HAT edge -> wall outer face 12 mm), CABLE_DRESS_IN 11.
- r2: 9 mm slots / 2.5 mm bars / 28 mm long: 111 g. Front-down-20 sphere: first contact on the upper bar, minus the stated 8 mm bar crush =
  0.7 mm -> the deflection was being applied as if the sphere advanced 8 mm toward the lens; added the "dressed_bumpers_crushed" set (bars
  geometrically pushed back 8 mm, then first contact) as the pass criterion. POV render was rolled 90 deg (to_track_quat up axis): fixed.
- r3: fable set: the front bracket's upright top-front corner touched the upper bumper bosses (the fable lens sits 4.8 mm further back
  relative to the plate, so the whole nose is 3.7 mm shorter and the bosses behind the front wall overlapped the upright by 0.8 mm) ->
  the upper bosses moved above the upright (screws at Z 87, the bar grows to Z 91.5, bosses stand 3 mm proud of the nose roof); the front
  wall can never be closer than upright + 2 + 2.4. Fable also shows the model's own clash (the motor can pokes 7 mm through the 60 mm plate:
  README v3 "the fable set does not fit over Astra's tub internals"): reported, not designable around.
  roll-4: a 40 mm sphere coming under the rolled-up plate edge at x 115 sat on the ESC 4.0 mm (through the plate) from the Pi standoff's
  bottom: keepers get a 5 mm downward lip (L-section) and the left strip runs forward under that corner (r6).
- r4/r5: BUMPER_PROUD 12, DEFLECTION_BUMPER 5 (the slots close 4 mm + 1 mm rib buckling). The 60-deg-from-above sphere onto the mouth
  stays at 8.6-8.9 mm effective (10 mm roof rule, 5 mm front rule): shown analytically to be a geometric limit of a mouth on the +5 deg
  cone (the cone's upper boundary at the sphere's resting position is 25 mm above its centre, so no bar above the cone can shadow it).
  POV camera matrix built explicitly (to_track_quat gave a 90-deg roll): the 120x80 and 130x90 point-of-view renders show no body part.
- r6: final run (left keeper extended). README numbers are r6's.

## 5. Final state (r7 astra, r6 fable / roll-4; 2026-11-03 ~17:30)
- Mass 119.9 / 116.2 / 123.0 g (roll-4 nose mesh +3.8 g: identical part by construction, boolean artefact; print the astra STLs).
- Pass set (`dressed_bumpers_crushed`): 63/64 in each variant; the only miss is the 60-deg-from-above sphere onto the mouth (8.6-8.9 vs 10,
  a geometric limit; passes the 5 mm front rule). `ribbon_dressed`: 0 fails. `as_modelled`: 13-14 fails, all from the model's cable routes
  outside the hull. FOV: 0 points inside FOV+5 deg (POV renders at 120x80 and 130x90 show no body). Steering 9.2/7.1/10.0 mm.
- Looked at every astra render (hero, front, POV x2, rear, top, side, sections x2, exploded, sweep x2) and the fable/roll-4 hero, front,
  POV, section, sweep renders; nothing left that looked wrong after r5 (POV roll fixed, keeper lips visible in the exploded view).
- Not done: a FEA/strength estimate of the hull, a test of the bars' crush force, any check against the real car (QUESTIONS 8o readings).

## 6. Export defect (cross-review, 2026-11-03 evening) and fixes: runs r8-r10
- Every delivered STL was an 84-byte empty header. Cause: the B-frame originals are hidden (`hide_viewport`) before export; the print copies
  inherit it, `select_set` then does nothing in background mode and the selection-based `wm.stl_export` wrote zero triangles (the body-only
  GLB was empty for the same reason; the checks never read the files, they ran on the scene). Fix: `write_stl()` writes binary STL from the
  mesh data directly; on-car copies are made visible before the GLB export. New `verify_exports.py` (numpy only) checks size, triangles,
  watertightness (edge pairing), volume vs checks.json, bbox vs 180, bed-contact orientation and the common-basis mass; `look_stl.py`
  imports the STL files into an empty scene and renders them (`renders/stl_parts_check.png`, looked at: cage roof-down with the lattice,
  nose front-down with the tongue up, bars on their mounting faces, keepers flat with the left lip).
- Bars were exported standing on end (PRINT_ORIENT mapped Y to print z): now print = (Y, Z, X), mounting face down, 58 x 11/19 x 12.5.
- NOSE non-manifold: (a) upper bumper bosses at |Y| 18 overlapped the nose-roof skid ribs (|Y| 21-25): bosses moved to |Y| 12;
  (b) the second nose-roof slot row ended exactly on the bosses' rear plane (X_front_in - 6): rows now stop at X_front_in - 10.
  astra/fable NOSE watertight (0 unpaired edges); roll-4 NOSE still 16 (same geometry by construction; print the astra files).
- Mass restated on the common basis (review method, re-implemented in verify_exports.py; agrees with review/mass_common.json to ~0.5 g):
  astra 117.6 printed + 11.44 hardware = 129.0 g; fable 125.3; roll-4 128.3. The earlier 116-120 g counted TPU bars at 45 % and no hardware.
