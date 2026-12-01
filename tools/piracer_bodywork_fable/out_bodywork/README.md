# PiRacer protective bodywork — Fable design ("ribcage"), 2026-11-03

Everything here was built from `model/` (merged PiRacer model v3) by `build_bodywork.py`, headless Blender 5.2 on CPU, without touching
`model/`. All numbers are mm. Tags: **MEASURED** (caliper, via the model yaml), **CAD** (PiMount/adapter CAD), **PHOTO_FIT** (the model's
photo fit, sd in `model/piracer_params.yaml`), **DERIVED** (read from the model objects at build time), **ESTIMATE**, **GUESS**, **RULE**
(a design choice or a brief requirement). The full per-check tables for the three variants are in `checks_table.md`; the raw data in
`checks.json` (astra), `variant_fable/checks.json`, `variant_roll4/checks.json`. Step log: `LOG.md`.

Frames: vehicle = model frame (base_link, x fwd, y left, z up). **B** = body frame = PiMount plate top centre, X fwd, Y left, Z up, rolled
and pitched with the deck (the model's `deck_matrix`). The body is designed in B, so it follows the deck in the roll-4 and fable variants.

## 1. The concept (5 lines)

1. **CAGE**: an inverted-U lattice box over the Pi + HAT stack (1.6 mm PETG walls, 2.0 roof, 9 mm slots / 2.5 mm bars: a 40 mm sphere
   intrudes 0.5 mm, a 15 mm edge cannot enter), standing on the PiMount plate and clamped to the plate's two side edges by two small
   **KEEPER** strips under the plate edge (the left one an L-section with a 5 mm lip that also stops a 40 mm post coming under the plate
   edge) with 4 x M3 (no chassis change, no drilling; off in under a minute with one hex key).
2. **NOSE**: the same hull tapers in plan from the cage (inner half-width 56.75) to a narrow box (half-width 29) that flanks the camera
   bracket beam and the upright, with a 2.4 mm front wall **11 mm ahead of the lens** whose "mouth" is the FOV(+5 deg) pyramid's section
   at the outer face. The mouth is 28 mm tall, so the 40 mm sphere cannot enter it and rests on its lips 6-7 mm from the lens glass.
3. **Two sacrificial BUMPER BARS** (TPU, or PETG with crush slots) screwed to the front wall above and below the mouth, 12 mm proud and
   outside the cone: a flat wall or an angled wall meets them first; they crush 5 mm (stated) before the rigid front wall takes over.
   The upper bar's screws sit above the bracket upright (Z 87, bosses in the nose's front-top corner), the lower bar's below the beam.
4. The cage roof sits above the modelled cable service loops (3 mm) and 20 mm above the HAT's jumper housings; the nose roof is 5 mm above
   the bracket upright. Upside down the car rests on the nose roof (2 mm skid ribs) and the cage roof lattice; on its side on the tyres.
5. Ventilation = the lattice itself (230 cm2 of openings on a 116 g body); the USB/Ethernet side, the USB-C/HDMI/audio rear edge, the SD
   end and the GPIO (by lifting the cage) all stay reachable; nothing goes below the plate except the keepers (ground clearance unchanged).

Rejected alternatives: **full solid shell** (a 1.6 mm closed shell around the same volume is ~175 g, no airflow for the cooler under the
HAT, every port needs a door); **tube roll-cage / hoop** (FDM tubes break across layers at the joints, and any 40 mm gap between tubes lets
the sphere through to the Pi: to close the gaps you end up with a lattice box, which is this design); **bumper + hood only** (nothing for
side scrapes at Pi height, nothing for a rollover; the ribbon and the camera upright are the most exposed things and a hood does not reach
them); **window over the lens** (no clear FDM material; a glued polycarbonate pane adds reflections and a cleaning problem: the mouth stays
open, printed in matte black so the lips do not flare).

## 2. Geometry (astra set unless stated; all DERIVED from the model objects, see `checks.json: derived`)

| item | value (B) | source |
|---|---|---|
| plate top centre (vehicle) | x 74.5, z 77.8 (fable: x 69, z 60) | DERIVED from the deck pose (`rear_pin_x`, `deck_bottom_z`, pitch, roll: PHOTO_FIT) |
| Pi/HAT rigid stack | X -17.6..48.8, Y -40.6..46.3, Z 0..48.6 | DERIVED (174 fragile objects) |
| cable loops above the HAT | Z up to 66.0 | DERIVED (modelled routes: unphotographed assumptions) |
| cage inner half-width W | 56.75 (= plate 53.75 + FOOT_GAP 3) | RULE |
| cage roof inner / outer | Z 69.0 / 71.0 | RULE: max(stack + 14, cable loops + 3) |
| rear wall inner / outer | X -30.0 / -32.0 (21 behind the USB-C face at X -9) | RULE |
| nose inner half-width | 29 (= upright 27 CAD + 2) | RULE |
| nose roof inner / outer | Z 86.5 / 88.5 (upright top 81.5 + 5) | RULE |
| front wall outer / inner | X 166.4 / 164.0 (lens front 155.4 + 11) | RULE (LOG step 3: the sphere optimum) |
| mouth at the outer face | 27.9 tall x 73.3 wide (Z 36.8..64.7) | DERIVED from FOV 120 x 80 + 5 deg, pitch 16 deg |
| bumper bars | X 166.4..178.4; lower Z 4.5..15.5, upper Z 72..91.5 | RULE, cone-limited (top of the lower / bottom of the upper bar) |
| taper | X 60 -> 135 in plan; roof ramp X 100 -> 135 | RULE |
| split cage / nose | X 100, 10 mm tongue, 2 x M3 | RULE |
| wall lower edges | cage: plate top + 0.3; mid: -2.7 (wheel-arch cut to -2.55 where the swept tyres demand); nose: +4 | RULE / DERIVED |

## 3. Hazard by hazard

| hazard | what meets it | what protects, and the number (dressed, bars crushed; `checks_table.md`) |
|---|---|---|
| head-on flat wall | the two bars (12 mm proud) | lens 23.5 mm behind the bars' faces; 18.5 after the 5 mm crush; the front wall (2.4 mm, box-backed) is the hard stop 11 mm ahead of the lens |
| angled wall 15-45 deg | the bar corner (yaw <= 45), then the nose wall corner | 28-32 mm raw to the camera board / lens |
| side scrape (wall at 60-90 deg) | the tyre sidewalls (|y| 85) | the body is inboard of the tyres everywhere (cage outer face |y| 58.35, nose 30.6): a flat wall never touches it |
| 40 mm cone/post head-on at lens height | the mouth lips (28 mm opening) | sphere surface 6.4 mm from the lens glass, 5.4 after the 1 mm hull deflection: the tightest number of the design and a geometric limit (LOG step 3) |
| 40 mm post from the side at Pi height | the cage side wall (slots 9 mm) | 13-15 mm to the USB/RJ45 metal shells on the right (through the 21 mm port window: sphere intrudes 3 mm), 11-12 mm to the HAT/Pi edges on the left |
| 40 mm post from the rear | the rear wall (21 mm behind the USB-C face, slots 9 mm, port slots 13 mm) | 16-17 mm to the rear-edge connectors |
| 15 mm wall lip, any direction | the lattice bars, the wall rims, the bars | 10-11 mm (front: the lip rests on the mouth frame 11 mm ahead of the lens barrel) |
| rollover onto the roof (flat, tilted 15-45 deg) | nose roof ribs + cage roof lattice; the rear tyres when pitched back | 15-30 mm to the camera board / HAT; the resting plane is 20+ mm above the stack |
| rollover onto a 40 mm object | roof lattice (9 mm slots) | 11.5 mm to the Pi PCB (roof rule 10) |
| resting on its side | the four tyre sidewalls (|y| 85.5) | the stack is 39 mm inboard of the tyre faces, the camera 72 mm: no body part reaches the ground |
| ribbon / leads | inside the hull | only if dressed >= 11 mm inside the walls and roof (see 6): the model's routes are not (see 8) |

Where the energy goes, head-on at ~3 m/s (the car is ~1.1 kg placeholder: 5 J): the bar crushes (slots close over 4-5 mm at an estimated
150-250 N: ~1 J), the rest is the car's own tyres scrubbing and the deck sliding ~1 mm in its 2 mm pin slack; the front wall then loads the
nose box in compression along X, through the tongue joint into the cage, into the plate edges (shear along 200 mm of plate edge instead of
the bracket's three M2.5 screws) and down the adapter bar to the body pins, which are the chassis' own body mounts. The camera upright
is never loaded by the hit (2 mm clearance all round) unless the front wall itself is pushed 11 mm, i.e. after the whole nose has failed.
Side: the tyres. Roof: the lattice bars bend before the roof plate reaches the stack (20 mm of travel above the jumper housings).

## 4. Assumptions (and what each would change)

| assumption | tag | if wrong |
|---|---|---|
| plate top at z 77.8, rail 32 (astra) vs 60 / 50 (fable) | PHOTO_FIT, disputed | the body is built relative to the plate, so nothing changes in the parts; the only chassis-relative features are the wheel-arch cut (fable: walls raised to Z +13.6 over the front tyres) and the keepers (they stay above the tub rail in both). Confirm with the ruler readings (QUESTIONS 8o) |
| camera FOV 120 x 80, +5 deg margin, pitch 16 deg | GUESS (brief fallback) / CAD_plus_guess | a narrower real FOV (CM2 62 x 49) only makes the mouth more generous than needed; `FOV_H_DEG/FOV_V_DEG` rebuild the mouth. A pitch change moves the mouth up/down (the cut follows the model's camera axis) |
| lens front at X 155.4 (B), 11 mm behind the front wall | CAD_plus_guess (camera_x sd 8!) | this is the number the fit must confirm: if the lens is further forward the sphere margin drops ~1 mm per mm; `FRONT_WALL_AHEAD_OF_LENS` is the knob |
| HAT stack 22 mm, jumper housings to Z 48.6, cable loops to Z 66 | GUESS (sd 5) / assumption | the roof is 20 mm above the housings and 3 above the loops: a taller stack of up to 15 mm still fits under the roof; the loops are dressable |
| USB end of the Pi toward the car's right, SD end to the left | assumed in the model, unphotographed | if mirrored, the port window and the SD notch swap sides: the build takes the port positions from the model, so re-run after the model is corrected |
| 25 deg steering lock, 15 mm bump, 10 mm droop | GUESS | more lock/bump only moves the wheel-arch cut; 9.2 mm of margin at 25/15 in the astra set |
| plate 4.0 +-0.2 thick, flat edge | CAD | the keeper clamp has 0.2 mm of slip; a thicker plate still clamps (the boss leg stops 0.2 short) |
| M3 heat-set inserts take a 4.3 mm drawn hole (printed ~4.0) | ESTIMATE (adapter notes: holes print 0.3 small) | ream to 4.0 if tight |
| PETG 1.27 g/cm3, solid walls (4 perimeters), bars 45 % | ESTIMATE | PLA is 2 % lighter; a 0.6 nozzle would make the 1.6 walls 1.8 |
| tyre width 20.6 (astra) / 27 (fable) | disputed | the body never reaches the tyres; the keepers end 3 mm short of the fable tyre's inner face in x |

## 5. BOM

| item | qty | where |
|---|---|---|
| CAGE (PETG, 135 x 130 x 75, ~61 g) | 1 | `stl/CAGE.stl` |
| NOSE (PETG, 91 x 94 x 80, ~40 g) | 1 | `stl/NOSE.stl` |
| BUMPER_LOWER / BUMPER_UPPER (TPU 95A, or PETG; 58 x 11/19 x 12.5) | 1 + 1 | `stl/BUMPER_*.stl` |
| KEEPER_L (PETG, 86 x 18 x 2.4 + 5 mm lip) / KEEPER_R (40 x 18 x 2.4) | 1 + 1 | `stl/KEEPER_*.stl` |
| M3 heat-set insert, M3 x 5.7 (OD 4.6) | 10 | 4 cage foot bosses, 2 nose tongue bosses, 4 front-wall bosses |
| M3 x 14 socket cap | 4 | keepers (2.4 keeper + 4.2 gap + 6.5 insert) |
| M3 x 8 socket cap | 2 | cage roof -> nose tongue |
| M3 x 20 socket cap | 4 | bars (12.5 bar - 3.5 counterbore + 2.4 wall + 6.5 insert) |
| 2.5 mm hex key | 1 | the only tool |
| matte black filament for the NOSE | | lips next to the lens; no gloss |

Optional: M3 thumb screws instead of the 4 keeper screws make the cage tool-free.

## 6. Print and assembly

Print settings assumed: 0.4 nozzle, 0.2 layers, 4 perimeters, PETG (PLA fine), no supports.

| part | orientation (the STL is already oriented) | notes |
|---|---|---|
| CAGE | roof on the bed, walls up | the foot flanges are 45-deg gussets; the keeper bosses have 45-deg tops; the side slots have a V at their foot end. Flat bridges remain at the port-window sills (33 and 17 mm, split by a bar), the USB-C/HDMI/audio slot sills (12, 24.5, 8 mm) and the tail-LED jumper slot sill (20 mm): all are bridges between vertical walls, not overhangs; PETG bridges them, or add a 2 mm support block in the slicer at the 33 mm one |
| NOSE | front face (the mouth) on the bed, open rear end up | the taper walls lean 19.5 deg, the roof ramp 22 deg; the shoulder step at the tongue is two 0.9 mm ledges |
| BUMPER_* | mounting face on the bed | TPU: 2 perimeters, 15 % gyroid; PETG: the two crush slots are built in |
| KEEPER_* | flat | |

Time/grams (not sliced): common basis cage 56 g / ~4 h, nose 39 g / ~3 h, bars 16 g / 1 h, keepers 7 g / 20 min: 118 g printed + 11 g hardware.

Assembly: (1) heat-set the 10 inserts: 4 in the cage foot bosses (from below), 2 in the nose tongue bosses (from the tongue's top face),
4 in the nose front wall (from the front). (2) Screw the two bars to the front wall (M3 x 20, counterbored). (3) Slide the nose tongue
into the cage's front opening until the shoulder meets the cage rim; 2 x M3 x 8 down through the cage roof. (4) Lower the body over the
stack: the cage foot rests on the plate's side strips (3 mm overlap), the rear wall on the plate behind the stack, the nose floats
2 mm clear of the camera upright and 5 mm above it. Route the tail-LED jumpers through the rear-wall slot, the leads that rise through the
plate's rear slots through the two foot arches. (5) Offer each keeper under the plate edge (lip outboard and down), 4 x M3 x 14 up into the bosses; tighten until
the plate edge is pinched. Removal: 4 keeper screws, lift the body straight up (the chin passes in front of the upright, the mouth frame in
front of the lens). Battery swap: unchanged (the tub is open below the plate). GPIO: lift the body.

## 7. Fit-check checklist after the first print (what to measure, what to change)

| # | measure (caliper / ruler) | expected | if not, change |
|---|---|---|---|
| 1 | lens front face to the inside of the front wall, through the mouth | 8.6 (astra) | `FRONT_WALL_AHEAD_OF_LENS` (keep >= 8; every mm less costs ~1 mm of sphere margin) or correct `camera_x` in the model |
| 2 | the mouth seen from the lens: with the camera running, no dark corner in the image at full FOV | nothing visible | if the real FOV is wider than 120 x 80, raise `FOV_H_DEG/FOV_V_DEG`; if the lips show, the lens is further back or lower than modelled: measure 1 and `camera_z` |
| 3 | cage foot sits flat on the plate's both side strips, 0.3 mm gap | flange on the plate, no rock | plate wider/narrower than 107.5: `FOOT_GAP`; plate not flat: shim |
| 4 | keeper screws reach the inserts with the plate pinched | yes | plate thicker than 4.2: `PLATE_T`; holes print small: `PRINT_HOLE_COMP` |
| 5 | nose walls clear the bracket upright both sides (feeler) | 2 mm | bracket wider than 54: `NOSE_WALL_GAP`; `upright_half_w` is DERIVED, so first check the model's bracket STL is the one on the car |
| 6 | nose roof above the upright | 5 mm | `NOSE_ROOF_CLEAR` |
| 7 | roof above the tallest thing on the HAT (jumper housings, plug loops dressed down) | >= 3 mm | `STANDOFF_ROOF` / `CABLE_LOOP_CLEAR`; or dress the loops |
| 8 | ribbon and every lead at least 11 mm inside any wall and the roof; nothing outboard of the plate edge | yes | this is the one thing the model does NOT satisfy today (ribbon leg at y 64.5, VIN pigtail at y 54, ESC lead on the plate strip): re-dress; the ESC lead has 4.5 mm of strip between the HAT and the flange |
| 9 | front wheels at full lock + pushed to full bump: tyre to the mid-section wall lower edge | >= 5 mm | `WHEEL_BUMP`, `STEERING_LOCK_DEG`, `WHEEL_ARCH_MARGIN` |
| 10 | USB-C, micro-HDMI, audio plugs go through the rear slots; a USB-A plug through the right window; SD card out through the left notch with tweezers | yes | `USB_C_SLOT_H`, `PORT_WINDOW_MARGIN`, `SD_WINDOW` |
| 11 | tail-LED jumpers through the rear-wall slot, the rear-slot leads through the foot arches | yes | `JUMPER_SLOT` (Y 0..30, Z 38..62) |
| 12 | car on its roof on a flat floor: nose ribs + cage roof touch, nothing else | yes | `Z_roof` rule, `NOSE_ROOF_CLEAR` |
| 13 | weigh the body | ~116 g | wall/roof constants, slot pitch |
| 14 | the two ruler readings the model still needs (plate top, lens centre above ground) | astra 77.8 / 132.9; fable 60 / 119 | pick the `--variant` that matches; the parts are the same except the wheel-arch cut |

## 8. What passed, what fails, what is unverified

Per-variant tables: `checks_table.md`. In short (astra / fable / roll-4):

- **Impactor sweep, pass criterion set (`dressed_bumpers_crushed`: cables dressed 11 mm inside, bars crushed 5 mm, hull 1 mm)**:
  63 of 64 cases pass in every variant. The one that does not is the 40 mm sphere arriving 60 deg from above onto the mouth: 8.6 / 8.9 /
  8.8 mm effective (astra / fable / roll-4) against the 10 mm I assigned to every "roof" direction; it passes the 5 mm front rule. It is a
  geometric limit of a mouth on the +5 deg cone (the cone's upper boundary at the sphere's resting position is 25 mm above its centre, so
  no bar outside the cone can shadow it; LOG r4/r5). Next tightest: the sphere on the mouth head-on / +-45 deg / +-20 deg pitch, 5.7-6.4 mm
  effective against 5 (the analytic optimum of LOG step 3), and roof-family spheres grazing the left wall, 10.4-11 against 10.
  Set `ribbon_dressed` (bars at first contact, 5 mm subtracted): 0 failures in all three variants.
- **As modelled (`as_modelled` set)**: FAILS in 14 / 13 / 14 of 64 cases because the model routes the CSI ribbon's second leg 10.7 mm outside the plate
  edge (y 47..64.5 at x 100..120) and over the taper wall line, the VIN pigtail to y 54 and the steering lead behind the rear wall. Those are
  the model designer's unphotographed routes, not measurements; they cannot stay there with any body that stays inboard of the tyres
  (the wall would have to be at |y| 68, inside the front tyre's swing). They are checklist item 8.
- **FOV**: 0 body points inside FOV + 5 deg, min margin exactly 5.0 deg (the mouth lips sit on the margin cone by construction); the POV
  renders at 120 x 80 and 130 x 90 show nothing of the body.
- **Access**: USB/RJ45 window free except the 3 mm bar between USB3 and RJ45 (83 %); USB-C/HDMI/audio 100 %; SD 100 % through the notch;
  switch/battery 100 % (below the plate); GPIO 50 % through the roof lattice (cage off for anything real).
- **Steering/suspension**: 9.2 / 7.1 / 10.0 mm (astra / fable / roll-4) from the swept tyre envelope (25 deg, +15/-10) to the body;
  shocks/towers 19 / 13 / 18 mm.
- **Ground clearance**: the body's lowest point is the left keeper's lip at z 65.3 (astra) / 48.4 (fable); the chassis itself is at 19 (arms).
- **Mass, common basis (the cross-review's method: 0.4 line, 4 perimeters, 0.2 layers, 4+4 skins, 20 % infill, PETG 1.27 for every part
  including the bars, + 11.44 g hardware; `verify_exports.py` reproduces it in numpy from the STL files)**: astra **129.0 g** (printed 117.6:
  cage 56.3, nose 39.0, bars 6.4 + 9.7, keepers 5.3 + 1.7), fable 125.3, roll-4 128.3. My earlier figure (116-120 g) counted the bars as TPU
  at 45 % and no hardware; the common basis is the one to compare with Astra's design. CoG at x ~147 (ahead of mid-wheelbase 78), z ~119:
  high and forward, because the camera is. The 120 g target is missed by 9 g on the common basis.
- **Export defect found by the cross-review and fixed**: the first delivery's STL files were 84-byte empty headers. Root cause: the parts
  were hidden in the viewport before export (`hide_viewport` is inherited by the copies, so `select_set` did nothing and the selection-based
  `wm.stl_export` wrote zero triangles; the body-only GLB was empty for the same reason). The builder now writes binary STLs directly from
  the mesh data (`write_stl`) and makes the on-car copies visible before the GLB export. Two more defects from the same review are fixed:
  the bars were exported standing on end (print = (Y, Z, X) now puts the mounting face on the bed), and the NOSE had non-manifold edges
  where a nose-roof slot row ended exactly on the bumper bosses' rear plane and where the bosses overlapped the roof ribs (slots now stop
  4 mm short, bosses moved to |Y| 12). `verify_exports.py` checks every STL without Blender (size, triangles, watertightness by edge
  pairing, volume vs checks.json, bbox vs 180, bed-contact orientation, common-basis mass) and writes `verify_exports.log`: astra and fable
  parts all watertight; the roll-4 NOSE mesh still carries 16 unpaired edges from its booleans (same geometry as astra's by construction:
  print the astra files).
- **Model inconsistencies surfaced**: fable set: the motor can stands 7 mm through the 60 mm plate (the model's own dispute, README v3), so
  the cage's rear foot "touches" it (0.0 mm) and the keeper lip sits 2 mm from the battery connector; roll-4: nothing.
- **Bed**: every part fits 180^3 (cage 135 x 130 x 75, nose 91 x 94 x 80, bars 58 x 11/19 x 12.5, keepers 86/40 x 18 x 7.4/2.4; STL files
  159 / 113 / 49 / 49 / 22 / 20 kB, 3186 / 2256 / 972 / 980 / 448 / 404 triangles). A 250 mm bed could print cage + nose as one part.
- **Clearance of the rigid fragile parts to the shell (as modelled)**: Pi standoffs 5.1 (the foot gusset), Pi PCB 7.2, HAT 8.7, lens barrel
  9.1 (the mouth lips), camera board 14; everything else > 10. Cables as modelled: 0 (see above).
- **Walls**: p20 thickness 1.58 (the 1.6 walls); the 'min' values are slivers at hole rims / lips, not design thinness. Overhangs > 55 deg:
  the bridge sills listed in 6 and the two 0.9 mm shoulder ledges; nothing else.
- **Not verified**: anything against the real car (no photo of the installed stack, the camera x/z and the plate height are disputed:
  QUESTIONS 8o); the bars' crush force (no test); the cage's stiffness under a real 3 m/s hit (no FEA; the plate's 4 mm PLA is the weak
  link of the whole deck, body or not); the fable variant's tub (its rail is at 50: the keepers clear it only because they are outboard of
  the tub wall, |y| >= 47.75 vs 40.2); the real FOV; the slicer's bridge quality on the 33 mm port-window sill.

## 9. Files (all under `out_bodywork/`)

- `build_bodywork.py` (main), `bodywork_params.py` (every constant, tagged), `bodywork_csg.py` (boolean toolkit), `bodywork_checks.py`
  (checks + renders), `make_report.py` (-> `checks_table.md`), `dump_scene.py` / `dump_cables.py` (model inspection, read-only).
- astra: `bodywork.blend`, `stl/{CAGE,NOSE,BUMPER_LOWER,BUMPER_UPPER,KEEPER_L,KEEPER_R}.stl` (print orientation, mm; verified by `verify_exports.py` -> `verify_exports.log`; `renders/stl_parts_check.png` is a render of the imported STL files),
  `bodywork_only.glb`, `bodywork_assembly.glb` (body + car visual), `bodywork_on_car_mm.stl` (body + car collision compound, vehicle frame),
  `checks.json`, `renders/` (hero_front34, front_ortho_mouth, camera_pov_fov, camera_pov_fov_plus_margin, rear34_right, top_ortho,
  side_ortho_left, section_y0_through_pi_and_camera, section_y-15_through_pi_standoffs, exploded, sweep_worst_*, sweep_front_front).
- `variant_fable/`, `variant_roll4/`: the same set (renders: hero, front, pov, section, sweep).
- `scene/`: the model dumps used to derive the design. `LOG.md`: the step log.

Rebuild: `./run_blender.sh out_bodywork/build_bodywork.py -- --variant astra|fable|roll4 [--no-render] [--no-checks]`, then
`python3 out_bodywork/make_report.py`.
