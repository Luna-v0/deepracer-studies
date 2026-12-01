# PiRacer protective bodywork, styled pass (`styled_v1`, Fable, 2026-11-04)

Same protection logic as the merged spec (REVIEW.md section 4) and merged_v1, re-drawn as one clean shell with designed cooling.
Numbers in this file: `checks_table.md` (my harness, 64-case sweep, 4 cable sets, three car variants) and `astra_harness/summary.json`
(Astra's trajectory harness as a second opinion). Tags: CAD/harness = geometric screens of the model, not tests on the real car;
ESTIMATE where marked. Nothing here is verified against the real chassis (section 8).

## 1. Concept and why it looks the way it does

Three silhouette studies (`renders/concepts_sheet.png`): A facet (45-degree chamfer rails, flat cage roof, S-ramp hood inside the nose part),
B soft (9 mm chamfers, radius look), C wedge (hood ramp from the taper start). A was developed: its cage roof stays flat (the bed face when the
cage prints roof-down, and the full honeycomb area), its 45-degree facets print without support in every part's orientation, and it matches
the faceted FOV mouth. B eats the roof flat and the inner corner the cable loops need (y + z < 121.5 at the cage roof edge) and reads blobby;
C is sleeker but needs the cage/nose split at X 60, which cuts the roof honeycomb to 68 mm of length (-37 % exhaust area).

What the shell is (body frame B: plate top centre, X forward, Y left, Z up, mm):
- One lofted hull (`styled_geom.py`): cross-sections every 2.5 mm, half width smoothstep from the cage (W_out 58.4) to the nose (33.2) over
  X 60..135, roof smoothstep from 71.4 to 90.7 over X 100..135 (inside the nose part only), 45-degree chamfers of 5 mm on the roof edges and on
  both ends; the chamfer band is a 2.4 mm rail. No visible lattice: the walls are 1.6 mm panels stiffened every 10.5 mm by the louvre lips.
- Vents are the design: five louvre rows on every flank at the same heights (B Z 11..19, 21.5..29.5, 32..40, 42.5..50.5, 53..61; 8 mm
  openings raked 45 degrees down-and-out, a 2 mm lip over each), continuous across the cage/nose shut line; a hexagonal honeycomb on the
  cage roof (9 mm across flats, 2.2 mm webs, 74 cells); three raked louvre rows on the rear wall. The port window, the rear port slots,
  the SD notch and the two rear foot arches are unchanged from merged_v1.
- Two-tone: body colour PETG for CAGE, NOSE and the two keepers; the accent colour (orange in the renders, matte) for the SACRIFICIAL set
  that a crash costs: FACE (front wall + mouth + 10 mm sleeve) and the two bars (chin wedge + brow). The face sleeve is flush with the nose
  skin (the nose steps in under it), so the only shut lines are the two transverse seams at X 100 and X 143.
- Fasteners: 4 nylon M3 thumb screws under the plate edge (keepers), 2 nylon M3 thumb screws through the sleeve sides into bosses on the
  nose tongue (face), 2 steel M3 down through the cage roof into the tongue (counterbored), 4 steel M3 from BEHIND the face wall into
  inserts in the bars: nothing on the front, no holes on the bars.
- Cable retention: 5 pairs of 3.2 mm cable-tie slots at the cage foot (left X -20, 2, 50; right -20, -12) and one pair per nose flank:
  the ribbon on edge along the left strip, the ESC lead and the VIN pigtail are tied to the wall (section 4).

Protection logic kept from the merged spec: front wall 11 mm ahead of the lens with the mouth cut to FOV + 5 degrees (now from an origin
0.5 mm behind the barrel front), replaceable FACE on a 10 mm sleeve/tongue, two sacrificial bars 15 mm proud (crushed 5 in the pass set),
roof 2.4 at 20 mm above the stack's rigid top (37 above the HAT PCB) and 3 above the cable loops, plate-edge keepers, nothing below the plate
but the keepers, 180 mm bed, M3 only, tool-free removal (6 thumb screws), ports and SD reachable, strict steering/suspension envelope.

## 2. Heat design (`heat.md`, `heat.json`; ESTIMATE)

Path: cool air in through the two lower louvre rows on both flanks (B Z 11..30 = the Pi PCB (8..9.6), the SoC heatsink (11..19) and the
19 mm Pi/HAT gap), across the heatsink under the HAT, up both sides of the stack (10-18 mm between the stack edge and the wall) and through
the HAT's edges into the 20 mm plenum over the stack, out through the roof honeycomb (61.7 cm2), the upper three louvre rows and the rear
louvres. `renders/section_x_cooler_airflow.png` is the transverse section through the cooler with the arrows.
The model's cooler is a 20 x 20 x 7 passive heatsink UNDER the HAT with 10.3 mm to the HAT (the yaml: "the recommended active cooler is not
modelled"): no shell can give "12 mm free above the cooler" while the HAT sits on the stacking header; the shell leaves all four HAT edges open.
Areas (face / throat): see `checks_table.md` "styled_v1 extras"; targets total >= 232, intake >= 60, exhaust >= 60.
Lumped estimate (heat.md): inside-air rise, vent flow and SoC temperature for open air / shell standing / shell moving / solid shell,
+-10 K; the measurement protocol (10 min load, `vcgencmd measure_temp`, shell on/off/roof taped) decides.

## 3. What changed vs merged_v1

| | merged_v1 | styled_v1 |
|---|---|---|
| hull | extruded prisms, square edges, 9 x 28 slot lattice everywhere | lofted shell, 5 mm chamfer rails, smooth hood, louvres + honeycomb |
| nose walls / face / roof | 2.0 / 3.2 / 2.4 | 2.4 / 3.2 / 2.4 (+ 2.4 chamfer rails) |
| face sleeve | 2 mm step proud of the nose | flush (nose zone +1.8 mm per side and on the roof: NOSE_WALL_GAP 3.8, NOSE_ROOF_CLEAR 6.8) |
| face screws | 2 steel from the front, visible | 2 nylon thumb screws through the sleeve sides |
| bar screws | 4 from the front, counterbored in the bars | 4 from behind the face wall into inserts in the bars (hidden) |
| chin bar | flat 11 mm bar | wedge with the FOV cone as its top (full height at the face, 9.6 mm at the tip) |
| bars proud | 12 | 15 (crushed 10 in the pass set) |
| mouth origin | barrel front | 0.5 mm behind the barrel front (half way to Astra's nominal origin) |
| motion screen | 25 deg lock, +15/-10, model tyre | 35 deg, +15/-10, tyres +3.2 mm per side, arch margin 5, wall edge = shock top + 16 |
| wall lower edge (mid / nose, B) | -2.7 / 4.0 | derived per variant (astra 8.3 / 8.3) |
| nose roof slots | 1682 mm2 over the camera | none (solid hood; camera protection, cleaner) |
| cable sets in the sweep | as modelled, deletion filter, crushed | + re-dressed ROUTES as strips/tubes, cable rule tallied |
| cable retention | none | 6 pairs of tie slots |
| nose mesh | boolean split (open) | bmesh bisect + cap (closed) |
| keeper L print | lip down (web suspended) | lip up |

## 4. Cable routes the user must keep (B frame, mm; ESTIMATE; `checks_table.md` lists the polylines)

The model routes the ribbon's leg at y 64.5 (outside the plate edge), the ESC lead flat under the foot flange, the three steering leads
at X -33.5 (inside the rear wall) and the VIN pigtail at y 52.9: all cross the shell. Re-dressed:
1. CSI ribbon: out of the Pi connector, flat under the HAT to the Pi's left edge, fold down, then ON EDGE (vertical, 16 mm tall, z 2..18)
   along the left plate strip at y 49.3, tied at the three left tie-slot pairs, diagonal inboard over the bracket from X 54 to the model's own
   centreline climb (X >= 125) into the FFC connector. Keep it >= 6 mm inside the wall and never over the plate edge.
2. ESC lead (PWM0): up through the front-left plate slot, ON EDGE along the strip at y 47 (inboard of the ribbon), rearward, climb behind
   the stack at y 44 to the HAT plug. Not flat on the strip (the 4.5 mm strip beside the HAT cannot take a 6.4 mm flat lead under the flange).
3. Steering leads (PWM1): up through the rear-right plate slot, forward through the right rear foot arch, run behind the stack at X -19
   (11 mm ahead of the rear wall), up to the HAT plug.
4. VIN pigtail: forward run at y 47, 3 mm above the HAT (inboard of y 48).
5. Everything else as modelled; the tail-LED jumpers through the rear-wall slot (Y 0..30, Z 38..57).

## 5. BOM

| item | qty | where |
|---|---|---|
| CAGE (PETG, body colour) | 1 | `stl/CAGE.stl` |
| NOSE (PETG, body colour) | 1 | `stl/NOSE.stl` |
| FACE (PETG, accent, matte) | 1 | `stl/FACE.stl` |
| BUMPER_LOWER (chin) / BUMPER_UPPER (brow): PETG accent with crush slots, or TPU 95A | 1 + 1 | `stl/BUMPER_*.stl` |
| KEEPER_L / KEEPER_R (PETG) | 1 + 1 | `stl/KEEPER_*.stl` |
| M3 heat-set insert, M3 x 5.7 (OD 4.6) | 12 | 4 cage foot bosses, 2 tongue bosses, 2 face bosses (nose tongue), 4 bars |
| M3 x 14 nylon thumb screw | 4 | keepers (from below the plate) |
| M3 x 10 nylon thumb screw | 2 | face, through the sleeve sides |
| M3 x 8 socket cap, steel | 2 + 4 | cage roof -> tongue (counterbored); bars from behind the face wall |
| cable ties 2.5 mm | 6-8 | tie slots |
| 2.5 mm hex key | 1 | only for the 6 steel screws (assembly), never for removal |

## 6. Print and assembly

Settings assumed: 0.4 nozzle, 0.2 layers, 4 perimeters, 4 + 4 skins, 20 % infill (the common mass basis), PETG, no supports. Two 180 x 180
plates (`renders/print_plates.png`): plate 1 = CAGE (roof/honeycomb on the bed) + both keepers; plate 2 = NOSE (tongue end on the bed, brim),
FACE (front face on the bed), both bars (mounting face on the bed). The STLs are already in print orientation (verified by
`../verify_exports.py styled_v1`: closed, flat face down, volumes agree with the scene).
Bridges left to the slicer: the port-window sills (33 and 17 mm), the rear port slots (8-25 mm), the jumper slot (30 mm), the tie slots (3.2 mm).
Assembly: (1) heat-set the 12 inserts (4 cage foot bosses from below, 2 tongue bosses from the tongue's top, 2 face bosses from outside the nose
tongue, 4 in the bars' rear faces). (2) Bars onto the FACE: 4 x M3 x 8 from behind the face wall. (3) NOSE tongue into the CAGE: 2 x M3 x 8 down
through the roof. (4) FACE sleeve over the nose tongue: 2 thumb screws through the sleeve sides. (5) Dress the cables as in section 4, tie them.
(6) Lower the body over the stack (foot on the plate's side strips, rear wall on the plate behind the stack, nose 2 mm clear of the upright).
(7) Keepers under the plate edge, 4 thumb screws up into the bosses. Removal: 4 thumb screws, lift straight up (about 1 minute, no tool).
A crash: 2 thumb screws, pull the face forward with its bars, fit a spare face.

## 7. Fit-check checklist after the first print (extends merged_v1's)

| # | measure | expected | if not |
|---|---|---|---|
| 1 | lens front to the inside of the face wall, through the mouth | 7.8 (astra) | `FRONT_WALL_AHEAD_OF_LENS`, or `camera_x` in the model |
| 2 | camera running: no lip in the image at full FOV; then tilt the car +-3 deg | nothing visible | the real FOV / lens height differ: measure them, rebuild (the mouth follows the model) |
| 3 | cage foot flat on both plate strips, 0.3 gap; keepers pinch the plate | yes | `FOOT_GAP`, `PLATE_T`, `PRINT_HOLE_COMP` |
| 4 | nose walls to the upright, both sides, and the roof above it | 2.0 / 5.4 (tongue zone), 3.8 / 6.8 elsewhere | `NOSE_WALL_GAP`, `NOSE_ROOF_CLEAR` |
| 5 | face sleeve slides over the nose tongue, 0.2 slip, flush outside | flush | `SLIP`, `SLEEVE_T` |
| 6 | ribbon on edge at y 49.3 clears the flange (1.4) and the standoffs (4); ESC lead on edge at y 47 | yes | re-dress; if the ribbon cannot stand on edge, move the three left tie slots and widen `FLANGE_IN` to 7 |
| 7 | leads behind the stack >= 11 mm ahead of the rear wall; VIN pigtail inboard of y 48 | yes | re-dress |
| 8 | wheels at full lock + full bump: tyre and shock top to the mid-section wall edge | >= 5 | `STEERING_LOCK_DEG`, `WHEEL_BUMP`, `TYRE_WIDEN`, `SHOCK_CLEAR` |
| 9 | louvre lips: none broken off the print, 2 mm proud | yes | `LOUVRE_LIP_T`, `LOUVRE_PROUD` |
| 10 | roof honeycomb: a 40 mm ball on the roof touches webs only | yes | `HEX_A` |
| 11 | thumb screws: face screws reachable with the bars fitted; keeper screws from below | yes | `FACE_SCREW_Z`, `KEEPER_X` |
| 12 | weigh the printed set and the hardware | see checks_table.md common basis | wall constants, louvre pitch |
| 13 | thermal run (heat.md protocol): shell on vs off, 10 min load | penalty <= 12 K, no throttling | active cooler first, then open the nose rockers |
| 14 | the two ruler readings the model still needs (plate top, lens centre above ground) | astra 77.8 / 132.9; fable 60 / 119 | pick the `--variant` that matches |

## 8. What passed, what fails, what is unverified (astra / fable / roll-4 car variants; `checks_table.md`)

Passed (CAD/harness screens of the model):
- Impactor sweep, pass criterion (cables dressed, bars crushed 5 mm): 64 / 64 on all three variants (min effective 5.26 / 5.50 / 6.07 mm; the
  worst case is the 40 mm sphere straight or 20 degrees from above onto the mouth lips). merged_v1: 63 / 64 (roof-pitch sphere 8.8 < 10). The same 64 cases
  with the re-dressed ROUTES swept as strips/tubes (no point deletion): 64 / 64.
- FOV: 0 points inside FOV + 5 degrees from the barrel front (margin 5.37) and from 0.5 mm behind it (5.00); the camera POV renders show no lip.
- Ports: USB/RJ45 window 1.0 (merged 0.83), USB-C / HDMI / audio 1.0, SD 0.78 (tweezers through the notch), GPIO 0.75 through the honeycomb
  (merged 0.0); switch and battery connector untouched (nothing below the plate).
- Steering/suspension, strict (35 deg lock, +15/-10, tyres +3.2 mm per side, rear tyres in bump): 8.2 / 4.5 / 8.8 mm to the tyres (the fable car's
  rear-left tyre at +15 bump vs the left keeper misses the 5 mm rule by 0.5; that car has the disputed 60 mm plate), 27 / 25 / 27 to the shocks and towers; Astra's conservative screen: 4.6 / -0.04 / 4.1 mm (the fable car's rear-left tyre at full bump vs the keeper, after their 5 mm
  allowance; sampled 4.96).
- All 7 parts closed manifolds in the scene on all three variants (bisect splits); in the exported float32 STLs 20 of 21 are watertight (the roll-4
  CAGE has 1 unshared edge after welding); all within 180 mm, volumes agree with the scene (`verify_exports.log`); the NOSE stands on its tongue ring
  (bed contact 4 % of its footprint: print it with a brim); two plates.
- Tool-free removal: 4 keeper thumb screws; the face: 2 thumb screws.

Fails or misses (stated, not hidden):
- Mass on the common basis: 149.0 / 141.0 / 150.4 g including 11.44 g hardware (solid-basis 147.6 / 138.4 / 148.7): over the 120 g target by
  29 g and 4 g UNDER merged_v1's 152.8. Where the grams are (astra, common basis): cage 63, nose 32, face 21, bars 10 + 7, keepers 7, hardware 11.
- Vent area (face / throat): 221 / 183 cm2 total (target 232), intake 54.5 / 43 (target 60), exhaust 167 / 140 (target 60). The intake rows are
  bounded by the geometry at Pi level (the flanks between the flange and the HAT are ~20 mm tall); the fable car loses its first row to the wheel
  arch (199 / 35 cm2). Heat ESTIMATE: SoC +13 K over open air standing, +3 K at 2 m/s (open-air 61 C -> 74 / 64 C at 25 C ambient).
- Optics: the 5 degree reserve holds from the barrel front and 0.5 mm behind it; at Astra's nominal origin (1 mm back) it is 3.8 degrees, 1.3 at
  2 mm, -1.1 at 3 mm; +-3 mm of lens height gives 2.0 / -4.9 degrees, +-3 degrees of pitch 3.6 / 2.4. More reserve means a taller mouth and the
  sphere rule fails (every mm of origin set-back costs ~1.3 mm of sphere margin); the real FOV / pupil position must be measured.
- Astra's harness (second opinion, as-modelled cables, bodywork-only credit): failed paths 4461 / 3772 / 4869 (my first design 4310 / 3615 /
  4747: the strict-motion wall edges, 11 mm higher, expose the lower leads to paths the tyres would stop), dressed 2306 / 1897 / 3148 (was
  2661 / 2031 / 3073), camera-only 8 / 5 / 11 (was 5 / 3 / 5: the mouth is 1.1 mm taller), its FOV sample bound -5.8 degrees (its conservative
  sampler; the exact margins are above), broad-wall families fail as before (the tub, the tail LED and the lower leads are outside this shell by
  design), HAT static bound 0.0 with a 10.5 mm sample gap (its inside-test heuristic on a louvred wall).
- As-modelled cables: 14 / 64 fail because the model's ribbon and four leads run through the shell; the re-dressed routes (section 4) are what the
  user must install. Two cable-rule cases remain on the upside-down pitched planes (tail-LED jumpers / rear leads, 4.2-4.9 mm): outside the shell.
- Lens-height endpoints (111 / 136 mm): -40 / -5.5 degrees: the mouth follows the modelled lens; a different real height is a rebuild.
- The fable car (plate 18 mm lower) also interferes with the motor can in the model itself (model inconsistency, as in merged_v1).

Unverified: strength (no force-stroke for the bars, lips, honeycomb webs, tongue screws; the 1 mm hull / 5 mm bar deflections are stated
assumptions), cooling (estimate only), the real cable routes, plate/pin fit, the camera's real FOV and pupil, the printed mass. Not done
(scoped out, section 1): lower side guards and a rear LED guard (Astra's MERGE_SPEC).

## 9. Files

`build_styled.py` (build, checks, renders; `--concepts` for the studies), `styled_geom.py` (loft/louvre/honeycomb helpers), `heat.py` -> `heat.md`,
`heat.json`, `report_styled.py` -> `checks_table.md`, `run_all.sh` (the chain), `astra_harness/run_styled_checks.py` (+ `checks/`, `trajectories/`,
`summary.json`), `bodywork.blend`, `stl/*.stl`, `bodywork_only.glb`, `bodywork_assembly.glb`, `bodywork_on_car_mm.stl`, `geometry_vehicle_mm.json`,
`checks.json`, `variant_fable/`, `variant_roll4/`, `renders/` (hero_front34, front_ortho, rear34_right, rear_ortho, top_ortho, side_ortho_left,
exploded, section_x_cooler_airflow, section_y0_pi_camera, print_plates, camera_pov_*, sweep_*, concepts_sheet), `LOG.md`.
