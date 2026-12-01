# styled_v1 log (Fable, 2026-11-03 night) — styling pass on the merged bodywork: same protection logic, clean shell, designed cooling

Rules: write only here (`out_bodywork/styled_v1/`); `merged_v1/` and `review/` are read-only; no network, no commits.
Baseline read from `merged_v1/` at 22:21 (its roll-4 and m2 runs look broken: NOSE volume 7.5 cm3 instead of 28, 13 sweep "fails" at
-0.0 mm; the m1 astra table is the whole one). Side-by-side uses the m1 astra numbers and says so.

## 1. What is wrong with merged_v1's look (from its renders)
- The hull reads as a cage: raw 9 x 28 mm slot lattice on every face, 2.5-3 mm bars facing the viewer, no edge treatment.
- Two orange bricks bolted to a grey box; the FACE sleeve is a 2 mm step proud of the nose; the keeper bosses are lumps.
- Front: a tall grey wall with a trapezoid hole; the nose hood is a kinked ramp (27 deg) over the cage roof.
- Renders on a dark wood table, no studio.

## 2. Design intent for styled_v1 (decisions, all cheap to reverse)
- One lofted shell (cross-sections lofted along X) instead of extruded prisms: rounded plan corners (R 6), 45-deg roof chamfers
  (printable roof-down), a smooth S-ramp hood from the cage roof to the nose roof inside the nose part only (the cage roof stays flat = bed face).
- Vents are designed: horizontal LOUVRES on all flanks (slats raked 40 deg down-and-out, 7 mm face opening, bands aligned to the body line),
  a HEXAGONAL honeycomb on the cage roof (8 mm across flats, 2.6 mm webs) and the rear wall upper louvres. Intake = low louvre bands at Pi
  level; exhaust = roof honeycomb + upper bands + rear.
- Fasteners: 6 nylon M3 thumb screws on the flanks (4 keepers + 2 face-to-nose through the sleeve sides), bars screwed from BEHIND the
  face wall (no holes on the front), 2 steel M3 down through the cage roof into the nose tongue (as merged).
- Face sleeve flush with the nose skin: the nose zone grows 1.8 mm per side / on the roof (NOSE_WALL_GAP 3.8, NOSE_ROOF_CLEAR 6.8) so the
  tongue under the sleeve keeps the merged 2 / 5 mm gaps to the upright.
- Two-tone: body colour PETG (light grey in the renders), accent (orange) for the FACE + both bars + keepers = the sacrificial/replaceable set.

## 3. Steps
- 22:40 read BRIEF, REVIEW.md s.4, merged_v1 renders/checks/LOG, the harness. Started this log.

## 4. New input (2026-11-04 morning): Astra's cross-review of my design + acceptance rules (manager)
Read: /mnt/hd/Repos/maintenance/dissertation/physical-pi-car/reports/2026-11-03-bodywork-cross-review-astra-on-fable.md, astra
review/{REPORT,MERGE_SPEC,PROTOCOL}.md, run_checks.py, common.py. What styled_v1 does about each point (decisions, cheap to reverse):
- Cables: the model's ribbon leg (y 64.5), ESC lead (flat on the 4.5 mm plate strip, under the foot flange), 3 steering leads (behind the
  stack at X -33.5, through the rear wall) and the VIN pigtail (y 52.9) cross the shell. styled_v1 (a) defines RE-DRESSED ROUTES as explicit
  polylines in B (tagged ESTIMATE; same endpoints; ESC lead on edge along the strip, steering leads 11 mm ahead of the rear wall, ribbon
  flat on the plate's left strip inside the wall then diagonal to the bracket, VIN pigtail inboard of y 48) and sweeps them as tubes in a
  fourth set `redressed_routes` (no point deletion); (b) adds 6 cable-tie anchor slots (retention) at the foot of the walls; (c) lists
  the routes the user must keep in README. The as-modelled and the deletion-filter sets stay in the table (nothing hidden).
- Optics: Astra's "nominal origin" sits ~1 mm behind my barrel-front apex. The mouth is now cut from an origin PUPIL_BACK = 1.0 mm behind
  the barrel front, so the +5 deg margin holds at both origins. More reserve (+-3 deg pitch / +-3 mm height) would need a ~35 mm tall
  mouth at 11 mm lead, which lets a 40 mm sphere within ~1 mm of the lens: incompatible with the brief's sphere rule at the 120x80 fallback
  FOV. Reported as a sensitivity table (deg per mm / per deg) instead; the real fix is the measured FOV (CM2 62x49 would end the conflict).
- Motion: Astra screens 35 deg lock, +12/-8, 27 mm tyres, 3 mm lateral allowance, inflated shock AABBs; mine was 25 deg, +15/-10, model tyre
  width. styled_v1 derives the wall lower edges from the STRICT union: 35 deg, +15/-10, tyres widened 3.2 mm per side, arch margin 5 mm,
  wall lower edge >= shock/tower AABB top + 8 mm (5 + 3 inflation). Both envelopes reported.
- Nose manifold: cage/nose/face splits use bodywork_csg.plane_split_x (bmesh bisect + capped cut), no box booleans.
- Loaded sections: roof 2.4 with 2.4 hex webs, 45-deg chamfer rails 2.4 thick, nose walls 2.4, face 3.2, foot flange 2.4; cage flank
  panels 1.6 stiffened by the louvre lips (1.4 mm stringers every 11 mm). Keeper L printed lip-up (web on the bed).
- Lower side / rear guards (Astra MERGE_SPEC): NOT added. Inboard of the tyres a guard sits in the 35-deg tyre swing; outboard it needs a
  chassis attachment the brief forbids; +12-18 g on a design already over 120 g. The rear LED/leads stay unprotected (stated).
- Mass: reported on the common basis (voxel method, + 11.44 g hw) for every variant; no 45 % bar factor in the headline number.
- Acceptance: my harness (64 cases, 4 sets) AND a copy of Astra's trajectory harness (astra_harness/ here, reads Astra's folder read-only)
  on the styled geometry, side by side in checks_table.md.
- 10:20 concept studies rendered (renders/concepts_sheet.png: A facet / B soft / C wedge, outer solids only). PICK: A. Reasons: the cage
  roof stays flat (bed face, roof-down print) and keeps the full honeycomb area; B's 9 mm chamfers eat the roof flat and the inner corner
  (cable loops at y 54 / z 66 need y+z < 121.5) and read blobby; C (ramp from the taper start) is sleeker but needs the cage/nose split at
  X 60, which cuts the roof honeycomb to 68 mm of length (-37 % exhaust area). First renders were over-exposed (lights x4): fixed energies.
- 10:55 s1 (astra, first full build): all 7 parts closed manifolds (plane_split_x), cage 56.7 cm3, nose 26.3, face 21.4, bars 5.2/7.6,
  keepers 4.9/1.7 (solid 148 g). Sweep (dressed, crushed): 2/64 fail: front_down20 sphere 4.64 (<5) and roof_pitch30_nose 8.34 (<10),
  both through the mouth, which PUPIL_BACK 1.0 made 30.1 mm tall (merged 27.9). FOV margin at the barrel front 6.59 deg. Vent 210 cm2 face
  (intake 52.7): below the 232/60 targets. Crash in my cable-rule tally (edge cases carry no cable distance) before the renders.
  Astra's motion screen: the front shock top eye (vehicle z 68.4, B -10.3) is inflated by +12 bump -> B +1.7 > my taper wall edge 0.28.
  s2 changes: PUPIL_BACK 0.5, BUMPER_PROUD 15, wall edge = shock/tower top + 16, louvre pitch 10.5 from Z0 11 (per variant MID+3),
  honeycomb web 2.2 / half width 47.5, tally fixed.
- 11:40 s2 look build (no checks) LOOKED AT hero/front/rear/section/exploded/plates: the shell now reads as one body (gills + honeycomb
  roof + visor face + chin wedge). Fixes: exposure -0.9 and a mid-grey body (was washed out), keepers in body colour (they are not
  sacrificial; the orange strips under the plate read as loose planks), chin bar = FOV-sloped wedge (a 15-proud flat bar under the 60-deg
  cone bottom was 5 mm tall and collapsed in CSG). Kept: visor opening, continuous louvre rows across the shut line, flush face sleeve.
- 12:10 s2 (astra, full): dressed+crushed sweep 64/64 PASS (min 5.24: front_down20 sphere on the lips; merged_v1 had 63/64), FOV 5.37 deg
  at the barrel front / 5.0 at 0.5 mm back / -1.13 at 3 mm back; lens +-3 mm: 2.0 / -5.0 deg; pitch +-3 deg: 3.5 / 2.4. Ports usb 1.0
  (was 0.83), sd 0.78, gpio 0.75. Tyre envelope (35 deg, +15/-10, +3.2 width) 9.6 mm, shocks 27 mm. Vent 219.5 face / 182 throat
  (intake 52.7 / exhaust 167). Mass solid 144.9 g. Re-dressed routes WRONG in s2 (ribbon picked the outboard leg; a 17 mm tube for a
  flat ribbon dips under the plate; ESC/steering entry points off): rewritten as a 16 mm STRIP (5 parallel tubes, per-vertex plane
  normals) on edge along the left strip at y 49.3, ESC lead on edge at y 47 through the front-left slot, steering leads through the
  rear-right slot and the rear foot arch. Print audit: lips 1.4 vertical = 1.0 perpendicular (thin): LIP_T 2.0. Louvres start 2 mm
  behind the rear chamfer and a short rows-1/2 piece behind the port window. Renders still washed out: world 0.35, exposure -1.0.
  s3 chain launched (run_all.sh): astra full -> fable -> roll4 -> Astra harness x3 -> verify_exports -> heat -> report.
- 13:20 s3 results folded: common-basis mass astra 148.3 g (merged_v1 152.8), fable 144.0, roll4 150.2. Heat (ESTIMATE): inside air +7.8 K
  standing / +2.9 K at 2 m/s; SoC 61 C open air -> 74 C in the shell standing, 64 C moving; solid shell would be +13.6 K air alone.
  Astra's harness on s3: failed paths 4461 / 3772 / 4869 (my first design 4310 / 3615 / 4747: more, because the strict-motion wall edges
  expose the lower leads to paths that credit no tyre), dressed 2306 / 1906 / 3148 (was 2661 / 2031 / 3073), camera-only 8 / 5 / 11
  (was 5 / 3 / 5: the mouth is 1.1 mm taller), conservative motion 4.56 / -0.04 (rear-left tyre at full bump vs the keeper, fable car
  only) / 4.09 (was 0 / -1.94 / 0), FOV sample bound -5.8 deg (their conservative sampler; my exact margins: 5.37 barrel front, 5.0 at
  0.5 mm back, Astra's 1 mm origin added to fov_origins for s4), HAT static bound 0.0 with a 10.5 mm sample gap (their inside-test
  heuristic on a louvred wall; the HAT is 10.5 mm from the wall). My rear tyres added to the strict envelope (bump/droop).
- 13:50 s4: all three variants 64/64 in the pass set (min 5.35 / 5.58 / 6.08), re-dressed ROUTES 64/64 (astra, fable). FOV at Astra's
  1 mm origin 3.82 deg (barrel front 5.37, 0.5 mm back 5.0): stated as is. Non-manifold leftovers: astra CAGE 5 edges where the lip
  stations (4 mm) coincided with the hull stations (2.5 mm) at X 62.6; fable/roll4 FACE 12 edges where the sleeve's bottom edge was
  coplanar with the face's bottom edge at the seam. s5: lip stations start 2.3 behind the chamfer (never on the 2.5 grid), sleeve and
  tongue2 clipped 0.3 above the nose bottom edge.
- 15:05 s5 FINAL (all variants, both harnesses, verify, heat, report): every part a closed manifold in the scene (STLs: 20/21 watertight,
  roll-4 CAGE 1 unshared edge after the float32 weld); sweep 64/64 on all three (min 5.26 / 5.50 / 6.07), re-dressed routes 64/64; FOV
  5.37 barrel front / 5.0 at 0.5 mm / 3.8 at Astra's origin; ports usb 1.0, sd 0.78, gpio 0.75; strict tyres 8.2 / 4.5 (fable rear-left
  tyre at +15 bump vs the keeper, the disputed low-plate car) / 8.8; common mass 149.0 / 141.0 / 150.4 g (merged_v1 152.8 / 146.8);
  vent 221 face / 183 throat (intake 54 / 43, exhaust 167 / 140) vs the 232 / 60 targets: intake short; heat estimate SoC +13 K standing,
  +3 K moving. Astra's harness: failed paths 4461 / 3772 / 4869 as modelled, 2306 / 1897 / 3148 dressed, camera-only 8 / 5 / 11, motion
  4.6 / -0.04 / 4.1, FOV sample bound -5.8 (its conservative sampler). Plates render labelled. README, checks_table.md, heat.md written.
  LOOKED AT (s5): hero, front, rear, top, side, exploded, section with arrows, print plates: no floating parts, no z-fighting; the chin
  wedge and the visor opening read as intended; weak point of the look: the solid orange sleeve zone of the face (no gills) is heavy.
