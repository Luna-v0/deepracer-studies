# PiRacer merged model v3 (v2 + the five leftovers of GPT-6-Astra's final audit), 2026-10-28

Same model as `tools/piracer_merged_v2/` (10-23: Astra's fitted geometry, materials and studio; Fable's part-relative cabling,
contacts, creased FFC ribbon, checks; `dispute_set` switch; `deck_roll_deg`; convex collision compound) with the five items of
Astra's independent final audit of v2 (10-27, `tools/piracer_v2_review/REPORT.md`) applied, and nothing else. `piracer_merged_v2/`
is untouched; this folder is a copy with the changes below. The v2 README's review table, "What this model does not claim",
frame/units and stage-render sections still apply; they are repeated at the end only where a number changed.

## The five fixes

| # | audit finding (v2) | what v3 does | result (out/, dispute astra, roll 0) |
|---|---|---|---|
| 1 | Five same-lead conductor pairs penetrated each other (surface gap -1.08 mm PWM0_ESC, -1.28 x3 PWM1_steering, -0.85 VIN pigtail): v2 kept each conductor's offset fixed in the vehicle frame, so wherever a lead ran parallel to the offset the conductors became collinear; v2's checker exempted same-lead pairs | `bundle()` carries a **transported cross-section**: the conductors sit at the plug's 2.54 mm row pitch along a width direction that is parallel-transported (rotation-minimising frame) from the plug, where it is the deck's fwd axis exactly (so every end still lands on its contact axis), with the width pinned at a few waypoints (`wkeys`) and a smoothstep twist between them. Three routes changed (below). The checker now tests **every same-lead pair** by exact polyline distance: touching allowed, penetration > 0.001 mm fails (`same_lead_pairs` in checks.json) | 8 same-lead pairs, **0 penetrations**, smallest same-lead surface gap **0.288 mm** (the two pigtail wires on their parallel approach to the terminal); 26/26 ends on their contact axes, lateral 0.000 |
| 2 | `Motor_lead_neg` bend radius 2.32 mm against 3.3 (1.5 x OD 2.2) | The v2 wire ended exactly where its 4.2 mm arc met the bullet axis, and the spline's end extrapolation kinked there (a 4.2 mm arc sampled through Catmull-Rom measures 2.3 at its free end whatever the step). v3: arc **4.5 mm**, sampled every 11.25 deg, and the conductor runs **2 mm into the bullet's heat-shrink along the axis** (contact: lateral 0.000, axial 2.0 within the 8 mm housing), which gives the spline its true end tangent. Approach moved from x 87.8 to 87.5 (1.3 mm from the pos lead's surface) | **3.53 mm** (>= 3.3), measured by the same circumradius screen; **23 of 23 bend radii pass** (v2: 22 of 23) |
| 3 | `dimensions.tail_led_x/z` carried (-13, 101.78) while the placed marker was at (-9.02, 105.70) | The YAML entries are now `value: null` + `derived_from`: the build places the marker (LED tip, Back-bracket CAD frame (0, -84, 30.5) mm through the deck transform, `TAIL_LED_BACK_CAD`), writes `D['tail_led_*']` from it, and every export reads that: `out/piracer_params.yaml` (resolved values), `simulator_params.yaml:tail_led_marker_m`, `checks.json:summary.tail_led_marker_mm`, the build log (`TAIL_LED_MARKER_MM`). The marker's `sd_mm` is read from the YAML sds (15/10/15) instead of being typed twice | **(-9.0231, 0.0, 105.6993) mm** at roll 0; (-9.0245, -2.4066, 105.6153) at roll 4 (it follows the deck); fable set (-15.1, 0, 86.5) |
| 4 | Exploded label "transverse on 3 of the plate's 4 holes" conflates board holes with plate holes | `EXPLODED_LABELS`: "Raspberry Pi 4B, transverse on three matching plate holes; fourth board corner on an unscrewed spacer (assumed; nominal board)" | the stage set was not re-rendered (GPU reserved); the new text was composited on v2's exploded render to check the wrap (4 lines, no overlap): `out/renders/stage_2_exploded_labelled_v3text_on_v2render.png` |
| 5 | Collision STL: 50 closed surfaces but 49 vertex-connected components (`COLLISION_battery` and `COLLISION_esc` shared one exact vertex at (98, 6.5, 25.26) mm); v2 reported "49 shells" | The ESC piece is 0.02 mm longer toward the battery (its rear face 0.02 mm inside the battery box, far face unchanged): no shared vertex, the compound only grows (conservative). `verify_collision_stl()` now reports both numbers: `surface_shells_edge_connected` (face adjacency through edges) and `vertex_connected_components`, plus `shells_sharing_a_vertex`; `pass` requires none | **50 surface shells / 50 vertex-connected components / 0 shared vertices**, 0 non-manifold edges, all 50 volumes positive, width = overall width |

### The three re-routed leads (fix 1; every route on the deck is still an assumption, unphotographed)

- **PWM0_ESC_lead** (brown GND / orange signal at the ch0 plug's 2.54 mm rows): up through the front-left slot (width 25 deg across
  the 7.5 mm slot, 0.8 mm margins), flatwise exit arc (R 5) rearward, S-turn (R 12 / R 10.3) onto the plate's left strip at
  x_plate **-48.8**, lying flat (conductors at -51.3 and -46.3, 2.5 mm above the plate; the ribbon's leg 2 at h 4 and its descent
  sheet pass above the left conductor; the right one is 0.7 mm from the Pi standoff at (-42.8, -4) and 5.5 mm under the Pi),
  rearward to behind the Pi, climb base arc (R 5) at (-48.8, -13), climb outside the Pi/HAT's left edge with a quarter twist
  (27 deg per 10 mm) so the width lies along fwd, wide U-turn (R 8) at y -4.25 into the plug. v2 ran it under the Pi at x -37.5
  and climbed at -41.5: that corridor now carries the pigtail, and a 6.4 mm flat lead cannot pass between the standoff and the JST
  housing (4.45 mm) anyway. Length 157.8 / 159.0 mm (v2 147.2); min bend radius 2.89 / 2.70 mm (rule 1.95).
- **PWM1_steering_lead** (brown / red / orange): same route as v2 behind the stack, with the width along fwd from the slot to the
  plug. Under the plate (h **-9**) the transported frame stands it on edge; the entry into the slot is a 6.5 mm edgewise arc
  (inner conductor 6.5 - 2.54), the turns to the run behind the stack (y -33.5, h 13-14) and up at x -14 are flatwise 4 mm
  arcs, then a gentle forward drift to the v2 climb and U-turn. Length 241.9 / 243.4 / 245.0 mm (v2 237.3).
- **VIN_pigtail** (red / black, separate wires): JST hat-side contacts -> 4 mm forward -> semicircle back (red R 3.8 at h 6.5,
  black R 2.4 at h 4.5) along the JST housing's left side (x -37.1 red, -39.3 black: the corridor between the Pi standoff and the
  housing), climb behind the stack at (-37.1, -20) / (-39.3, -17.5), across to the car's left 3 mm above the HAT, forward
  outboard of the HAT at x -52.9 / -51.5, quarter arcs (red R 4.4 outboard of black's R 3.0) into the terminal's outboard wire
  entries; the black run jogs 0.2 mm right of its loop's end (x -39.5 -> -39.3). v2's two wires crossed on their final climb and both
  arcs shared one radius about one x. Length 108.8 / 92.2 mm (v2 84.7 / 74.2).

Everything else in `build_wiring()` is v2's (tail-LED jumpers, balance lead, battery and ESC power leads, `Motor_lead_pos`,
ESC motor leads, ribbon). The exploded-view routes (`direct()`) use the same `bundle()` with the transported frame and no keys.

## Checks, v2 vs v3 (`out*/analysis/checks.json`)

| check | v2 out/ (astra, roll 0) | **v3 out/** | v2 out_roll4 | **v3 out_roll4** | v2 out_fable | **v3 out_fable** |
|---|---|---|---|---|---|---|
| cables / connected | 23 / 23 | 23 / 23 | 23 / 23 | 23 / 23 | 23 / 23 | 23 / 23 |
| conductor ends on their contact axis | 26/26, lateral 0.000 | 26/26, lateral 0.000 (one axial 2.0: the neg wire inside the bullet's heat-shrink) | 26/26 | 26/26 | 26/26 | 26/26 |
| clear of every solid part (0.5 mm; ribbon face-wide) | 23/23 | **23/23** | 23/23 | **22/23**: `VIN_pigtail_black` passes the Pi standoff at (-42.8, -4) by 0.95-1.04 mm (3 samples) against 1.05 required; the hex standoff's facet phase differs under roll (see Left) | 7/23 | 6/23 (same dimensional clash, see below) |
| cable vs cable, different leads (0.5 mm) | 0 violations | 0 | 0 | 0 | 0 | 0 |
| same-lead pairs penetrating | not tested (Astra: 5 pairs, up to -1.28 mm) | **0 of 8** (min gap +0.288) | not tested | 0 of 8 | not tested | 0 of 8 |
| bend radius >= 1.5 x OD (round wires), ribbon >= 2 mm | 22/23 (`Motor_lead_neg` 2.32 / 3.3) | **23/23** (`Motor_lead_neg` 3.53; smallest margin `VIN_pigtail_black` 1.70 / 1.65) | 22/23 | 23/23 | 13/23 | 13/23 |
| ribbon | 249.9 mm, 3 folds, 0 twist, 0 edgewise, min flatwise R 2.05 | unchanged | unchanged | unchanged | 251.8 (over spec) | 251.8 |
| collision STL | "49 shells" (= vertex-connected; 50 surfaces, 1 shared vertex) | **50 surfaces / 50 components / 0 shared** | 49 | 50 / 50 / 0 | 49 | 50 / 50 / 0 |
| tail LED (YAML vs marker) | (-13, 0, 101.78) vs (-9.02, 0, 105.70) | one value: (-9.0231, 0, 105.6993) | stale | (-9.0245, -2.4066, 105.6153) | stale | (-15.1, 0, 86.5) |

`out_fable/` (`--dispute fable`): as in v2, Fable's 60 mm plate top does not fit over Astra's tub internals, so 17 of the 23 cables
violate clearances (v2: 16) and 10 fail their bend radius (v2: 10): the ESC lead now also meets the tub wall on its way to the
front-left slot. Not a cabling problem; the dimensional dispute is unchanged.

## Everything else is v2: object-by-object comparison

`out*/analysis/objects_v2_to_v3.md` (made with a scene dump of each saved `.blend`: world bounding-box centre and extents of every
mesh/curve, cable routes compared as polylines, threshold 0.001 mm): of the 513 objects common to v2's and v3's `out/`, 503 are
unchanged and the 10 changed ones are the seven re-routed conductors (`PWM0_ESC_lead_0/1`, `PWM1_steering_lead_0/1/2`,
`VIN_pigtail_red/black`, route deviation 8.7-18.7 mm), `Motor_lead_neg` (2.0 mm, the longer arc and the 2 mm inside the
heat-shrink), `COLLISION_esc` (+0.02 mm length, centre -0.01 mm in x) and the studio camera (v2's `out/` was saved after its
hero render; its cyclorama and exploded guides are likewise absent here because v3 was built without the stage set). `out_fable/`
and `out_roll4/`: 504 unchanged, the same 9 model objects changed, nothing added or removed. The `tail_LED_ESTIMATE` marker
(an empty) did not move in any variant: only the numbers that describe it did. The 77 original `dimensions` entries: 74 identical to v2 byte for byte; `tail_led_x/y/z`
are the fix-3 change (value null + `derived_from`, sd unchanged); `deck_roll_deg` unchanged. `disputed`, `assembly_illustrative`,
`stack`, `wiring`, materials, studio: unchanged. The photo-overlay residuals were not re-run: no fitted landmark, dimension or
chassis object moved (the comparison above is the proof), so they are v2's by construction.

## Files

- `piracer_params.yaml`: v2's with `dimensions.tail_led_x/y/z` derived (fix 3).
- `build_merged.py`: v2's with `bundle()` (transported cross-section, `wkeys`), `seg_min_dist()` + the same-lead test in
  `check_model()` (`same_lead_pairs`, `summary.same_lead_penetrations`, `min_same_lead_surface_gap_mm`, `tail_led_marker_mm`),
  `verify_collision_stl()` reporting surfaces and components, the three routes above, the motor-lead arc, the ESC collision
  piece, `TAIL_LED_BACK_CAD`, the label text. Same CLI as v2 (`./run_blender.sh build_merged.py -- --mode build [--dispute
  astra|fable] [--roll DEG] [--out DIR]`); every v3 build here ran on CPU (`run_blender.sh` hides the GPU).
- `out/`, `out_fable/`, `out_roll4/`: `piracer_merged.blend|glb`, `piracer_collision.stl`, resolved `piracer_params.yaml`,
  `simulator_params.yaml` (+ `tail_led_marker_m`), `analysis/checks.json`, `analysis/collision_pieces.json`,
  `analysis/model_manifest.json`, `analysis/objects_v2_to_v3.md`. `out/renders/`: five low-sample CPU close-ups of the fixes
  (`fix1_*.png`, `fix2_*.png`, `fix3_*.png`, `fix5_*.png`) and the label composite; **the v2 stage set (stage 1/2/3, hero, strip) was
  not re-rendered** and is not copied here: `--mode finish` regenerates it (v2's camera, cyclorama and samples).
- `runtime/logs/v3_build_*.log`, `v3_checks_iter*.log`: the build and the seven check-only iterations that led to the routes.

## Left

- The stage renders and the labelled exploded view for v3 (`--mode finish`; CPU ~10 min at v2's samples, or `--device GPU`).
- The ribbon's length still sits at the doc's 250 mm limit; the fable-set clash; nothing on the deck photographed; mass, CoM,
  steering lock placeholders: as in v2.
- `out_roll4/`: the black pigtail's 0.95-1.04 mm against the Pi standoff (1.05 required; roll 0 passes by the same route). The
  standoff is a 6-sided cylinder rebuilt per build, so its facet phase about its axis follows the deck roll (Astra's 10-27 note);
  another 0.2-0.3 mm to the right at the run (x -39.0) would clear it at both rolls and was not tried (time).
- `Motor_lead_pos` (3.45 against 3.3) keeps v2's arc; it passes but has the same spline end effect as the neg wire had.
