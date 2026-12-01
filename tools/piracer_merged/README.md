# PiRacer merged model (Astra geometry + Fable cabling), 2026-10-22

One parametric Blender model of the user's PiRacer (WLToys R7 buggy + PiMount deck + Pi 4 / Servo HAT stack) that takes the
best of the two independent photo reconstructions:

| from GPT-6-Astra (`tools/piracer_model_astra`) | from Fable (`tools/piracer_model`) | new here |
|---|---|---|
| every fitted dimension (`dimensions` block copied verbatim, sd + source photos kept) | Pi stack on the plate's real holes: transverse Pi 4, 3 standoffs + an unscrewed spacer at the hole-less corner | `dispute_set` switch (`astra` / `fable`) for the four open dimensional disagreements |
| chassis, tub outline, wheels (pin tyres, swept rims), shocks, arms, towers, pins, the user's PiMount CAD at the fitted pose | cables routed from named anchors on the parts they join, through the plate's openings, with `ends` metadata | connector housings: JR plugs, DuPont housings, JST-XH pair, 2-pin pack connector, heat-shrunk bullets + cable tie |
| materials, HDRI + wood-table studio, stage-render set, exports (.blend/.glb/.stl in metres) | JR colour convention (brown/red/orange), red V+ removed on ch0, ESC bullets in heat-shrink | checks: connectivity (every cable end within 1 mm of its anchor), clearance to every solid part, bend radius, ribbon length |
| motor / battery / ESC / servo in the tub (positions from the bare-chassis photos) | tub wiring as photographed: leads leave the pack's rear end, the 2-pin connector lies on the pack, bullets tied over the spine | collision compound of 49 closed convex pieces incl. differentials, gear cover, towers, pins, rail, shocks, arms, tub internals and the stack |

Not taken: Fable's community rpi4 mesh (unlicensed; plain boxes instead), Fable's 90°-rotated ribbon, its 4 mm-pitch HAT pin
block and its cross-car servo route; Astra's longitudinal Pi (contradicts the plate's 58 x 49 hole pattern), its CSI connector
at 19.5 mm from the board end (Pi 4: 45 mm), its leads looping around the plate's edges, its absolute cable coordinates, and its
tail-LED point that floated 2 mm above the bracket.

## Files

- `piracer_params.yaml`: JSON syntax (valid YAML 1.2, no PyYAML needed inside Blender). `dimensions` = Astra's fitted values;
  `dispute_set` + `disputed` = the switch; `stack` = Pi/HAT placement in the plate's CAD frame (from the STL hole loops);
  `assembly_illustrative` = tub parts (heights now relative to the tub floor); `wiring` = nets, colours, radii, openings,
  connector types, sources; `collision` = which piece groups are exported; `placeholders` = mass, centre of mass, steering lock
  (all unmeasured, flagged, wide sigma).
- `build_merged.py`: the generator. `./run_blender.sh build_merged.py -- --mode build` (model + exports + checks, CPU, ~1 min);
  `--mode finish --device GPU` adds the stage renders (normal / exploded with the cables re-routed between the lifted parts /
  complete / hero). `--dispute fable` builds the other set without editing the file. `--out DIR` redirects the outputs.
- `out/piracer_merged.blend` (packed textures), `out/piracer_merged.glb` (visual, metres, glTF Y-up), `out/piracer_collision.stl`
  (compound collider, **metres**, closed convex shells, overlapping; not a boolean union), `out/piracer_params.yaml` and
  `out/simulator_params.yaml` (resolved for the built set; mass / CoM / steering lock null + placeholder fields).
- `out/analysis/checks.json` (per cable: length, end-to-anchor distances, clearance violations, min bend radius and where),
  `out/analysis/collision_pieces.json` (every collider piece and what it was built from, plus the STL check),
  `out/analysis/model_manifest.json`.
- `compare/render_rig.py`: the `piracer_compare` camera rig (unchanged cameras, suns, world, grid) + a `merged` model key and two
  close-ups; `compare/compose.py`: Fable | Astra | Merged three-panel composites, contact sheet, labelled exploded view.
- `reference/`: copies of both source parameter files and Astra's .blend / collision STL, for diffing. `inputs/`: the user's
  PiMount CAD, the public docs and the CC0 studio assets (copied from the Astra folder). Nothing in the two source folders was
  modified.

## Frame and units

`base_link` = rear-axle centre on the ground, x forward, y left, z up. Modelling in mm, the scene and all exports in metres.
`camera_link` (x optical, pitch down positive) and `camera_optical_frame` as in Astra's model. The plate's CAD frame
(x across the car = car right, y along = front, top face at z 16) is mapped by `dt(part='plate')`; `on_plate(x, y, h)` is the
helper every deck feature and cable waypoint uses, so the whole stack and its cabling follow the deck pose.

## The dispute switch

Two photo fits disagree on the vertical stack and the tyre width; neither is resolved here. `dispute_set: astra` (default)
builds Astra's numbers, `fable` builds Fable's. The `disputed` table lists both values with each model's own sigma:

| key | astra | fable | why it is in the table |
|---|---|---|---|
| wheel_width | 20.55 | 27.0 | the tyre width itself |
| deck_bottom_z (plate top = +8) | 69.78 | 52.0 | the deck / plate height |
| rail_top_z | 32.31 | 50.0 | the chassis rail top |
| camera_z | 133.14 | 119.0 | the lens height |
| camera_x, camera_pitch_deg, rear_pin_x, deck_offset_x, deck_pitch_deg | Astra's | Fable's | carried: the lens and deck pose of the same fit, so the lens stays in the CAD hole |
| tub_bottom_z, tower_front_z, tower_rear_z, pin_rear_top_z | Astra's | Fable's | carried: tub floor, tower tops and pin tops must stay below the deck of the same fit |
| front_track, rear_track | 150.5 / 150.1 | 144 / 139 | carried: both models read 171 mm over the front tyres, so tyre width and track are one disagreement |

Flip it by editing `dispute_set` in `piracer_params.yaml` or with `--dispute fable`, then rebuild. The resolved files record
which set was built (`dispute_set_built`). Ruler readings that close it: tyre width, ground to the plate's top at its side edge,
ground to the chassis rail top, ground to the lens centre.

What the `fable` build shows (`out_fable/`, 2026-10-22): the deck, lens, pins, towers and tracks move together and every cable
still lands on its connector, but Astra's tub internals do not fit under Fable's deck. Astra's 36 mm motor sits with its can top
at z 67 and its fins at 73 (tub floor 28 + Astra's offsets), above the adapter bar's underside at 52; the bullets and the
battery connector are at 56 and 61. Sixteen cables then graze the tub walls or the bar (near-misses of 0.1-1.6 mm, none inside a
part). So Fable's 60 mm plate top is only possible with a smaller motor or a motor lower in the tub than Astra reads: one more
thing the ruler (ground to the motor's top) settles.

## What is where (the cabling, all unphotographed on the deck; tub wiring per photos #9 #14 #15 #16)

| net | route | connector | source |
|---|---|---|---|
| HAT ch0 -> ESC signal | ESC's rear face -> up through the **front-left slot** (the only opening above the ESC that is outside the 60 mm adapter bar) -> under the Pi's left end -> behind the Pi's rear edge -> U-turn into the ch0 plug | JR 3-pin plug, brown GND + orange signal, **red removed** | doc; colours assumed (final ESC unknown) |
| HAT ch1 -> steering servo | servo's rear face -> rearward under the plate over the motor and heatsink -> up through the **rear-right slot** -> along the rear of the stack at mid-height -> U-turn into the ch1 plug | JR 3-pin plug, brown/red/orange | doc; servo lead colours per photo #14 |
| HAT ch2/3/4 + GND -> tail LED | DuPont housings on the ch2/3/4 PWM pins and the ch5 GND pin -> rearward over the plate -> the KY-016 module lying on the back bracket's raised rear pad, LED bent to point rearward | 4 F-F jumpers, red/green/blue/black | doc; LED position ESTIMATED (sd 15 mm) |
| battery balance -> HAT VIN | leaves the pack's rear end (photo) -> up through the **rear-left slot** -> JST-XH pair on the plate -> red/black pigtail up the stack's left side -> VIN screws; the white middle wire stops at the housing | JST-XH 3-pin, 2-pin 5.08 screw terminal | doc + photos #9 #15 |
| battery main -> ESC | pack's rear end -> over the end onto the black 2-pin connector pair lying on the pack -> forward over the retainer strap into the ESC's rear face | 2-pin black housing | photos #9 #14 #16 |
| motor -> ESC | brush tabs on the front end-bell (outboard-lower) -> around the end-bell -> two bullets in clear heat-shrink, cable-tied, ahead of the motor over the spine -> loop into the ESC's rear face | 3.5 mm bullets | photos #14 #15 #16 |
| Pi CSI -> camera | up out of the Pi's CSI connector (rear edge of the transverse Pi, 45 mm from the non-USB end) -> drapes toward the car's left under the HAT -> leaves the stack, folds forward and lies on the plate's left edge -> crosses to the upright's shelf -> rises behind the upright's ramp into the camera's FFC connector from below | 16 mm FFC, blue stiffeners | doc (20-25 cm); route assumed |

The plate window (45 x 21.5 mm, front centre) is **not** a cable opening: the 60 mm adapter bar runs under all of it. The three
slots are outside the bar. Which opening each lead really takes is unphotographed; the routes above are the shortest ones
through the nearest opening with no crossings.

## Checks (`out/analysis/checks.json`), state at delivery (dispute_set astra)

23 cables: 23 connected (every end within 1 mm of its anchor, most at 0.0), 23 clear of every solid part, collision STL
49 closed shells / 0 non-manifold edges / all volumes positive, ribbon 234 mm (spec 200-250). Bend radius below 1.5 x OD on
10 cables, all in the tub or at the VIN screws: the thick motor and battery wires where they turn into the bullets, the 2-pin
housing and the ESC (0.5-2.6 mm against 3.0-3.3 required; the real silicone leads in photo #14 bend about as tightly) and the
VIN pigtail's hook into the screw terminal (1.2-1.5 against 1.65). Reported, not enforced.

Run on every build. Connectivity: each cable's two ends against its anchor empties (`anchor_*` in `03_LINKS_ANCHORS_AND_ESTIMATES`,
parented to the part they sit on, so they move with it). Clearance: every sample of every cable (first/last 6 mm excluded) against
a BVH of every solid mesh except connectors and the cables themselves; a point is a violation if it is inside a closed mesh
(ray parity) or closer than wire radius + 0.5 mm. Bend radius: circumradius of consecutive samples, compared with
1.5 x outer diameter (reported, not enforced). Ribbon length against the doc's 20-25 cm. The exploded stage render re-routes
every cable between the lifted anchors (direct routes), which is what anchor-relative routing buys.

## Collision compound (`out/piracer_collision.stl`, metres)

Closed convex pieces, each listed in `collision_pieces.json`: 4 solid tyres; tub hull (Astra's outline, floor to rail top);
central upper rail; propeller shaft; both differential housings and caps; the front gear cover; both shock-tower crossbars and
the four posts; the four shock envelopes and the four A-arm boxes; the rear shell supports; both body-pin bases and shafts
(these fill the gap between the rail and the adapter bar); adapter bar and plate; the upright and back bracket as beams along
their CAD profiles; and, switchable in `collision`, the motor can + heatsink envelope, battery, ESC, servo, the Pi/HAT stack box
and the camera module box. Pieces overlap; apply convex decomposition only if the engine refuses overlapping shells. The
volume centroid of the compound is written to `simulator_params.yaml` as a **placeholder** centre of mass (equal density, so it
sits higher than the real one: the pack and motor are low).

## The two sources under the same checks (`compare/audit_sources.py`, read-only on their .blend files)

| | Fable (16 cable objects) | GPT-6-Astra (17) | merged (23) |
|---|---|---|---|
| cables passing inside a solid part | 1 (CSI ribbon, inside the upright and the Pi; it is the 90°-rotated ribbon) | 6 (both battery-main leads and the 2-pin housing sit inside the ESC case; both motor leads through the ESC; both ESC-signal conductors through the ESC and the steering servo) | 0 |
| cables grazing a part (< radius + 0.5 mm) | 15 of 16: 11 against the adapter bar, 9 against the plate (leads cut through the deck where there is no slot, corners cut by the spline), 4 against the back bracket | 6 (balance leads and the middle wire against the pack and tub wall, the ribbon against the HAT PCB, two servo conductors against the plate edge and neighbouring PWM headers) | 0 |
| cable ends more than 2 mm from any part | 4 (servo lead 2.8-3.9 mm from the servo, one motor lead 3.3 mm from the ESC) | 14 (servo lead ends 2.7 mm from the tub and 7 mm outside the servo body; balance ends 2.5-4.5 mm off the pack and 3 mm off the VIN screws; battery-main and motor-lead ends inside the ESC's interior) | 0 (every end within 1 mm of its anchor) |
| HAT end of the leads | a 4 mm-pitch pin block, leads end 0.6-1.2 mm above it, no plugs | the right 2.54 mm pins: leads end 0.0-0.2 mm from the ch0/ch1/ch2-5 pin tops; no plugs | JR plugs and DuPont housings on the right pins |
| CSI ribbon length | 123 mm (too short for the doc's 20-25 cm) | 423 mm (an arch over the HAT; twice the doc) | 235 mm |
| openings used | front-left and rear-left slots (servo lead crosses the car to the rear-left slot); balance lead straight through the plate | none: leads loop around the plate's edges | front-left, rear-left, rear-right slots |

Astra's ends land on the right pins and its connector-level objects are the most complete (bullets, 2-pin housing, JST, VIN screws,
unconnected middle wire); Fable's leads use the slots and sit on the parts they belong to; neither is clean geometrically.

## Rebuild

```
cd tools/piracer_merged
./run_blender.sh build_merged.py -- --mode build                      # model, exports, checks (CPU)
./run_blender.sh build_merged.py -- --mode finish --device GPU        # + stage renders (normal / exploded+labels / complete / hero)
./run_blender.sh build_merged.py -- --mode build --dispute fable --out out_fable
DEVICE=GPU ./run_blender.sh compare/render_rig.py out/piracer_merged.blend -- --model merged --samples 192 --device GPU
python3 -I compare/compose.py                                        # three-panel composites, contact sheet, labelled exploded view
```

`run_blender.sh` runs Blender headless at nice 10 with a writable HOME inside `runtime/` (nothing is written to `~`); CPU-only
unless `DEVICE=GPU` / `--device GPU`.
