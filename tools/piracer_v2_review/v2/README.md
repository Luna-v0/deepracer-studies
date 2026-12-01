# PiRacer merged model v2 (Astra geometry + Fable cabling, after GPT-6-Astra's review), 2026-10-23

Same model as `tools/piracer_merged/` (10-22: GPT-6-Astra's fitted geometry, materials and studio; Fable's part-relative cabling,
plate-slot routing and checks; `dispute_set` switch; convex collision compound) with the 10-23 review applied. `piracer_merged/`
and `piracer_merged_review/` are untouched; this folder is a copy with the changes below.

## Review items: accepted / rejected

| # | review finding | verdict | what v2 does |
|---|---|---|---|
| 1 | Plug-entry geometry wrong: ch0's two wires sat side by side across the channel direction (each 2.65 mm off its row); ch1's brown/orange reversed and at 1.5 mm pitch (4.04 mm off); the "23/23 connected" test allowed offsets from a shared plug-centre anchor | **accepted, verified** (`out_review/analysis/electronics_geometry_audit.json` reproduced the same numbers against the 10-22 scene) | every JR plug now carries one contact anchor per row (GND / V+ / PWM at 2.54 mm along the plate's +y); each conductor ends exactly on its own contact axis, ch0 leaves the V+ cavity empty; the DuPont housings, the JST-XH pair (2.5 mm), the VIN terminal's wire entries, the tail-LED housings and the bullets are contacts too. The check tests each conductor end against its contact axis (lateral <= 0.3 mm, within the housing): 26/26 on axis, all at 0.000. The two JR leads keep the 2.54 mm row spacing along their whole length (no fan kink) and enter the plugs flatwise: ch0 from the car's left, ch1 from the right (a JR lead bends about the row axis, so a plug's lead can only leave toward the neighbouring channels). |
| 2 | Pi 4 end-port order wrong: "Ethernet belongs nearest the audio/HDMI side, USB2 nearest the GPIO side" | **rejected** | Raspberry Pi Ltd's whitepaper RP-003475-WP-1 ("Transitioning a product from Pi 3 to Pi 4", 2022, CC BY-ND; copied to `inputs/docs/`) reproduces the Pi 4B mechanical drawing on p.5: the RJ45 (Z = 13.5) is centred **45.75 mm from the USB-C/HDMI edge**, i.e. in the corner next to the 40-pin header; USB 3.0 at 27 mm, USB 2.0 at 9 mm next to the audio jack. The 3B drawing on the same page has the RJ45 at 10.25 mm: that is the swap the whitepaper describes. The 10-22 order (Ethernet nearest the GPIO edge) was right; v2 corrects only the USB offsets (29/11 -> 27/9 mm). The audio jack centre is 53.5 mm on the drawing (modelled 54), the USB-C 11.2, the micro-HDMIs 26 and 39.5. |
| 3 | Ribbon clearance claim wrong: a 16 mm ribbon was checked as a 0.1 mm centreline; across its width it came 0.0065 mm from the upright and 0.414 mm from a cooler fin | **accepted, verified** (same probe reproduced) | the ribbon is rebuilt as a creased FFC (`ribbon()`): legs with a rotation-minimising width frame, creases where the route changes direction in the ribbon's own plane (a real FFC is folded there; the 10-22 ribbon turned in its own plane, which a 16 mm FFC cannot do). New route (assumed, unphotographed): up out of the CSI connector leaning 1 mm off the cooler's last fin, flatwise toward the car's left under the HAT, down to the plate's left strip, fold, forward along the plate's left edge, fold, diagonal climb over the upright's shelf and its block, fold on the centreline, forward over the sloping beam and up behind the camera face into the FFC connector. Check: 9 samples across the width per section plus thickness (2853 samples), clearance 0.5 mm: **0 violations**; 3 folds (90.0 / 37.5 / 37.7 deg); 0 deg twist; 0 deg edgewise turn; min flatwise radius 2.05 mm (rule >= 2); length 249.9 mm (doc 200-250: at the limit, see "Left"). |
| 4 | Stale YAML: servo `opening: window` | **accepted** | `wiring.nets.PWM1_steering.opening = "rear_right slot"`, source text rewritten (the window is over the solid adapter bar). |
| 5 | Add `deck_roll_deg` (0, sd 4 deg allowance); widen deck/lens allowances; keep `dispute_set`; record #13 as evidence | **accepted** | `dimensions.deck_roll_deg` is a real parameter: the deck transform is `T . Ry(-pitch) . Rx(roll)` about the deck datum and every deck-mounted thing (plate, adapter, upright, back bracket, Pi/HAT stack, plugs, JST, tail LED, camera board and lens pose, every deck anchor, the deck collision pieces) goes through it; the fitted lens pose is carried rigidly through the roll. `--roll 4` builds `out_roll4/`: plate top left / centre / right 81.5 / 77.8 / 74.0 mm, lens moves 4.6 mm to the right and rolls 4.16 deg (yaw 1.08 deg), and every cable still lands on its contact (26/26) and clears every part (23/23). sds widened as engineering allowances: deck_bottom_z and plate_top_z 12 mm, camera_z 15, camera_y 6, camera_roll 5 deg, CSI connector 3 mm, VIN terminal position 5 mm; `evidence_not_applied` records #13's tyre 23 +/- 4 mm and rear outer width 164 +/- 10 mm, the 0.89 +/- 1.35 deg shared-roll fit and the low-deck branch (59.4 mm plate top), none applied. `dispute_set` unchanged (astra default, fable flips). |
| 5b | `proposed_params.yaml` other items | accepted: CSI sd 3, pi_standoff/hat_stack "assumed" status, VIN terminal sd [5,5], ch0-end "placeholder" status, contact anchors, full-width ribbon method, ribbon reroute, bend-radius repair (partly, see "Left"). Rejected: `pi_port_order_from_gpio_edge: [USB2, USB3, Ethernet]` (item 2; the key is written with the drawing's order and offsets instead). | |
| 6 | Honesty: "all geometry kept wholesale" too strong; the Pi header has no per-pin netlist or pin-1 marking; servo lead colours unproven ("4-pin servo" in the doc) | **accepted** | see "What this model does not claim" below; also written into the YAML (`merged.geometry_changes_versus_astra`, `stack.pi_header_note`, the ch1 source text). |
| 7 | Keep: transverse Pi on the three real holes, CSI position, slots, bullets, placeholders for mass/CoM/steering lock | kept | the bullets are now in the lead's path (both ends are contacts), 1.4 mm above the central rail; mass, CoM (collider centroid, equal density) and steering lock stay null + placeholder. |

Smaller things found on the way (not in the review): the 10-22 ESC-lead corridor and the VIN pigtail both ran under the Pi's left
end where the ribbon now lies, so the ESC lead moved to x_plate -37.5 (2.5 mm above the plate) and the pigtail to a corridor at
x_plate -40..-52 at 6 mm height; the JST pair moved 3 mm to the car's right to open that corridor; the bullets' heat-shrink
touched the central rail by 0.1 mm in 10-22 (raised 1.5 mm); the motor leads enter the ESC's right face (the "loop into the rear
face" of photo #14 is not resolvable, the entry face is an assumption).

## Checks (`out/analysis/checks.json`, dispute_set astra, roll 0)

23 cables; 23 connected; **26/26 conductor ends on their contact axes** (lateral 0.000 mm); **23/23 clear of every solid part**
(ribbon face-wide, 0.5 mm); **0 cable-versus-cable violations** (every sample of every cable against every other lead's surface,
0.5 mm; conductors of one flat lead may touch); ribbon 249.9 mm, 3 folds, 0 twist, 0 edgewise, min flatwise radius 2.05 mm;
collision STL 49 closed shells, 0 non-manifold edges, all volumes positive, width = overall width. Bend radius >= 1.5 x OD:
**22 of 23 pass** (10-22: 13 of 23); the one failure is `Motor_lead_neg`, 2.32 mm against 3.3 required, in the 4.2 mm arc that
turns the inner tab's wire into the outer bullet (reported, not enforced; the 10-22 model had 0.5 mm there; the real silicone
leads in photo #14 bend about that tightly).

`out_roll4/` (`--roll 4`): identical check results, geometry as above. `out_fable/` (`--dispute fable`): 26/26 contacts, 23/23
connected, ribbon 251.8 mm (1.8 over spec: Fable's lens is positioned by its own fitted numbers, not through the CAD aperture),
but **only 7 of 23 cables clear of parts**: 16 violate and 5 pass through parts (the ESC lead and the balance lead's middle wire
through the tub wall, an ESC motor lead through the adapter bar and the central rail). That is the 10-22 consistency finding again:
Astra's tub internals (36 mm motor, battery, ESC at Astra's floor offsets) do not fit under Fable's 60 mm plate top; one ruler
reading (ground to the motor can's top) separates the two sets.

## What this model does not claim

- The geometry is Astra's but not "wholesale": the 10-23 object audit (`piracer_merged_review/out_review/analysis/object_changes.md`)
  lists small differences in the 10-22 merged scene versus Astra's saved scene: two rear support curves -0.165 x / -0.059 z mm,
  two battery retainer curves -0.014 / -0.146 mm, the steering drag link +0.012 / -0.103 mm, four spring envelopes <= 0.029 mm,
  twelve deck screw crosses -0.016 mm z (now built along the deck normal, so they move slightly again under roll). None moves a
  fitted landmark; the 77 dimension entries are identical to Astra's.
- The Pi's 2x20 header is a mechanical pin array: no per-pin netlist, no pin-1 marking. This model does not demonstrate I2C or
  power pin numbering or the header's orientation. The tail channels are PCA9685 channels, not BCM GPIOs.
- The steering lead's brown/red/orange are an assumption for a JR-style replacement lead. The doc lists a "4-pin servo"
  (Surpass Hobby S0017M) and photo #14 shows the stock receiver harness, which does not establish the final pinout. The ESC's
  signal lead colours are likewise assumed (final ESC unknown).
- The HAT's PWM row order, ch0 end, VIN terminal position and +/- order are nominal placeholders until the real board is seen;
  routing convenience is not evidence of the channel order.
- Every route on the deck is assumed (unphotographed). The ribbon's folds are modelled creases: real folds also flip the
  ribbon's face, which is invisible here. The ribbon leaves the 21.5 mm CSI connector 2.5 mm toward its front end (still inside
  the connector) so that its rear edge clears the HAT standoff by 0.85 mm; whether the real connector is 21.5 mm wide is nominal.
- Pi 4B port offsets come from a public drawing of the standard board; the board revision in the car is unverified.

## Files

- `piracer_params.yaml` (JSON syntax): as 10-22 plus `dimensions.deck_roll_deg`, widened sds with `sd_status`, the corrected
  servo net, `stack.pi_port_order_from_gpio_edge` (with the drawing's offsets and source), `stack.pi_header_note`, the
  `wiring.*` method entries (contacts, face-wide ribbon, cable-vs-cable, bend-radius repair), `evidence_not_applied`,
  `render.stage_samples/hero_samples/stage_resolution_v2`, `merged.geometry_changes_versus_astra`.
- `build_merged.py`: `./run_blender.sh build_merged.py -- --mode build [--dispute astra|fable] [--roll DEG] [--out DIR]` (model,
  exports, checks; ~30 s), `--mode checks` (6 s), `--mode finish` (+ the stage renders: `stage_1_normal.png`,
  `stage_2_exploded.png` (+ `.labels.json`), `stage_3_complete.png`, `hero_complete.png`, `stage_camera.json`; CPU at nice 10 by
  default, `--device GPU` when it is free; `--lift-scale`, `--no-exploded-cables`, `--stages 1,2,3,h`).
- `compose_stages.py` (system python3 + Pillow): `stage_2_exploded_labelled.png` (labels from the projected anchors),
  `stages_strip.png` (the three captioned), `--report DIR` copies the set.
- `out/` (astra), `out_fable/`, `out_roll4/`: `piracer_merged.blend|glb`, `piracer_collision.stl` (metres), resolved
  `piracer_params.yaml`, `simulator_params.yaml` (now with `deck_roll_deg`, camera roll/yaw and the plate's left/centre/right top
  heights), `analysis/checks.json`, `analysis/collision_pieces.json`, `analysis/model_manifest.json`.
- `inputs/docs/RP-003475-WP-1-Transitioning-from-Pi3-to-Pi4.pdf` + `SOURCES.md`: the port-order source.
- `compare/`, `reference/`, `inputs/pimount_cad`, `inputs/assets_cc0`: as 10-22.

## Frame, units, dispute switch

Unchanged from 10-22 (`base_link` = rear axle centre on the ground, x forward, y left, z up; mm in the model, metres in the
exports; `dt(part=...)` maps the CAD frames, now `T . Ry(-pitch) . Rx(roll)`; `on_plate(x, y, h)` for everything on the deck).
The dispute table and the ruler readings that close it are as in `piracer_merged/README.md`; add to that list: the plate's top at
its left and right edges (the two readings also measure the roll directly) and the ground-to-lens-centre height.

## Stage renders (v2)

One auto-framed 50 mm camera (front-left three-quarter, azimuth 38 deg, elevation 23 deg, fitted to the union of the assembled
and the exploded extents with a 6 % margin, 1500 x 1700) for the three stages, on a seamless cyclorama (floor sweeping into a
curved wall) with the 10-22 HDRI and softboxes; the exploded view lifts every part by `assembly_lift_mm x 0.55` along +z, with
dashed guides only at the main mounting points (wheel hubs, shock eyes, tower bars, body pins, plate centre, bracket bases, Pi
holes, HAT standoffs, lens, LED pad, motor/battery/ESC/servo) and the cables re-routed between the lifted anchors; the hero
close-up has its own tighter camera (1800 x 1350). CPU, 160 / 192 samples, OpenImageDenoise.

## Left

- `Motor_lead_neg` bend radius 2.32 mm (needs 3.3); the ribbon's length sits at the doc's 250 mm limit (connector insertion is
  not accounted for, so a 250 mm ribbon would be slightly short for this route: 230-240 mm of free length is what it needs).
- Under `dispute_set: fable` the tub internals clash with the deck (above): not a cabling problem, a dimensional one.
- Nothing on the deck is photographed: Pi orientation, HAT layout, openings used, ribbon route, LED position, final ESC/servo.
- Mass, centre of mass, steering lock: placeholders.
