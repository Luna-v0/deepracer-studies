# PiRacer merged model: Astra geometry + Fable cabling (fable agent, 2026-10-22)

Agent report (fable; the manager saved its text and looked at `contact.jpg` and `merged_hero_complete.png`). Brief: `2026-10-22-merged-model-a-cabling.brief.md`. Images: `2026-10-22-merged-model/` (`contact.jpg` = Fable | Astra | Merged in iso, side, top, rear and two close-ups; `exploded_labelled.png`; `merged_hero_complete.png`; checks JSON). Model: `~/.SecretProjects/deepracer-studies/tools/piracer_merged/` (uncommitted, 76 MB; `build_merged.py`, `piracer_params.yaml` with `dispute_set`, `out/piracer_merged.blend|glb`, `out/piracer_collision.stl` in metres, `out_fable/` = the same built with `dispute_set: fable`). Nothing in the Fable, Astra, compare or adjudicate folders was modified; no rpi4 mesh copied; GPU (OptiX) at nice 10.

## What it did
- Merged scene built from Astra's geometry, materials and fitted dimensions, plus Fable's cabling placement logic and physical-sense features, ported as logic (waypoints relative to the parts), not coordinates: every cable end is an anchor parented to its part.
- `dispute_set: astra | fable` (default astra) switches the disputed values (deck pose, lens, tyre width, tub floor, tracks, towers, pins; 11 extra keys so each set is self-consistent). Flips cleanly; all 23 cables stay connected in the fable set.
- 49-piece convex collision compound (differentials, caps, gear cover, towers, posts, shocks, arms, body pins, rail, shaft, deck, upright/bracket beams; tub internals and the Pi/HAT box behind flags), 0 non-manifold edges, all volumes positive, width = overall width. Fixes the gap in Astra's collider (tub hull only z 22..32).
- Checks: 23/23 cable ends within 1 mm of their anchor (most 0.0); 23/23 cables clear of every solid part (ray-parity inside test + radius + 0.5 mm); CSI ribbon 234 mm (doc 200–250); GLB carries base_link, camera_link, camera_optical_frame, tail_LED_ESTIMATE.

## Audit: where the user's judgement holds
The user: Fable better on cable placement and physical realism, Astra better in geometry and visuals.
- **Right:** Astra wins geometry and visuals (kept wholesale); Fable's cable *placement logic* is better (leads through the plate's real slots and hidden under the deck, cables bound to parts so a re-fit does not leave them floating, Pi orientation, servo lead colours brown/red/orange per photo #14, heat-shrunk motor bullets per photos #14/#15).
- **Not right if "physical realism" means geometric correctness:** both models have cables through solid parts. Under the same programmatic checks Astra's cabling has 6 of 17 cable objects inside parts (battery-main leads and their housing inside the ESC case, motor leads through the ESC, ESC-signal conductors through the ESC and the steering servo) and 6 more grazing, and the servo lead stops 7 mm outside the servo; Fable has 15 of 16 cable objects grazing the adapter bar or plate, and a ribbon turned 90 degrees (123 mm, inside the upright and the Pi). Astra's connector-level detail (right 2.54 mm PWM pins, VIN screw terminal, housings, middle balance wire) is more specific than Fable's bare pin block.
- **Astra was wrong in one place that matters:** its longitudinal Pi on 4 standoffs contradicts the user's CAD; the plate has three 2.4 mm holes at a 58 mm pitch across the car (photo #3 shows it). Merged: Fable's transverse placement.
- Neither modelled bend radius, slack or strain relief; merged adds a bend radius and clearance check and a cable tie.

## Taken from each
- From Astra: all fitted dimensions, chassis, tub outline, pin tyres, rims, shocks with springs, A-arms, towers, pins, CAD import, materials, HDRI and wood table, metres export with camera frames, PWM pins with per-channel nets, VIN terminal, housings, ESC switch, emissive LED, the ribbon mesh with stiffeners (new route).
- From Fable: transverse Pi stack on the real holes (3 standoffs + an unscrewed spacer at the hole-less corner), waypoints relative to parts, slot routing, lead colours, shrunk bullets, `ends` metadata (now checkable).

## Left, assumptions, placeholders
- Bend radius below 1.5 x OD on 10 cables (thick motor/battery wires at the bullets, 2-pin housing, ESC, VIN pigtail hook): reported in `checks.json`, not enforced.
- Unphotographed, flagged in `piracer_params.yaml`: which slot each lead uses, the Pi's USB-end direction, the HAT's PWM/VIN layout (Waveshare nominal), HAT standoffs, the final ESC type and lead colours, the tail LED (on the back bracket's rear pad, sd 15 mm). Mass, centre of mass and steering lock are null + flagged placeholders (CoM placeholder = collider volume centroid, sd 20 mm).
- Under `dispute_set: fable`, Astra's tub internals do not fit under Fable's deck: 16 cables graze walls or the bar (0.1–1.6 mm, none inside).
- **Consistency finding for the adjudication:** with Fable's deck (plate top 60), Astra's 36 mm motor at Astra's floor offset has its can top at z 67 and fins at 73, above the adapter bar's underside at 52; bullets and battery connector sit at 56–61. So Fable's 60 mm plate top needs a smaller motor or one lower in the tub; one more ruler reading (ground to the top of the motor can) separates the two. In the merged picture the CSI ribbon reads as a wide white band sweeping from the upright over the plate (flat 16 mm ribbon, 234 mm); worth a look against a photo.

Suggested commit (deepracer-studies): `piracer_merged: Astra geometry + Fable cabling, dispute_set switch, cable checks, convex collision compound`.
