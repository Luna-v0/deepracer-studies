# PiRacer merged model v2: Astra's review applied (fable agent, 2026-10-23)

Agent report (fable; the manager saved a condensed text and looked at `stages_strip.png` and `hero_complete.png`). Brief: `2026-10-23-merged-model-v2.brief.md`. Model: `~/.SecretProjects/deepracer-studies/tools/piracer_merged_v2/` (uncommitted; `build_merged.py`, `piracer_params.yaml`, `compose_stages.py`, `README.md` with the accepted/rejected table; exports in `out/` (dispute_set astra), `out_fable/`, `out_roll4/`). Images: `2026-10-23-merged-model-v2/` (stage_1_normal, stage_2_exploded(+labelled), stage_3_complete, stages_strip, hero_complete, checks JSON). Nothing in `piracer_merged/`, the review folder or the Fable/Astra folders changed. Rendered on the CPU (nice 10; the GPU was on the art job): two passes, about 22 min.

## What changed
Applied 6 of 7 review findings; 1 rejected with a public source.
| # | Astra's finding | verdict | v2 |
|---|---|---|---|
| 1 | plug-entry geometry wrong; the shared-anchor test was too loose | accepted, reproduced (2.65 / 4.04 mm) | per-row contacts on every JR plug (ch0 V+ empty), contacts on DuPont/JST/VIN/LED/bullets; per-conductor axis test: 26/26 on their own contact axis (0.000 mm) |
| 2 | Pi 4 Ethernet nearest audio/HDMI, USB2 nearest GPIO | **rejected** | Raspberry Pi Ltd whitepaper RP-003475-WP-1 p.5 drawing of the Pi 4B: RJ45 sits 45.75 mm along the board, next to the 40-pin header; USB3 27, USB2 9 mm (the 3B drawing has the RJ45 at 10.25 mm, which is the swap Astra described). v1's order kept; USB offsets corrected (29/11 → 27/9 mm). The PDF (CC BY-ND) is saved in `inputs/docs/` with SOURCES.md. Astra's claim was from standard board knowledge, with no local drawing |
| 3 | ribbon checked as a centreline | accepted, reproduced (0.0065 mm to the upright, 0.414 mm to a fin) | creased-FFC ribbon, new route, face-wide check (9 samples across the width, 2853 samples, 0.5 mm margin): 0 violations; folds 90.0/37.5/37.7 deg, 0 deg twist, 0 deg edgewise, min flatwise radius 2.05 mm; ribbon 249.9 mm (doc 200–250: at the limit with no allowance for insertion) |
| 4 | servo `opening: window` stale | accepted | rear-right slot, source rewritten |
| 5 | add `deck_roll_deg` (0, sd 4°), widen allowances, keep `dispute_set`, #13 as evidence | accepted | real parameter through the whole deck transform incl. the lens; engineering sds 12/12/15/6/5; `evidence_not_applied` block; switch unchanged |
| 6 | honesty fixes ("wholesale", Pi header has no pin netlist, servo colours unproven) | accepted | README "What this model does not claim" + YAML notes |
| 7 | keep what was right | kept | transverse Pi on the three holes, CSI, slots, bullets (now in the leads' path), placeholders |
Also: bullets moved 1.5 mm up (they touched the central rail by 0.1 mm in v1), JST 3 mm right, motor leads enter the ESC's right face; cables kept in the exploded view; neutral cyclorama instead of the wood table; lift scale 0.42.

## Checks (dispute_set astra, roll 0)
23 cables, 23 connected; 26/26 conductor ends on their own contact axis; 23/23 clear of every solid part with the ribbon sampled across its width; 0 cable-vs-cable violations; bend radius ≥ 1.5 x OD 22/23 pass (v1 13/23); collision STL 49 shells, 0 non-manifold, all volumes positive. `--roll 4`: same checks; plate top L/C/R 81.5/77.8/74.0 mm, lens −4.6 mm lateral, camera roll 4.16 deg, pitch 15.93. `--dispute fable`: contacts 26/26, 23 connected, but only 7/23 clear (16 violate, 5 through parts: tub wall, adapter bar, central rail), the earlier consistency finding again: Astra's tub internals do not fit under Fable's 60 mm plate top.

## Still failing / left
`Motor_lead_neg` min bend radius 2.32 mm vs 3.3 required (reported, not enforced after 7 waypoint rounds). The ribbon is at the 250 mm limit. In stages 1 and 3 the car fills only the lower ~50–55 % of the frame (the matched camera follows the exploded view); the hero fills the frame. Everything on the deck stays unphotographed; mass, CoM and steering lock are still placeholders. The deck height and tyre width still need the ruler readings (QUESTIONS 8o).

Suggested commit (deepracer-studies): `piracer_merged_v2: apply the 10-23 review (per-conductor contacts, creased FFC ribbon, deck roll, face-wide and cable-vs-cable checks, Pi 4B ports per the Pi Ltd drawing, matched-camera stage set)`.
