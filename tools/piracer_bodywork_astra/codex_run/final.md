## DONE

Completed the prototype, updated checks and documentation, and **looked at all four final renders**. Everything is in `out_bodywork/`; `model/` remains unchanged.

**The design does not pass the full brief:** narrow-object intrusion and added mass still fail.

## CHANGED

- Fixed a clamp/splice collision that obstructed shell removal.
- Added **0.2 mm slip clearance (estimate)** at clamp attachment faces.
- Corrected nut-pocket cutters to preserve **2.4 mm loaded stock (CAD)**.
- Added realistic perimeter/skin/infill mass estimates and detailed service-access checks.
- Corrected lighting, section geometry and the worst-contact illustration.

## VERIFIED

Minimum static shell clearances, **CAD mm**; individual results for **223 protected objects per variant (CAD count)** are in `CLEARANCES.csv`.

| Protected group | astra | fable | roll4 |
|---|---:|---:|---:|
| Pi | 9.29 | 9.33 | 8.72 |
| Connectors | 8.90 | 8.96 | 8.42 |
| HAT | 18.99 | 13.93 | 19.20 |
| Cooler | 41.69 | 37.73 | 42.32 |
| Camera | 18.18 | 32.53 | 17.79 |
| Ribbon | 15.11 | 15.15 | 16.13 |
| Battery | 26.85 | 11.54 | 29.55 |
| ESC | 43.15 | 43.15 | 43.15 |
| Servo | 27.78 | 11.38 | 24.85 |
| Wiring | 8.63 | 4.96 | 9.01 |
| SD access | Unknown | Unknown | Unknown |

| Variant | Failed/tested finite trajectories **(CAD)** | PETG process mass **(estimate)** | PETG solid mass **(estimate)** |
|---|---:|---:|---:|
| astra | 760 / 7431 | 173.47 ± 8.10 g | 180.32 g |
| fable | 517 / 6390 | 176.58 ± 8.26 g | 183.42 g |
| roll4 | 774 / 8202 | 173.92 ± 8.12 g | 180.64 g |

Process assumptions: **four perimeters, four top/bottom layers, 20% core infill, 0.4 mm extrusion width and 0.2 mm layers (estimate)**. Totals include **11.44 g hardware (guess)**; hardware uncertainty is additional. All exceed the **120 g target (estimate requirement)**.

- Broad-wall sweeps pass. Finite front, angled and some lower-side paths fail; worst keep-out gaps are **−20 mm sphere / −9 mm edge (CAD)**.
- Camera margins: **8.30° / 0.86° / 8.02° (CAD)**; disputed-height endpoint minimum **0.78° (CAD)** beyond the assumed FOV and margin.
- Steering/suspension minimum: **2.13 / 2.09 / 2.13 mm (CAD)** under the documented guessed motion.
- Sampled shell lift passes every variant; removal time remains unknown.
- Minimum audited flat-stock thickness **2.40 mm (CAD)**; roof open area **74.26% (CAD)**; bodywork bottom **30 mm (CAD)**.
- All parts fit the **180 mm cubic bed (estimate requirement)**.

Print dimensions below are **CAD mm**; exact individual dimensions are in `PRINT.md`.

| Part family | Print envelope | Orientation |
|---|---|---|
| Side panels | 154 or 138 × 136.8 × 2.4 | Broad face down |
| Roof panels | 154 or 138 × 166.4 × 2.4 | Broad face down |
| Tail | 161.6 × 136.8 × 2.4 | Broad face down |
| Nose strips | 161.6 × 19 or 12.8 × 2.4 | Broad face down |
| Splices | 36 × 12 × 5 | Nut bosses up |
| Cleats | 12 × 12 × 12 | Seam axis vertical |
| Variant jaws | Within 32.85 × 39.8 × 11.4 | Vehicle x axis vertical |

BOM: **39 printed parts—9 panels, 16 cleats, 6 splices, 8 jaw pieces (CAD counts)**. Nylon hardware: **44 M3×10 socket screws, 4 M3×12 thumb screws, 4 M3×16 socket screws, 52 nuts (CAD counts and nominal mm lengths)**.

## LEFT

Front/angled intrusion, lower-side openings and mass remain failures. Some ports require additional jaw removal. SD extraction, timed removal, strength, cooling, handling and independently combined disputed dimensions remain unverified.

Fit-check checklist:

- [ ] Measure plate, pins, camera pose and tyres; adjust the documented constants.
- [ ] Check printed fits, hardware engagement/protrusion and clamp grip.
- [ ] Exercise full steering/suspension travel; inspect every cable and ribbon.
- [ ] Try actual plugs, SD extraction and a battery swap.
- [ ] Time shell removal against **60 seconds (estimate requirement)**.
- [ ] Weigh the assembly; assess whole-car CG, temperature and controlled-load behaviour.

## DECISIONS

- Ventilated PETG panels provide broad-wall and rollover stand-off.
- Replaceable nose strips and panels accept abrasion and damage.
- Plate-edge jaws attach without drilling or new metal.
- The open front preserves camera view but fails narrow-object exclusion.
- Rejected solid hood: weight/heat; bare hoop: side exposure; opaque lens grille: blocked view; FDM window: unverified optics.

## BLOCKED

No deliverable-generation task remains blocked. Full acceptance requires resolving intrusion/mass and obtaining physical fit and load-test evidence.

Files:

- [README.md](/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra/out_bodywork/README.md)
- [checks.json](/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra/out_bodywork/checks.json), [CHECKS.md](/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra/out_bodywork/CHECKS.md), [CLEARANCES.csv](/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra/out_bodywork/CLEARANCES.csv)
- [PRINT.md](/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra/out_bodywork/PRINT.md), [mass_print_estimate.json](/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra/out_bodywork/mass_print_estimate.json), [bom.json](/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra/out_bodywork/bom.json)
- [build_bodywork.py](/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra/out_bodywork/build_bodywork.py), [rebuild.sh](/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra/out_bodywork/rebuild.sh)
- [bodywork.blend](/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra/out_bodywork/bodywork.blend), [assembly.glb](/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra/out_bodywork/assembly.glb), [assembled-on-car STL](/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra/out_bodywork/assembled_on_car_mm.stl), [print STLs](/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra/out_bodywork/stl)
- [Renders](/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra/out_bodywork/renders): `hero.png`, `exploded.png`, `section.png`, `worst_contact.png`
- [LOG.md](/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra/out_bodywork/LOG.md)