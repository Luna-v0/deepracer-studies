## DONE

Completed the [cross-review report](/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra/review/REPORT.md). All writes stayed in `review/`; 181 captured source files remain unchanged.

**Neither design meets the full brief.**

## VERIFIED

Values below follow **astra / fable / roll4 car variants**. Each design faced the same **7431 / 6390 / 8202 trajectories**.

| Common-protocol result | Astra design | Fable design |
|---|---:|---:|
| Failed paths, modelled cables | 760 / 517 / 774 | 4310 / 3615 / 4747 |
| Failed paths, optimistic dressed filter | 755 / 493 / 769 | 2661 / 2031 / 3073 |
| Camera-only failed paths | 390 / 250 / 405 | **5 / 3 / 5** |
| PETG total, g | 173.47 / 176.58 / 173.92 | 131.38 / 127.89 / 130.73† |
| Protected objects intersecting bodywork | 0 / 0 / 0 | 5 / 5 / 5 |
| Extra FOV margin at nominal origin, ° | +9.31 / +1.64 / +8.97 | −2.76 / −2.77 / −2.76 |
| Conservative motion clearance, mm | 2.13 / 2.09 / 2.13 | 0 / −1.94 / 0 |
| Printed parts | 39 | 6 |

The sweep credits **added bodywork only**, so these are not crash probabilities. Existing tyres/chassis may intercept some flagged paths.

Mass uses PETG 1.27 g/cm³, four perimeters, four top/bottom layers, 20% core infill, 0.4 mm width, 0.2 mm layers, plus **11.44 g hardware**.

† Fable’s nose is nonmanifold. Its conditional mass estimate uses a documented closed-volume reconstruction. **The ~120 g claim does not survive this common estimate.**

## FINDINGS

- **Fable protects the camera much better**, with fewer parts. But all **18 delivered print STLs and three assembly STLs are empty**. Its intended geometry was recovered from Blender for review.
- Fable’s ribbon and four leads intersect the shell. Lower/rear wiring remains exposed; motion, thin-feature and printing screens flag problems.
- Its **63/64** result depends on deleting cable points and excludes cable clearance from pass decisions. Two reported passes already have cable gaps below 5 mm.
- Fable’s nominal camera image remains clear, but its mouth has essentially **zero additional reserve** at its chosen optical origin.
- **Astra covers more rear/side hazards**, but its open front admits impactors. It is overweight, has 39 parts and 52 nuts, and has tight camera/motion margins on the disputed variant.

Likely first damage, **untested**: a narrow frontal object can strike Astra’s camera/ribbon directly; a broad hit loads its bumper cleats and plate attachment. Fable should crush its bars first, then risk nose bosses/tongue or plate attachment failure. In rollover, Astra’s roof lattice/splice joints and Fable’s thinner roof lattice/nose joint are plausible first structural failures.

## RECOMMENDATION

Keep **Fable’s compact upper shell and mouth concept**, adding **Astra-inspired lower side/rear guards**, continuous cable retention, stronger loaded sections and optical tolerance.

The [merge specification](/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra/review/MERGE_SPEC.md) budgets **about 10 parts and 150–165 g**. A credible merged print required more than a quick 30-minute CAD pass, so I specified it without inventing a checked prototype.

## LEFT

Measure optical position/FOV, actual cable routes, plate/pins, steering and suspension. Repair the nose and validate strength, cooling, access and handling physically. The dressed filter is **not a verified cable reroute**.

Files:

- [REPORT.md](/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra/review/REPORT.md)
- [PROTOCOL.md](/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra/review/PROTOCOL.md)
- [COMPARISON.csv](/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra/review/COMPARISON.csv)
- [mass_common.json](/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra/review/mass_common.json)
- [LOG.md](/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra/review/LOG.md)
- Detailed clearance, impact and print CSVs; trajectory records; recovery/proxy geometry; reproduction scripts and integrity results are linked in the report.