# Recommended merge: compact upper shell plus targeted lower guards

Use Fable's compact two-piece upper shell and replaceable mouth bars as the starting architecture, with Astra's wider hazard coverage, 2.4 mm loaded sections and strict finite-path checks. Neither delivered design is ready to declare the electronics protected in track crashes.

Do **not** combine the complete Astra box with the complete Fable cage. That duplicates structure, adds mass high on the car and leaves an unvalidated load path. Drop Astra's 16 separate cleats, six splices and 52-nut assembly. Drop the assumption that tyres alone protect all side/rear hazards, the unqualified 45%-mass bumper assumption, the zero-reserve camera aperture, and cable-point deletion as a fit solution.

## Proposed parts and interfaces

A planning layout has **10 printed parts**: upper cage, nose, two sacrificial bars, two keepers, two lower side guards, one rear cable/LED guard and one ribbon/cable retention carrier. Integrate the roof rails and mounting bosses into the cage/nose. Target 14–16 M3 screws with retained inserts, rather than 52 nuts; four captive release screws, one hex-key size. Counts are a design budget, not a completed BOM. PETG remains the common mass basis; TPU bars are an optional separately weighed/tested variant.

Preserve the no-drill plate-edge attachment and distribute clamp load along both edges. Borrow Astra's separate retained-clamp/service approach only where it improves removal. Do not transmit bumper force through the camera upright or Pi standoffs. Trace the load through the nose's side rails, cage, keepers, original plate, adapter and pins; the stock printed plate and pins still need a load-capacity test. A bumper that bottoms out on the camera bracket is unacceptable.

## Parameter starting points — estimates, not measured fit

| Parameter | Proposed starting point / constraint |
|---|---|
| Loaded frame, keeper and boss stock | At least 2.4 mm continuous material; 1.6 mm only for non-load-bearing infill panels. Use ribs/sections, not broad solid walls, to recover stiffness. |
| Roof guard | Two integrated longitudinal rails plus transverse ties; ≥10 mm post-deflection fragile clearance, using ≥3 mm assumed hull movement initially. Keep rigid stack and retained cable loops ≥15 mm below the relevant impact surface where practical. |
| Lattice openings | Start with Fable's 9 mm slots and ≥2.5 mm bars; verify the actual mesh with 15 mm finite capsules. Dimensions alone do not certify a thin beam. |
| Mouth | Parameterize about a **measured** entrance pupil and measured FOV. Use fallback 120×80 + 5° until measured; retain ≥2° additional geometric reserve or an equivalent worst-case position/pitch tolerance budget. Fable's 11 mm front-wall lead is only a starting point, not an accepted final clearance. |
| Bumper | Start with 12 mm proud, 5 mm intended sacrificial stroke; check the geometrically crushed shape and an additional 3 mm hull allowance. Coupon-test force versus stroke. No asserted 150–250 N or 1 J capacity without tests. |
| Camera mounting | Make position adjustable only within a measured rigid bracket envelope. Reducing FOV or moving the camera cannot be assumed without validating the driving image and cable. A clear aperture always leaves some thin-object paths; the original brief may remain incompatible with the fallback FOV and opaque FDM guards. |
| Lower side guards | Protect battery/ESC/servo leads between wheels; start around vehicle x=40…105 mm, z≥30 mm, with y and upper attachment derived from measured motion. Extend only where the actual tyre/linkage envelope plus ≥3 mm fit reserve permits. These are local guards, not full-height box walls. |
| Rear guard | Reach behind the actual LED/lead bundle; start near vehicle x≈−40…−45 mm for the rear contact plane. Bridge forward to plate attachments above the rear wheel envelope. Derive height and width from real lead endpoints, not the upper cage's existing rear wall. Must fit a 180 mm bed as one part or split/rebudget it. |
| Cable retention | Model all 22 flexible leads and CSI ribbon continuously, with unchanged connector endpoints. The 11 mm inset is a goal only where routing permits it. Provide smooth ribbon support, strain relief and accessible service slack; verify actual bend radius and routing length. |
| Motion | Screen ±35°, +12/−8 mm and 27 mm tyre width until measured; also check the union with Fable's +15/−10 mm range. Use real steering pivots and shock/linkage kinematics when available. |
| Printing | Every part within 180³ mm; four perimeters, four top/bottom layers, 20% core. Repair all nonmanifold nose features; reorient the left keeper with its broad web on the bed or redesign the lip. Verify bridges and M3 holes in the slicer. |

## Mass budget

The audited Fable starting point is about **128–131 g including the common 11.44 g hardware guess**, with its malformed nose represented by a closed-volume proxy. Allow roughly 12–18 g for two lower side guards and the rear guard, 2–3 g for cable retention, and 5–9 g for loaded ribs, aperture/joint revisions and printability fixes. This gives a **150–165 g planning range on the same hardware allowance**, before any extra real hardware mass. Part budget: 10; allow 10–12 if the rear guard cannot fit or mount reliably as one part. These are engineering budgets, not mesh/slicer results, and do not meet 120 g.

Reaching 120 g would require a measured narrower FOV, a revised camera/stack layout, a substantially lighter structure or an explicit relaxation of coverage. Do not achieve it by crediting 20% infill in thin stock or deleting protected wiring.

## Why specification only

A credible merged print within approximately 30 minutes of Blender work is not feasible from these inputs. The nose needs a substantive manifold/printability correction; its aperture has essentially no reserve at its chosen optical origin; a complete rear/lower guard needs new load-bearing attachments and real cable endpoints; and the disputed steering/suspension envelopes already conflict. A quick union of the existing meshes would be easy to display but would not implement this recommendation. No merged STL, render, mass claim or test pass has been invented. The review includes a concrete parameter and mass/part budget for the next CAD iteration.

## Measurements and acceptance before that iteration is released

1. Plate top height/roll, true plate thickness/edge access, adapter/body-pin locations and slack, and the strength/condition of the existing printed plate.
2. Camera lens entrance-pupil position, camera pitch and roll, actual horizontal/vertical FOV in the driving mode, and bracket flex; measure the lens-to-mouth clearance after assembly.
3. Full steering lock, pivot positions, maximum bump/droop, tyres including spikes, shock/linkage swept volumes, and minimum gaps under manual articulation.
4. Photographs/dimensions of installed Pi/HAT/cooler, all connectors and continuous cable/ribbon routes with endpoints, service slack and bend limits; particularly rear LED, battery leads, steering leads and CSI loop.
5. Car mass/CG, representative test speed, and low-energy bumper/roof coupon loads. Record first damage location and peak displacement before claiming a 3 mm hull allowance.
6. Sliced wall/bridge/hole inspection, weighed print plus actual hardware, live camera image at tolerance extremes, thermal run, actual battery/SD/port access, and a timed removal trial.

Release gate: rerun this entire protocol with preserved cable routes and corrected solids; include new roof pitch/roll and oblique mouth paths, actual car-contact sensitivity and ground-valid paths; retain every failure explicitly. A measured full-car improvement is the goal, not optimizing this finite grid's pass count.
