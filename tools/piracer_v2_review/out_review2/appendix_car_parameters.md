# Appendix — PiRacer geometry, uncertainty, and measurement status

Audited 2026-10-27 against merged model v2, `dispute_set: astra`, `deck_roll_deg: 0`. This is a **photo-measured model with stated uncertainties and an illustrative electronics installation**, not a dimensional inspection of a completed vehicle.

Coordinates: rear axle centre projected onto the ground is the origin; +X forward, +Y vehicle left, +Z up. Heights refer to the photographed stationary condition, not an arbitrary suspension load. Tracks are tyre centre-plane separations. Tyre radius includes tread tips; it is not a calibrated loaded rolling radius. Dimensions are millimetres unless another unit is shown.

**Uncertainty convention.** The adjudication ranges below are method/sensitivity envelopes, not confidence intervals. Listed “SD” values are the source model's conservative allowances, often including judgment; widened engineering allowances are explicitly identified. They are correlated and must not be combined as independent Gaussian measurements. Where incompatible low/high height branches exist, retain both: a nominal value ± its SD does not replace the branch range. Unmeasured quantities remain unknown even when the renderer/simulator needs a placeholder.

The four status labels requested for this appendix are used literally. **Measured from photos** includes derived photo/CAD fits, with their assumptions stated. **From the user's CAD** includes the user's caliper readings preserved in the accompanying CAD documentation; those are identified explicitly and are not photo measurements. **Assumed** includes illustrative hardware and nominal manufacturer dimensions for an installation whose actual variant has not been inspected. **Placeholder, not measured** means no empirical vehicle value is available.

Source abbreviations (all local, offline):

- **P**: [v2 parameters](../v2/piracer_params.yaml), including `dimensions`, `stack`, `assembly_illustrative`, and `placeholders`. **S**: [exported simulator parameters](../v2/out/simulator_params.yaml).
- **A**: [cross-tool adjudication](../context/2026-10-22-adjudication.md). **R**: [previous independent review and #13 sensitivities](../context/2026-10-23-astra-review-of-merged.md). **F**: [original seven-photo fit](../out/analysis/fit.json).
- **Plate**: [PiMount v1.3-Plate-NoLegs.stl](<../inputs/pimount_cad/PiMount v1.3-Plate-NoLegs.stl>); **Front**: [PiMount v1.3-Front.stl](<../inputs/pimount_cad/PiMount v1.3-Front.stl>); **Back**: [PiMount v1.3-Back.stl](<../inputs/pimount_cad/PiMount v1.3-Back.stl>).
- **Adapter**: [adapter STL](../inputs/pimount_cad/PiMount-Adapter-R7buggy-v2.stl), [generator constants](../inputs/pimount_cad/PiMount-Adapter-R7buggy-v2.gen.py), and [user's caliper/assembly documentation](../inputs/pimount_cad/PiMount-Adapter-R7buggy.md).
- **Pi drawing**: [RP-003475-WP-1](../v2/inputs/docs/RP-003475-WP-1-Transitioning-from-Pi3-to-Pi4.pdf), printed p.5 / PDF p.6, inspected in this audit. **Build doc**: [supplied Raspberry Pi assembly instructions](../inputs/docs/raspberry_pi.md).
- **Audit**: [this independent final report](../REPORT.md), [measured saved objects](analysis/merged_objects.json), [CAD hole extraction](analysis/plate_top_boundary_loops.json), and [ribbon geometry probe](analysis/electronics_geometry_audit.json).

Photo identifiers refer to the GPS-stripped copies. The seven fit photographs and #13–15 were visually inspected during this audit; historical fitting results are attributed to F/A/R rather than presented as new measurements here.

| Photo | Local file | Role |
|---|---|---|
| #3 | [20261018_170235.jpg](../out/photos/20261018_170235.jpg) | Deck/top view; fitted |
| #5 | [20261018_170244.jpg](../out/photos/20261018_170244.jpg) | Deck and conflicting tape/tyre reference; fitted |
| #6 | [20261018_170248.jpg](../out/photos/20261018_170248.jpg) | Deck oblique view; fitted |
| #8 | [20261018_170638.jpg](../out/photos/20261018_170638.jpg) | Bare chassis top view; fitted |
| #9 | [20261018_170653.jpg](../out/photos/20261018_170653.jpg) | Bare chassis and tape; fitted |
| #11 | [20261018_170703.jpg](../out/photos/20261018_170703.jpg) | Bare chassis side/oblique; fitted |
| #12 | [20261018_170708.jpg](../out/photos/20261018_170708.jpg) | Opposite bare chassis view; fitted |
| #13 | [20261018_170716.jpg](../out/photos/20261018_170716.jpg) | Rear tyre/tape evidence, not imposed on the seven-photo model |
| #14 | [20261018_170733.jpg](../out/photos/20261018_170733.jpg) | Stock electronics and connectors, qualitative evidence |
| #15 | [20261018_170738.jpg](../out/photos/20261018_170738.jpg) | Pack, motor leads and controller, qualitative evidence |

## Vehicle envelope and chassis

| Quantity | Value or range | Stated uncertainty | Status | Source photos or file | What would settle it |
|---|---|---|---|---|---|
| Wheelbase | **156.3 mm** | SD 4 mm; cross-tool nominal agreement 156–156.3 | **measured from photos** | #3,5,6,8,9,11,12; F, P, A | Measure front-to-rear axle-centre distance on each side. |
| Front track | **149–155 mm**; model 150.5 | P SD 5 mm; A range is a sensitivity envelope | **measured from photos** | Seven fit photos; A | Outer tyre-face span at hub height minus measured tyre width. |
| Rear track | **147–151 mm**; model 150.1 | P SD 4 mm; A favours this over 139 | **measured from photos** | Seven fit photos; A | Same span/width measurement at rear axle. |
| Overall width, neutral steering | **166–182 mm** conservative derived envelope; model 171.1 | P SD 6 mm does not cover all tyre-width alternatives; range = max track 149–155 + tyre width 17–27, not a joint posterior | **measured from photos** | Seven fit photos; A; P `overall_width` | Measure maximum sidewall-to-sidewall span with wheels straight. |
| Rear outer width, #13 evidence | **154–174 mm** engineering envelope; estimator outputs about 157–171 | R estimate 164 ±10 mm, not imposed on model; model rear track + width = 170.6 | **measured from photos** | #13; R; P `evidence_not_applied` | Ruler across rear outer faces at hub height. |
| Wheel envelope radius | **27.7–30.3 mm** (model allowance interval); competing nominal ≈30 | P nominal 28.95, SD 1.3 mm; A says radius agreement is not independently settled | **measured from photos** | Seven fit photos; A, P | Measure tread-tip diameter and loaded hub height separately. |
| Wheel envelope diameter | **55.3–60.5 mm** (twice the radius allowance interval) | P nominal 57.91, SD 2.6 mm; derived and correlated with radius | **measured from photos** | Seven fit photos; P | Caliper across opposite tread tips at several rotations. |
| Maximum tyre width | **17–27 mm, unresolved**; rendered nominal 20.55 | P SD 4 mm; #13 synthesis 23 ±4; methods distinguish tread face from sidewall | **measured from photos** | Seven fit photos + #13; A, R | Caliper across widest sidewalls and separately across tread face, target ±0.2 mm. |
| Effective loaded rolling radius | **Unknown** | No measured uncertainty; do not substitute envelope radius without validation | **placeholder, not measured** | No loaded rolling experiment in supplied data | Measure distance rolled over several revolutions under operating load. |
| Bare chassis/tyre envelope length | About **214.2 mm** | P SD 5 mm; excludes camera upright | **measured from photos** | Seven fit photos; P | Measure rear-to-front tyre extremities, neutral steering. |
| Overall assembled length | About **259.9 mm**, provisional | P SD 6 mm; CAD overhang plus photo-fitted chassis, conditional on deck pose | **measured from photos** | #3,5,6,8,9; Front, Back; P | Measure complete-car extremities at operating load. |
| Overall height | About **134–159 mm**, conditional on plate-height branches and fixed pitch; model 156.7 | Derived by shifting model height with plate 55–80; stored SD 6 mm is too narrow for branch uncertainty; pitch adds uncertainty | **measured from photos** | #3,6; Front; A, P | Ground-to-highest-point ruler measurement after mounting electronics. |
| Tub floor/underside height | **19–24 mm**; model 22.3 | P SD 5 mm; A range 19–24 | **measured from photos** | #8,9,11,12, especially #11/12; A | Measure ground to tub underside; do not confuse it with interior floor surface. |
| Static tub ground clearance | **19–24 mm** under the photographed condition | Same datum/uncertainty as tub underside; not minimum clearance through suspension travel | **measured from photos** | #11,12; A, P | Feeler/ruler under tub with battery installed and car settled. |
| Rail top height | **30–35 mm**; model 32.3 | P SD 4 mm; forcing 50 is disfavoured in A | **measured from photos** | #8,9,11,12; A | Ruler from ground to the same central rail top datum. |
| Front shock-tower/cap top height | **61–69 mm**; model 65.1 | P SD 5 mm; combined bare-view evidence spans 63.0–66.6 before allowance | **measured from photos** | #8,9,11,12; A | Ground-to-front shock-cap top with settled suspension. |
| Rear shock-tower/cap top height | **61–69 mm**; model 64.9 | P SD 5 mm; same A evidence envelope | **measured from photos** | #8,9,11,12; A | Ground-to-rear shock-cap top under the same load. |
| Rear body-pin top height | **47–71 mm, unresolved**; model 66.8 | P SD 4 mm is conditional; top views favour 54–58, side views 66–69 | **measured from photos** | #8,9,11,12; A | Measure ground to pin top or adapter underside at its socket. |
| Rear body-pin longitudinal position | **11.1 mm** forward of rear axle | P SD 4 mm | **measured from photos** | #8,9,11,12; F, P | Measure rear axle centre to pin axis. |
| Tub transverse width | About **80.3 mm** | P SD 4 mm; local tapered outline matters | **measured from photos** | #8,9,11,12; P | Caliper across specified tub sidewall station. |
| Tub longitudinal extent | About **111–127 mm**; model 119 | P SD 8 mm; ends partly obscured, approximate outline | **measured from photos** | #8,9,11,12; P | Measure moulded tub endpoints with components removed. |
| Tub floor thickness | **2–4 mm assumed**; model 3 | P SD 1 mm; underside not measured | **assumed** | P `tub_floor_thickness` | Caliper on exposed floor edge or a section measurement. |
| Tub sidewall thickness | **1.5–3.5 mm assumed**; model 2.5 | P SD 1 mm; photos do not resolve it | **assumed** | P `tub_sidewall_thickness`; #11/12 only qualitative | Caliper on accessible wall lip. |
| Shock lower-anchor height | **25.1–45.1 mm** allowance interval; model 35.1 | P SD 10 mm; #11 retains a large anchor residual | **measured from photos** | Seven fit photos; P; Audit overlays | Measure pivot centre height and suspension pose directly. |
| Shock lower-anchor transverse span | About **77.3 mm** | P SD 5 mm | **measured from photos** | Seven fit photos; F, P | Measure left/right lower pivot centres. |

## Mount, deck, and calibrated CAD datums

| Quantity | Value or range | Stated uncertainty | Status | Source photos or file | What would settle it |
|---|---|---|---|---|---|
| Body-pin centre spacing | **125.8 mm** | SD 0.2 mm; user's 129.8 outer-edge reading minus 4.0 diameter | **from the user's CAD** | Adapter documentation: caliper measurement, 2026-09-30 | Repeat centre spacing near bases and tips to detect leaning pins. |
| Body-pin diameter | **4.0 mm** | P SD 0.1 mm allowance | **from the user's CAD** | Adapter generator/documentation, user's caliper reading | Repeat with caliper at several orientations. |
| Rear pin physical height above its base | **13.0 mm** | P SD 0.5 mm conservative allowance; repeatability not supplied | **from the user's CAD** | Adapter documentation, user's caliper reading | Repeat base-to-tip caliper measurement. |
| Front pin physical height above its base | **15.0 mm** | P SD 0.5 mm conservative allowance | **from the user's CAD** | Adapter documentation, user's caliper reading | Repeat base-to-tip measurement; do not treat this as ground height. |
| Adapter length | **196.8 mm design** | P SD 0.4 mm print allowance | **from the user's CAD** | Adapter STL/generator | Measure printed part; nominal CAD is already defined. |
| Adapter width | **60.0 mm design** | P SD 0.3 mm print allowance; original author marked available-width choice ESTIMATE | **from the user's CAD** | Adapter STL/generator | Check printed width and actual full-lock component clearances. |
| Adapter thickness | **4.0 mm design** | P SD 0.2 mm print allowance | **from the user's CAD** | Adapter generator | Measure printed thickness. |
| Adapter socket bore diameter | **6.6 mm drawn**, about 6.3 expected printed | P SD 0.3 mm; intentionally loose, not the 4 mm pin diameter | **from the user's CAD** | Adapter generator/documentation | Measure bore after printing and quantify fit on the pins. |
| Adapter socket drop | **5–7 mm assumed working interval**; design 6 | P SD 1 mm; author explicitly marked ESTIMATE | **assumed** | Adapter `SOCKET_DROP`; P | Measure required engagement and adapter seating on this chassis. |
| Plate length | **110.0 mm design** | P SD 0.3 mm print allowance | **from the user's CAD** | Plate STL; independently extracted boundary | Measure printed longitudinal bounds. |
| Plate width | **107.5 mm design** | P SD 0.3 mm print allowance | **from the user's CAD** | Plate STL; Audit hole/boundary extraction | Measure printed transverse bounds. |
| Plate thickness | **4.0 mm design** | P SD 0.2 mm print allowance | **from the user's CAD** | Plate STL, z=12–16 in source frame | Measure printed plate thickness. |
| Pi mounting-hole longitudinal pitch in board pattern | **58.0 mm design** | No measured print SD for these holes; use ±0.3 mm as an explicitly assumed print allowance | **from the user's CAD** | Plate holes at (−42.8,−4) and (15.2,−4); Audit | Caliper between printed hole centres and trial-fit actual board. |
| Pi mounting-hole transverse pitch in board pattern | **49.0 mm design** | Same assumed ±0.3 mm print allowance | **from the user's CAD** | Plate holes at (−42.8,−4) and (−42.8,45); Audit | Check printed centre spacing. |
| Pi matching plate-hole diameter | **2.4 mm nominal CAD** | No measured print SD; assumed ±0.3 mm allowance, shrink may be systematic | **from the user's CAD** | Three independently extracted Plate loops; Audit | Pin gauge/drill-shank check after printing. |
| Number of matching Pi plate holes | **3** | Exact CAD count; fourth position (15.2,45) absent, not “four plate holes” | **from the user's CAD** | Plate STL; Audit | Inspect print; fourth unscrewed spacer is an assembly assumption. |
| Upright local footprint length | **116.10 mm design** | P SD 0.3 mm print allowance; includes overhang | **from the user's CAD** | Front STL | Measure print against the same local footprint datum. |
| Upright local footprint width | **54.0 mm design** | P SD 0.3 mm print allowance | **from the user's CAD** | Front STL | Measure print. |
| Upright local height | **81.51 mm design** | P SD 0.3 mm print allowance; before deck tilt, not ground height | **from the user's CAD** | Front STL | Measure printed upright in its local frame. |
| Plate top height at longitudinal/transverse centre | **55–80 mm, unresolved**; 70–80 only if bar-over-cap seating is confirmed; model 77.8 | **±12 mm engineering allowance on the high branch**, not a CI and not a substitute for the low branch | **measured from photos** | #3,5,6; A, R; P | **Ground-to-plate-top ruler reading at the centre station; take both side edges to expose roll.** |
| Deck/adapter underside datum height | About **47–72 mm**, derived from plate 55–80 minus ≈8 mm | P SD 12 mm engineering allowance; correlated with plate top | **measured from photos** | #3,5,6; Adapter/Plate; A, P | Ground-to-adapter underside at the specified centre datum. |
| Plate height above rail top | **20–50 mm** branch envelope; model 45.5 | Derived from plate 55–80 minus rail 30–35; P SD 7 mm is only conditional | **measured from photos** | A; #3,5,6,8,9,11,12; P | Measure vertical plate-to-rail separation at a common station. |
| Plate height above tub underside | **31–61 mm** branch envelope; model 55.5 | Derived from plate 55–80 minus underside 19–24; P SD 7 mm is conditional | **measured from photos** | A; #3,6,11,12; P | Measure both datums on the assembled car. |
| Deck pitch | About **−3.0 to +1.0°** allowance interval; model −0.97° | P SD 2°; positive means front rises | **measured from photos** | #3,5,6; F, P | Measure front/rear plate heights over a known longitudinal separation. |
| Deck roll | **−4 to +4° assumed allowance interval**; model 0° | Engineering SD 4°; shared fit 0.888 ±1.354° formal does not identify true mechanical roll | **assumed** | #3,5,6; R; P `deck_roll_deg` | Left/right plate top heights at the same longitudinal station. |

## Camera and illustrative electronics

| Quantity | Value or range | Stated uncertainty | Status | Source photos or file | What would settle it |
|---|---|---|---|---|---|
| Camera aperture/hole-centre ground height | **111–136 mm, unresolved**; ≥129 only with the cap-seating argument; high-branch hole ≈134.2 | A range, not a CI; inherits plate-height and pitch ambiguity | **measured from photos** | #3,5,6 + Front; A, R | Ruler from ground to aperture centre. |
| Installed optical/lens-centre height | **Unknown**; approximately **110–136 mm** candidate envelope only if the assumed 4 mm protrusion is correct; rendered 133.1 | P **15 mm engineering SD** on high branch; not an observed lens, and actual mounting may exceed this envelope | **assumed** | Front + #3,5,6 registration; A, R, P `camera_z` | Measure ground to optical centre after mounting the actual camera. |
| Lens longitudinal position X | **220.8–236.8 mm** assumed allowance interval; model 228.8 | P SD 8 mm; follows CAD aperture and unobserved lens offset | **assumed** | Front; P `camera_x` | Measure installed lens centre relative to rear axle. |
| Lens lateral position Y | **−6 to +6 mm** assumed allowance interval; model 0 | P engineering SD 6 mm; roll +4° shifts it −4.60 mm | **assumed** | P `camera_y`; Audit roll test | Measure installed lens relative to chassis centreline. |
| Camera optical pitch, down positive | About **8–24° assumed allowance interval**; model 15.97° | P SD 8°; CAD face normal is 15° down before deck correction, actual camera absent | **assumed** | Front; #3,6 deck registration; P | Installed-camera pose calibration or measured optical-axis inclination. |
| Camera optical roll | **−5 to +5° assumed allowance interval**; model 0 | P engineering SD 5° | **assumed** | P `camera_roll_deg`; no mounted-camera photo | Calibrate with a level target after final mounting. |
| Camera optical yaw | **−3 to +3° assumed allowance interval**; model 0 | P SD 3° | **assumed** | P `camera_yaw_deg`; no mounted-camera photo | Measure/calibrate optical axis relative to vehicle heading. |
| Optical-centre protrusion from aperture datum | **Unknown; renderer assumes 4 mm** | No separately measured SD; covered only provisionally by camera-position allowances, not a justified physical range | **assumed** | P camera-pose methods; R | Identify camera/lens and measure actual optical-centre offset. |
| Pi PCB length | **85.0 mm nominal** | P SD 0.2 mm nominal allowance; drawing verifies design, not installed board revision | **assumed** | Pi drawing, P `pi_pcb_length` | Confirm actual Pi model/revision and board bounds. |
| Pi PCB width | **56.0 mm nominal** | P SD 0.2 mm nominal allowance | **assumed** | Pi drawing, P `pi_pcb_width` | Confirm actual board/revision. |
| Pi PCB thickness | **1.4–1.8 mm assumed interval**; nominal 1.6 | P SD 0.2 mm; not established by the viewed plan drawing | **assumed** | P `pi_pcb_thickness` | Measure board thickness with caliper. |
| HAT PCB length | **64.5–65.5 mm assumed interval**; nominal 65 | P SD 0.5 mm; no local HAT mechanical drawing verifies it | **assumed** | P `hat_pcb_length`; Build doc identifies board family only | Obtain revision-specific drawing or measure actual HAT. |
| HAT PCB width | **56.0–57.0 mm assumed interval**; nominal 56.5 | P SD 0.5 mm, unverified nominal | **assumed** | P `hat_pcb_width` | Measure actual HAT. |
| HAT PCB thickness | **1.4–1.8 mm assumed interval** | P nominal 1.6, SD 0.2 mm | **assumed** | P `hat_pcb_thickness` | Caliper on actual PCB. |
| Camera PCB width | **24.5–25.5 mm assumed interval**; nominal 25 | P SD 0.5 mm conditional on Camera Module 2; actual module variant unspecified | **assumed** | P `camera_board_width`; Build doc permits multiple modules | Identify module and measure its outline. |
| Camera PCB height | **23.5–24.5 mm assumed interval**; nominal 24 | P SD 0.5 mm conditional on module identity | **assumed** | P `camera_board_height` | Identify module and measure its outline. |
| Pi standoff height above plate | **5–11 mm assumed interval**; model 8 | P SD 3 mm; stack not photographed | **assumed** | P `pi_standoff_height` | Measure installed standoffs and PCB seating. |
| HAT-to-Pi PCB separation | **17–27 mm assumed interval**; model 22 | P SD 5 mm; cooling/header clearance is unverified in actual hardware | **assumed** | P `hat_stack_height`; Build doc | Measure complete header/cooler stack, including tolerances. |
| CSI ribbon cable length | **200–250 mm prescribed cable range**; design route 249.87, mesh centreline 249.07 | No statistical SD; route assumed, insertion/slack not demonstrated | **assumed** | Build doc; Audit ribbon probe | Fit an actual FFC with insertion depth, allowed creases and strain relief. |
| Tail LED X position | **−24.0 to +6.0 mm assumed allowance interval**; saved marker −9.02 | 15 mm assumed position SD; inherited P dimension −13 is stale for v2 placement | **assumed** | Back; saved `tail_LED_ESTIMATE` in Audit; P | Mount the chosen module/holder, then measure. |
| Tail LED Y position | **−10 to +10 mm assumed allowance interval**; saved marker 0 | 10 mm assumed SD | **assumed** | Saved marker; P | Inspect actual holder and lateral location. |
| Tail LED Z position | **90.7–120.7 mm assumed allowance interval**; saved marker 105.70 | 15 mm assumed SD; inherited P dimension 101.78 is stale; additionally correlated with deck height | **assumed** | Back; saved marker in Audit; P | Measure module/LED after mounting and resolving deck height. |

## Dynamic quantities: no measured vehicle values

| Quantity | Value or range | Stated uncertainty | Status | Source photos or file | What would settle it |
|---|---|---|---|---|---|
| Complete operating mass | **Unknown**; optional simulation guess **0.7–1.5 kg**, centred 1.1 | P placeholder SD 0.4 kg; `mass_kg` remains null | **placeholder, not measured** | P `placeholders.mass_kg`; S | Weigh complete car with battery, boards, camera, fasteners and cables. |
| Centre of mass X | **Unknown**; geometric-proxy guess **64.7–104.7 mm**, centred 84.7 | P assumed SD 20 mm, not a physical confidence bound | **placeholder, not measured** | S `com_placeholder_m`; P | Axle load measurements / balance experiment with final assembly. |
| Centre of mass Y | **Unknown**; proxy guess **−19 to +21 mm**, centred 1.0 | P assumed SD 20 mm | **placeholder, not measured** | S; P | Left/right wheel-load or lateral balance measurement. |
| Centre of mass Z | **Unknown**; proxy guess **35.6–75.6 mm**, centred 55.6 | P assumed SD 20 mm; equal-density overlapping collision pieces do not measure mass distribution | **placeholder, not measured** | S; P | Tilt/load-transfer or suspension-independent balance experiment. |
| Steering lock | **Unknown**; simulation guess **17–33°**, centred 25° | P placeholder SD 8°; #9 is not a full-lock calibration; `steering_lock_deg` remains null | **placeholder, not measured** | P; S; R | Measure both front-wheel angles at commanded left/right limits under load. |

**Interpretation limits.** The low plate branch is retained as evidence, not averaged with the high branch and not certified as a collision-free assembly with the present internals. #13 slightly favours a narrower tyre but does not eliminate 27 mm. The deck/lens/tyre dimensions must therefore remain ranges in a dissertation. Do not use the phone-camera calibration from the measurement photographs as the installed Pi camera's intrinsics or field of view.

The claimed full wiring clearance also requires qualification: the independent audit finds five overlapping conductor pairs within same-lead groups, one round-wire bend-radius failure, marginal FFC length, and a collision compound with 50 closed surfaces / 49 vertex-connected groups. These are model limitations, not measurements of a wired vehicle. The tail marker rows use the actual saved v2 scene rather than blindly repeating unchanged but stale legacy dimension fields.

**Most valuable next measurement:** ground-to-plate-top height at the plate's longitudinal midpoint, with the assembled car settled on a flat surface. If accessible, take both side edges in the same operation; their mean gives centre height and their difference resolves roll. A target reading precision of about ±0.5 mm is a proposed measurement target, not an achieved uncertainty.
