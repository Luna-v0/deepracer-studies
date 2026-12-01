# Final geometric check tables

All clearance/angle/count/size results in this file are **CAD**. Input pose dimensions are inherited **photo_fit/CAD**; motion is **guess**; deflection, FOV and probe choices are **estimate**. PASS means this stated screen passed. Overall full-brief result: **FAIL**.

| CAD screen / result | astra | fable | roll4 |
| --- | --- | --- | --- |
| Static protected-object noninterference | PASS | PASS | PASS |
| Broad-wall sweep | PASS | PASS | PASS |
| Finite-impactor failed / tested paths (CAD) | 760 / 7431 — FAIL | 517 / 6390 — FAIL | 774 / 8202 — FAIL |
| FOV minimum extra angular margin (CAD degrees) | 8.30 | 0.86 | 8.02 |
| Wheel/suspension conservative minimum (CAD mm; guessed motion) | 2.13 | 2.09 | 2.13 |
| Bodywork lowest point (CAD mm) | 30.00 | 30.00 | 30.00 |
| Bed fit / closed print meshes | PASS | PASS | PASS |
| Sampled shell lift (CAD; timing UNKNOWN) | PASS | PASS | PASS |
| SD-card extraction | UNKNOWN | UNKNOWN | UNKNOWN |
| Mass target | FAIL | FAIL | FAIL |

| Protected group — minimum shell gap (CAD mm) | astra | fable | roll4 |
| --- | --- | --- | --- |
| Pi | 9.29 | 9.33 | 8.72 |
| Pi_connectors | 8.90 | 8.96 | 8.42 |
| HAT | 18.99 | 13.93 | 19.20 |
| cooler | 41.69 | 37.73 | 42.32 |
| camera | 18.18 | 32.53 | 17.79 |
| ribbon | 15.11 | 15.15 | 16.13 |
| battery | 26.85 | 11.54 | 29.55 |
| ESC | 43.15 | 43.15 | 43.15 |
| servo | 27.78 | 11.38 | 24.85 |
| wiring | 8.63 | 4.96 | 9.01 |

## Flat walls

Minimum clearance across every protected-object keep-out and the tested/bounded orientations, after deflection and angular bound; CAD mm.

| Variant | Front | Left | Rear | Right | Roof |
| --- | --- | --- | --- | --- | --- |
| astra | 8.75 | 13.97 | 38.64 | 37.95 | 17.24 |
| fable | 19.09 | 13.97 | 32.60 | 37.95 | 31.39 |
| roll4 | 8.75 | 14.97 | 38.64 | 36.06 | 16.59 |

## Finite objects

Continuous approach along discrete paths; min over entire path through first shell contact plus deflection. Keep-outs are source object AABBs, so a negative result is conservative keep-out entry, not predicted damage. Capsule sampling bound already subtracted. Counts/clearances CAD; threshold assumptions estimate.

### astra

| Direction | Impactor | Required mm (estimate) | Minimum mm (CAD) | Failed / tested (CAD) | No shell contact (CAD) | Result |
| --- | --- | --- | --- | --- | --- | --- |
| front | sphere_40 | 5.0 | -20.00 | 215 / 264 | 0 | FAIL |
| front | edge_15_axis_u | 5.0 | -9.00 | 218 / 264 | 0 | FAIL |
| front | edge_15_axis_v | 5.0 | -9.00 | 180 / 264 | 0 | FAIL |
| rear | sphere_40 | 5.0 | 39.67 | 0 / 264 | 0 | PASS |
| rear | edge_15_axis_u | 5.0 | 38.84 | 0 / 264 | 0 | PASS |
| rear | edge_15_axis_v | 5.0 | 36.02 | 0 / 264 | 0 | PASS |
| left | sphere_40 | 5.0 | -20.00 | 9 / 189 | 10 | FAIL |
| left | edge_15_axis_u | 5.0 | -9.00 | 2 / 189 | 2 | FAIL |
| left | edge_15_axis_v | 5.0 | -9.00 | 8 / 189 | 8 | FAIL |
| right | sphere_40 | 5.0 | -20.00 | 9 / 189 | 11 | FAIL |
| right | edge_15_axis_u | 5.0 | -9.00 | 2 / 189 | 2 | FAIL |
| right | edge_15_axis_v | 5.0 | -9.00 | 5 / 189 | 6 | FAIL |
| roof | sphere_40 | 10.0 | 18.38 | 0 / 305 | 0 | PASS |
| roof | edge_15_axis_u | 10.0 | 17.44 | 0 / 305 | 0 | PASS |
| roof | edge_15_axis_v | 10.0 | 17.01 | 0 / 305 | 0 | PASS |
| front_left_45 | sphere_40 | 5.0 | -20.00 | 17 / 292 | 1 | FAIL |
| front_left_45 | edge_15_axis_u | 5.0 | -9.00 | 8 / 292 | 0 | FAIL |
| front_left_45 | edge_15_axis_v | 5.0 | -9.00 | 14 / 292 | 3 | FAIL |
| front_right_45 | sphere_40 | 5.0 | -20.00 | 32 / 306 | 5 | FAIL |
| front_right_45 | edge_15_axis_u | 5.0 | -9.00 | 21 / 306 | 0 | FAIL |
| front_right_45 | edge_15_axis_v | 5.0 | -9.00 | 20 / 306 | 0 | FAIL |
| roof_left_45 | sphere_40 | 10.0 | 15.90 | 0 / 334 | 0 | PASS |
| roof_left_45 | edge_15_axis_u | 10.0 | 15.06 | 0 / 334 | 0 | PASS |
| roof_left_45 | edge_15_axis_v | 10.0 | 13.45 | 0 / 334 | 0 | PASS |
| roof_right_45 | sphere_40 | 10.0 | 19.84 | 0 / 334 | 0 | PASS |
| roof_right_45 | edge_15_axis_u | 10.0 | 18.33 | 0 / 334 | 0 | PASS |
| roof_right_45 | edge_15_axis_v | 10.0 | 19.28 | 0 / 334 | 0 | PASS |

### fable

| Direction | Impactor | Required mm (estimate) | Minimum mm (CAD) | Failed / tested (CAD) | No shell contact (CAD) | Result |
| --- | --- | --- | --- | --- | --- | --- |
| front | sphere_40 | 5.0 | -20.00 | 148 / 193 | 0 | FAIL |
| front | edge_15_axis_u | 5.0 | -9.00 | 154 / 193 | 1 | FAIL |
| front | edge_15_axis_v | 5.0 | -9.00 | 77 / 193 | 0 | FAIL |
| rear | sphere_40 | 5.0 | 33.40 | 0 / 193 | 0 | PASS |
| rear | edge_15_axis_u | 5.0 | 32.80 | 0 / 193 | 0 | PASS |
| rear | edge_15_axis_v | 5.0 | 29.05 | 0 / 193 | 0 | PASS |
| left | sphere_40 | 5.0 | -20.00 | 9 / 175 | 5 | FAIL |
| left | edge_15_axis_u | 5.0 | -9.00 | 2 / 175 | 1 | FAIL |
| left | edge_15_axis_v | 5.0 | -9.00 | 1 / 175 | 1 | FAIL |
| right | sphere_40 | 5.0 | -20.00 | 4 / 175 | 5 | FAIL |
| right | edge_15_axis_u | 5.0 | -9.00 | 1 / 175 | 1 | FAIL |
| right | edge_15_axis_v | 5.0 | -9.00 | 1 / 175 | 1 | FAIL |
| roof | sphere_40 | 10.0 | 31.88 | 0 / 264 | 0 | PASS |
| roof | edge_15_axis_u | 10.0 | 31.59 | 0 / 264 | 0 | PASS |
| roof | edge_15_axis_v | 10.0 | 31.59 | 0 / 264 | 0 | PASS |
| front_left_45 | sphere_40 | 5.0 | -20.00 | 24 / 233 | 0 | FAIL |
| front_left_45 | edge_15_axis_u | 5.0 | -9.00 | 20 / 233 | 0 | FAIL |
| front_left_45 | edge_15_axis_v | 5.0 | -9.00 | 11 / 233 | 1 | FAIL |
| front_right_45 | sphere_40 | 5.0 | -20.00 | 30 / 244 | 0 | FAIL |
| front_right_45 | edge_15_axis_u | 5.0 | -9.00 | 21 / 244 | 0 | FAIL |
| front_right_45 | edge_15_axis_v | 5.0 | -9.00 | 14 / 244 | 0 | FAIL |
| roof_left_45 | sphere_40 | 10.0 | 16.05 | 0 / 320 | 0 | PASS |
| roof_left_45 | edge_15_axis_u | 10.0 | 15.06 | 0 / 320 | 0 | PASS |
| roof_left_45 | edge_15_axis_v | 10.0 | 22.75 | 0 / 320 | 0 | PASS |
| roof_right_45 | sphere_40 | 10.0 | 34.08 | 0 / 333 | 0 | PASS |
| roof_right_45 | edge_15_axis_u | 10.0 | 32.48 | 0 / 333 | 0 | PASS |
| roof_right_45 | edge_15_axis_v | 10.0 | 36.15 | 0 / 333 | 0 | PASS |

### roll4

| Direction | Impactor | Required mm (estimate) | Minimum mm (CAD) | Failed / tested (CAD) | No shell contact (CAD) | Result |
| --- | --- | --- | --- | --- | --- | --- |
| front | sphere_40 | 5.0 | -20.00 | 216 / 264 | 0 | FAIL |
| front | edge_15_axis_u | 5.0 | -9.00 | 220 / 264 | 1 | FAIL |
| front | edge_15_axis_v | 5.0 | -9.00 | 180 / 264 | 0 | FAIL |
| rear | sphere_40 | 5.0 | 39.33 | 0 / 264 | 0 | PASS |
| rear | edge_15_axis_u | 5.0 | 38.84 | 0 / 264 | 0 | PASS |
| rear | edge_15_axis_v | 5.0 | 35.75 | 0 / 264 | 0 | PASS |
| left | sphere_40 | 5.0 | -20.00 | 9 / 314 | 10 | FAIL |
| left | edge_15_axis_u | 5.0 | -9.00 | 2 / 314 | 2 | FAIL |
| left | edge_15_axis_v | 5.0 | -9.00 | 8 / 314 | 8 | FAIL |
| right | sphere_40 | 5.0 | -20.00 | 8 / 314 | 11 | FAIL |
| right | edge_15_axis_u | 5.0 | -9.00 | 2 / 314 | 2 | FAIL |
| right | edge_15_axis_v | 5.0 | -9.00 | 5 / 314 | 6 | FAIL |
| roof | sphere_40 | 10.0 | 17.24 | 0 / 305 | 0 | PASS |
| roof | edge_15_axis_u | 10.0 | 16.79 | 0 / 305 | 0 | PASS |
| roof | edge_15_axis_v | 10.0 | 16.39 | 0 / 305 | 0 | PASS |
| front_left_45 | sphere_40 | 5.0 | -20.00 | 21 / 299 | 1 | FAIL |
| front_left_45 | edge_15_axis_u | 5.0 | -9.00 | 17 / 299 | 0 | FAIL |
| front_left_45 | edge_15_axis_v | 5.0 | -9.00 | 16 / 299 | 2 | FAIL |
| front_right_45 | sphere_40 | 5.0 | -20.00 | 32 / 306 | 5 | FAIL |
| front_right_45 | edge_15_axis_u | 5.0 | -9.00 | 19 / 306 | 0 | FAIL |
| front_right_45 | edge_15_axis_v | 5.0 | -9.00 | 19 / 306 | 2 | FAIL |
| roof_left_45 | sphere_40 | 10.0 | 17.04 | 0 / 334 | 0 | PASS |
| roof_left_45 | edge_15_axis_u | 10.0 | 16.06 | 0 / 334 | 0 | PASS |
| roof_left_45 | edge_15_axis_v | 10.0 | 14.90 | 0 / 334 | 0 | PASS |
| roof_right_45 | sphere_40 | 10.0 | 18.81 | 0 / 334 | 0 | PASS |
| roof_right_45 | edge_15_axis_u | 10.0 | 17.68 | 0 / 334 | 0 | PASS |
| roof_right_45 | edge_15_axis_v | 10.0 | 16.73 | 0 / 334 | 0 | PASS |

## Ports

Shell removed. A probe is the source port/battery AABB expanded by **2 mm (estimate)** and extended **120 mm (estimate)** along its approach. It tests new clamps only. After extra jaw removal, PASS still does not establish original-car/hand/plug-body access or removal time. Stations are clamp identifiers, not dimensions.

### astra

| Interface | Clamps retained | Extra jaw station(s) removed | Extra jaw screws (CAD count) | Added-bodywork corridor after removal |
| --- | --- | --- | --- | --- |
| Pi_USB_C | PASS | — | 0 | PASS |
| Pi_micro_HDMI_0 | PASS | — | 0 | PASS |
| Pi_micro_HDMI_1 | PASS | — | 0 | PASS |
| Pi_USB2_stack | FAIL | 2_R | 1 | PASS |
| Pi_USB3_stack | PASS | — | 0 | PASS |
| Pi_Ethernet_RJ45 | FAIL | 3_R | 1 | PASS |
| Pi_GPIO_40pin | PASS | — | 0 | PASS |
| Battery_main_2pin_connector_pair | PASS | — | 0 | PASS |
| ESC_power_switch | PASS | — | 0 | PASS |
| LiPo_blue_wrapped_pack | PASS | — | 0 | PASS |
| SD card | UNKNOWN | — | — | UNKNOWN |

### fable

| Interface | Clamps retained | Extra jaw station(s) removed | Extra jaw screws (CAD count) | Added-bodywork corridor after removal |
| --- | --- | --- | --- | --- |
| Pi_USB_C | PASS | — | 0 | PASS |
| Pi_micro_HDMI_0 | PASS | — | 0 | PASS |
| Pi_micro_HDMI_1 | PASS | — | 0 | PASS |
| Pi_USB2_stack | FAIL | 2_R | 1 | PASS |
| Pi_USB3_stack | FAIL | 2_R | 1 | PASS |
| Pi_Ethernet_RJ45 | FAIL | 3_R | 1 | PASS |
| Pi_GPIO_40pin | PASS | — | 0 | PASS |
| Battery_main_2pin_connector_pair | FAIL | 0_L | 1 | PASS |
| ESC_power_switch | PASS | — | 0 | PASS |
| LiPo_blue_wrapped_pack | FAIL | 0_L | 1 | PASS |
| SD card | UNKNOWN | — | — | UNKNOWN |

### roll4

| Interface | Clamps retained | Extra jaw station(s) removed | Extra jaw screws (CAD count) | Added-bodywork corridor after removal |
| --- | --- | --- | --- | --- |
| Pi_USB_C | PASS | — | 0 | PASS |
| Pi_micro_HDMI_0 | PASS | — | 0 | PASS |
| Pi_micro_HDMI_1 | PASS | — | 0 | PASS |
| Pi_USB2_stack | FAIL | 2_R | 1 | PASS |
| Pi_USB3_stack | PASS | — | 0 | PASS |
| Pi_Ethernet_RJ45 | FAIL | 3_R | 1 | PASS |
| Pi_GPIO_40pin | PASS | — | 0 | PASS |
| Battery_main_2pin_connector_pair | PASS | — | 0 | PASS |
| ESC_power_switch | PASS | — | 0 | PASS |
| LiPo_blue_wrapped_pack | PASS | — | 0 | PASS |
| SD card | UNKNOWN | — | — | UNKNOWN |

## Printing / mass

| Variant | PETG, perimeters/20% core, total g (estimate) | PLA, same process, total g (estimate) | PETG, 100% solid, total g (estimate) | Solid printed centroid x/y/z mm (CAD) |
| --- | --- | --- | --- | --- |
| astra | 173.47 ± 8.10 | 169.64 | 180.32 | 92.16 / -2.75 / 123.17 |
| fable | 176.58 ± 8.26 | 172.68 | 183.42 | 91.74 / -3.27 / 121.53 |
| roll4 | 173.92 ± 8.12 | 170.08 | 180.64 | 92.17 / -3.01 / 123.00 |

All static clearances above are conservative CAD lower bounds to the **bodywork**, not distances to a contacting impactor. Individual objects and worst-object names are retained in the CSV/JSON. The source dimensions remain nominal CAD/photo_fit.

The smallest sampled flat-stock normal-ray thickness is **2.40 mm (CAD)** against the **1.6 mm minimum (estimate requirement)**; loaded stock is **2.4 mm nominal (CAD)**, with chamfered edges. This does not establish loaded-joint strength. Roof projected free area is **36083 mm² / 74.26% (CAD)**. Cooler gap is in the table; airflow/temperature is unmeasured. All default and alternate clamp overhang screens pass, excluding numerical sliver facets below **0.0001 mm² (estimate algorithm threshold)**; slicing still needs inspection.

The lens-height endpoint screen's smallest extra angular margin is **0.78 degrees (CAD)** beyond the assumed frustum and its margin. Source-pose tyre sweeps use **27 mm width (photo_fit upper bound)**. The lift screen tests **81 poses (CAD count)** over **0–160 mm translation at 2 mm intervals (estimate sampling)**, with no surface intersections; intervals, hands and added fastener heads are not certified.

All mass totals include **11.44 g nylon hardware (guess)**. Printed-material uncertainty is **±5% (estimate)** or the larger grid discrepancy; hardware uncertainty is additional. The largest voxel-grid disagreement is **0.31 g (estimate)**. These estimates exclude brim/support/purge. The **120 g target (estimate)** fails in every variant. Centroids describe printed bodywork only; the total car CG and handling have not been measured.


The source/body audit has no intersecting source/body triangle pairs (CAD). Its scope includes original brackets, plate, motor and fasteners; new purchased fastener heads/tips and preload are excluded. The removal audit separately includes the retained printed clamps. See README for inherited model failures, unverified independent disputed combinations, timing, SD, thermal and structural limits.
