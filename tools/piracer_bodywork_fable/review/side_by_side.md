# Both designs under Fable's check protocol (same harness, same model, same impactor set, same rules)

Columns: design / car variant. Rules: 64 impactor cases (flat walls yaw 0-90 both ends and sides, roof planes tilt 0-45, 40 mm sphere from 15 directions on a 4 mm grid, 15 mm edge in 12 orientations); pass = effective clearance >= 5 mm front/side/rear, >= 10 mm roof, after deflection (hull 1 mm, declared sacrificial bars 5 mm or geometrically crushed); FOV 120 x 80 + 5 deg; steering 25 deg lock, +15/-10 mm; cables as modelled vs dressed >= 11 mm inside each design's OWN hull.

Astra's part groups: BUMPER_LOWER = bumper_lower strip, BUMPER_UPPER = eyebrow strip, KEEPER_* = jaws, CAGE = rear module, NOSE = front module (see harness_on_astra.py).

| check | fable / astra | fable / fable | fable / roll4 | astra / astra | astra / fable | astra / roll4 |
|---|---|---|---|---|---|---|
| sweep as_modelled: failed / 64 | 14 / 64 | 13 / 64 | 14 / 64 | 5 / 64 | 6 / 64 | 5 / 64 |
| sweep as_modelled: min eff mm (worst case) | -0.7 (sphere40 roof -> CSI_white_16mm_ribbon) | -0.5 (edge15 roof_along_x -> CSI_white_16mm_ribbon) | -0.6 (edge15 roof_along_x -> CSI_white_16mm_ribbon) | -0.0 (sphere40 front -> Camera_lens_glass) | -0.0 (sphere40 front -> Camera_lens_glass) | -0.0 (sphere40 front -> Camera_lens_barrel) |
| sweep ribbon_dressed: failed / 64 | 0 / 64 | 0 / 64 | 0 / 64 | 5 / 64 | 6 / 64 | 5 / 64 |
| sweep ribbon_dressed: min eff mm (worst case) | 6.4 (sphere40 roof_roll30_left -> CSI_white_16mm_ribbon) | 5.8 (sphere40 roof_roll30_left -> Waveshare_Servo_Driver_HAT_P) | 5.9 (sphere40 roof_roll30_left -> CSI_white_16mm_ribbon) | -0.0 (sphere40 front -> Camera_lens_glass) | -0.0 (sphere40 front -> Camera_lens_glass) | -0.0 (sphere40 front -> Camera_lens_barrel) |
| sweep dressed_bumpers_crushed: failed / 64 | 1 / 64 | 1 / 64 | 1 / 64 | 5 / 64 | 6 / 64 | 5 / 64 |
| sweep dressed_bumpers_crushed: min eff mm (worst case) | 5.8 (sphere40 roof_pitch30_nose -> Camera_lens_glass) | 5.7 (sphere40 roof_pitch30_nose -> Camera_lens_glass) | 6.5 (sphere40 roof_pitch30_nose -> Camera_lens_glass) | -0.0 (sphere40 front -> Camera_lens_glass) | -0.0 (sphere40 front -> Camera_lens_glass) | -0.0 (sphere40 front -> Camera_lens_barrel) |
| min eff, dressed+crushed: wall_front/rear(0-45) | 18.5 / req 5 ok (yaw0_front_left: Camera_lens_barrel) | 18.0 / req 5 ok (yaw0_front_left: Camera_lens_barrel) | 18.5 / req 5 ok (yaw0_front_left: Camera_lens_barrel) | 12.4 / req 5 ok (yaw0_front_left: Camera_lens_barrel) | 22.8 / req 5 ok (yaw0_front_left: Camera_lens_barrel) | 12.4 / req 5 ok (yaw0_front_left: Camera_lens_barrel) |
| min eff, dressed+crushed: wall_side(60-90) | 39.4 / req 5 ok (yaw90_front_left: Raspberry_Pi_4_PCB_85x) | 39.2 / req 5 ok (yaw90_front_left: Raspberry_Pi_4_PCB_85x) | 38.2 / req 5 ok (yaw60_front_right: Camera_Module_2_nomina) | 21.2 / req 5 ok (yaw90_front_left: CSI_white_16mm_ribbon) | 21.0 / req 5 ok (yaw90_front_left: CSI_white_16mm_ribbon) | 23.8 / req 5 ok (yaw90_front_left: CSI_white_16mm_ribbon) |
| min eff, dressed+crushed: wall_roof | 18.3 / req 10 ok (roof_tilt0_phi0: Camera_Module_2_nomina) | 18.6 / req 10 ok (roof_tilt0_phi0: Camera_Module_2_nomina) | 20.3 / req 10 ok (roof_tilt0_phi0: Camera_Module_2_nomina) | 20.9 / req 10 ok (roof_tilt0_phi0: Camera_Module_2_nomina) | 35.1 / req 10 ok (roof_tilt0_phi0: Camera_Module_2_nomina) | 20.3 / req 10 ok (roof_tilt0_phi0: Camera_Module_2_nomina) |
| min eff, dressed+crushed: sphere_front | 5.8 / req 5 ok (front_down20: Camera_lens_glass) | 5.7 / req 5 ok (front_yaw45_right: Camera_lens_glass) | 6.5 / req 5 ok (front: Camera_lens_glass) | -0.0 / req 5 FAIL (front: Camera_lens_glass) | -0.0 / req 5 FAIL (front: Camera_lens_glass) | -0.0 / req 5 FAIL (front: Camera_lens_barrel) |
| min eff, dressed+crushed: sphere_rear | 10.4 / req 5 ok (rear_yaw45_left: CSI_white_16mm_ribbon) | 10.4 / req 5 ok (rear_yaw45_left: Waveshare_Servo_Driver) | 10.5 / req 5 ok (rear_yaw45_left: CSI_white_16mm_ribbon) | 14.9 / req 5 ok (rear_yaw45_left: CSI_white_16mm_ribbon) | 12.3 / req 5 ok (rear_yaw45_left: CSI_white_16mm_ribbon) | 19.2 / req 5 ok (rear_yaw45_left: CSI_white_16mm_ribbon) |
| min eff, dressed+crushed: sphere_side | 10.2 / req 5 ok (left: CSI_white_16mm_ribbon) | 10.5 / req 5 ok (left: Waveshare_Servo_Driver) | 10.5 / req 5 ok (left: Waveshare_Servo_Driver) | 14.7 / req 5 ok (left: CSI_white_16mm_ribbon) | 10.7 / req 5 ok (left: CSI_white_16mm_ribbon) | 19.2 / req 5 ok (left: CSI_white_16mm_ribbon) |
| min eff, dressed+crushed: sphere_roof | 8.6 / req 10 FAIL (roof_pitch30_nose: Camera_lens_glass) | 8.9 / req 10 FAIL (roof_pitch30_nose: Camera_lens_glass) | 8.8 / req 10 FAIL (roof_pitch30_nose: Camera_lens_glass) | 16.3 / req 10 ok (roof_pitch30_nose: Camera_lens_barrel) | 5.3 / req 10 FAIL (roof_pitch30_nose: CSI_white_16mm_ribbon) | 16.1 / req 10 ok (roof_pitch30_nose: Camera_lens_barrel) |
| min eff, dressed+crushed: edge_front | 10.0 / req 5 ok (front_horizontal: Camera_lens_barrel) | 10.0 / req 5 ok (front_horizontal: Camera_lens_barrel) | 10.0 / req 5 ok (front_horizontal: Camera_lens_barrel) | 10.0 / req 5 ok (front_horizontal: Camera_lens_barrel) | 17.7 / req 5 ok (front_yaw45_vertical: CSI_white_16mm_ribbon) | 10.0 / req 5 ok (front_horizontal: Camera_lens_barrel) |
| min eff, dressed+crushed: edge_rear | 21.3 / req 5 ok (rear_horizontal: Camera_Module_2_nomina) | 18.4 / req 5 ok (rear_horizontal: Camera_Module_2_nomina) | 21.9 / req 5 ok (rear_horizontal: Camera_Module_2_nomina) | 94.4 / req 5 ok (rear_vertical: Balance_JST_XH_3pin_pa) | 19.8 / req 5 ok (rear_vertical: CSI_white_16mm_ribbon) | 94.8 / req 5 ok (rear_vertical: Balance_JST_XH_3pin_pa) |
| min eff, dressed+crushed: edge_side | 11.1 / req 5 ok (left_horizontal: Waveshare_Servo_Driver) | 11.1 / req 5 ok (left_horizontal: Waveshare_Servo_Driver) | 11.1 / req 5 ok (left_horizontal: Waveshare_Servo_Driver) | 17.7 / req 5 ok (left_vertical: CSI_white_16mm_ribbon) | 17.7 / req 5 ok (left_vertical: CSI_white_16mm_ribbon) | 20.3 / req 5 ok (left_horizontal: CSI_white_16mm_ribbon) |
| min eff, dressed+crushed: edge_roof | 12.6 / req 10 ok (roof_along_x: Raspberry_Pi_4_PCB_85x) | 12.7 / req 10 ok (roof_along_x: Raspberry_Pi_4_PCB_85x) | 11.2 / req 10 ok (roof_along_x: Waveshare_Servo_Driver) | 20.9 / req 10 ok (roof_along_y: Camera_Module_2_nomina) | 19.2 / req 10 ok (roof_along_x: CSI_white_16mm_ribbon) | 20.3 / req 10 ok (roof_along_x: Camera_Module_2_nomina) |
| FOV min margin deg (req 5) / points inside | 5.0 / 0 | 5.0 / 0 | 5.0 / 0 | 15.3 / 0 | 7.46 / 0 | 14.91 / 0 |
| steering+susp: tyre envelope to body mm | 9.2 (CAGE) | 7.1 (KEEPER_L) | 10.0 (CAGE) | 8.8 (NOSE) | 7.8 (KEEPER_R) | 8.9 (NOSE) |
| shocks/towers to body mm | 19.1 | 12.9 | 17.8 | 32.2 | 32.3 | 32.2 |
| body lowest point z mm (chassis ~19-22) | 65.3 (KEEPER_L) | 48.4 (KEEPER_L) | 65.8 (KEEPER_R) | 30.0 (NOSE) | 30.0 (BUMPER_LOWER) | 30.0 (CAGE) |
| port access free fraction: usb_ethernet_right | 0.83 | 0.83 | 0.83 | 0.67 | 0.42 | 0.25 |
| port access free fraction: usb_c_rear | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| port access free fraction: micro_hdmi_rear | 1.00 | 1.00 | 1.00 | 0.75 | 0.75 | 0.75 |
| port access free fraction: audio_rear | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.71 |
| port access free fraction: sd_card_left | 0.78 | 0.78 | 0.78 | 0.33 | 0.78 | 0.67 |
| port access free fraction: power_switch_left | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| port access free fraction: battery_connector | 1.00 | 0.25 | 1.00 | 1.00 | 1.00 | 1.00 |
| port access free fraction: gpio_top | 0.50 | 0.50 | 0.50 | 0.50 | 1.00 | 0.50 |
| static min clearance to body: fragile | 0.0 | 0.0 | 0.0 | 10.1 | 10.1 | 9.6 |
| static min clearance to body: cable | 0.0 | 0.0 | 0.0 | 9.8 | 6.1 | 10.2 |
| static min clearance to body: tub | 24.8 | 3.1 | 26.1 | 28.0 | 12.5 | 26.0 |
| static min clearance to body: tyre | 19.8 | 9.3 | 20.1 | 7.2 | 7.7 | 7.2 |
| static min clearance to body: hard | 0.2 | 0.0 | 0.2 | 0.1 | 0.2 | 0.1 |
| interferences (hard/tyre/tub < 0.15 mm) | 0 | 1 Motor_540_size_can | 0 | 1 PiMount_plate_exact_STL | 0 | 1 PiMount_plate_exact_STL |
| cables outside own hull (dressed rule): ribbon pts / cable pts dropped | 1760 / 60990 | 1763 / 60654 | 1759 / 61010 | 0 / 0 | 0 / 0 | 137 / 0 |
| wall thickness p20 mm (CAGE, NOSE) | 1.6, 1.6 | 1.6, 1.6 | 1.6, 1.6 | 2.4, 2.4 | 2.4, 2.4 | 2.4, 2.4 |

## Every case that fails for either design (set dressed_bumpers_crushed, car variant astra)

| kind | dir | req | fable eff (fragile) | astra eff (fragile) |
|---|---|---|---|---|
| sphere40 | front | 5 | 6.4 (Camera_lens_glass) | -0.0 FAIL (Camera_lens_glass) |
| sphere40 | front_yaw45_left | 5 | 6.4 (Camera_lens_glass) | -0.0 FAIL (Camera_lens_barrel) |
| sphere40 | front_yaw45_right | 5 | 6.4 (Camera_lens_glass) | -0.0 FAIL (Camera_lens_glass) |
| sphere40 | front_down20 | 5 | 5.8 (Camera_lens_glass) | -0.0 FAIL (Camera_lens_barrel) |
| sphere40 | front_up20 | 5 | 6.6 (Camera_lens_glass) | 0.0 FAIL (Camera_lens_barrel) |
| sphere40 | roof_pitch30_nose | 10 | 8.6 FAIL (Camera_lens_glass) | 16.3 (Camera_lens_barrel) |

## As-modelled failures (model cable routes), set as_modelled, car variant astra

- fable: 14 failures: sphere40 front -0.0, sphere40 left -0.0, sphere40 roof -0.0, sphere40 front_yaw45_left -0.0, sphere40 front_down20 0.9, sphere40 front_up20 0.0, sphere40 roof_pitch30_nose -0.0, sphere40 roof_pitch30_tail 0.0, sphere40 roof_roll30_left 0.0, sphere40 rear_yaw45_left 0.0, edge15 left_horizontal -0.7, edge15 left_vertical 0.2, edge15 roof_along_x 0.1, edge15 front_yaw45_vertical 0.2
- astra: 5 failures: sphere40 front -0.0, sphere40 front_yaw45_left -0.0, sphere40 front_yaw45_right -0.0, sphere40 front_down20 -0.0, sphere40 front_up20 0.0

## Mass on the common basis (Astra's voxel method, same settings, both STL sets; + 11.44 g hardware guess)

| design | printed PETG 4 perim / 20 % g | + hardware g | printed solid g | solid + hardware g | note |
|---|---|---|---|---|---|
| fable (all 6 parts PETG) | 119.8 | **131.3** | 136.2 | 147.6 | own README basis (hull solid, bars TPU x 0.45, no hardware) = 121.6; bars TPU x 0.45 + hardware = 124.2 |
| astra / astra (39 parts) | 162.0 | **173.5** | 168.9 | 180.3 | Astra's own report: 173.5 / solid 180.3 |
| astra / fable (39 parts) | 165.1 | **176.6** | 172.0 | 183.4 | Astra's own report: 176.6 / solid 183.4 |
| astra / roll4 (39 parts) | 162.5 | **173.9** | 169.2 | 180.6 | Astra's own report: 173.9 / solid 180.6 |

Per part (PETG 4 perimeters / 20 %):
| part | fable g | | part | astra g |
|---|---|---|---|---|
| CAGE | 56.3 | | roof_rear | 19.2 |
| NOSE | 38.6 | | roof_front | 17.7 |
| BUMPER_UPPER | 10.6 | | side_R_rear | 16.8 |
| BUMPER_LOWER | 7.3 | | side_L_rear | 16.5 |
| KEEPER_L | 5.3 | | tail_grille | 16.2 |
| KEEPER_R | 1.7 | | side_R_front | 13.9 |
|  |  | | side_L_front | 13.6 |
|  |  | | eyebrow | 5.0 |
|  |  | | bumper_lower | 4.7 |
|  |  | | roof_splice_-1 | 1.6 |
|  |  | | roof_splice_1 | 1.6 |
|  |  | | side_splice_1_114 | 1.6 |
|  |  | | side_splice_1_146 | 1.6 |
|  |  | | side_splice_-1_146 | 1.6 |
|  |  | | side_splice_-1_114 | 1.6 |
|  |  | | rear_cleat_1_144 | 1.0 |
|  |  | | rear_cleat_-1_144 | 1.0 |
|  |  | | front_cleat_-1_160 | 1.0 |
|  |  | | front_cleat_1_160 | 1.0 |
|  |  | | roof_cleat_1_232 | 1.0 |
|  |  | | roof_cleat_-1_232 | 1.0 |
|  |  | | roof_cleat_-1_-20 | 1.0 |
|  |  | | roof_cleat_1_-20 | 1.0 |
|  |  | | rear_cleat_1_48 | 1.0 |
|  |  | | rear_cleat_-1_48 | 1.0 |
|  |  | | front_cleat_1_40 | 1.0 |
|  |  | | front_cleat_-1_40 | 1.0 |
|  |  | | roof_cleat_1_140 | 1.0 |
|  |  | | roof_cleat_-1_140 | 1.0 |
|  |  | | roof_cleat_1_70 | 1.0 |
|  |  | | roof_cleat_-1_70 | 1.0 |
