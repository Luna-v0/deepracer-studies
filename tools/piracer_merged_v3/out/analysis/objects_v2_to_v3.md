# Object comparison: v2_out.json -> v3_out.json

515 objects in A, 513 in B, 513 common; 503 unchanged (bbox centre and extent within 0.001 mm), 10 changed, 0 added, 2 removed.

| object | type | bbox centre delta xyz (mm) | extent delta xyz (mm) | note |
|---|---|---|---|---|
| COLLISION_esc | MESH | -0.010, +0.000, +0.000 | +0.020, +0.000, +0.000 |  |
| Motor_lead_neg | CURVE | +0.903, +0.015, -0.000 | +1.805, +0.030, -0.000 | route deviation (Hausdorff) 2.00 mm |
| PWM0_ESC_lead_0 | CURVE | -1.750, +2.850, +2.723 | -0.411, +6.102, +2.428 | route deviation (Hausdorff) 8.69 mm |
| PWM0_ESC_lead_1 | CURVE | +1.589, +4.201, +1.236 | +0.736, +8.393, +5.476 | route deviation (Hausdorff) 14.26 mm |
| PWM1_steering_lead_0 | CURVE | -1.968, +0.018, +0.724 | +2.988, -0.047, -1.469 | route deviation (Hausdorff) 16.03 mm |
| PWM1_steering_lead_1 | CURVE | -1.731, +0.019, -0.003 | +3.462, -0.046, -0.006 | route deviation (Hausdorff) 16.03 mm |
| PWM1_steering_lead_2 | CURVE | -1.495, +0.019, -0.730 | +3.936, -0.046, +1.456 | route deviation (Hausdorff) 16.03 mm |
| Studio_camera_50mm | CAMERA | -93.776, +95.447, +68.170 | +0.000, +0.000, +0.000 |  |
| VIN_pigtail_black | CURVE | -5.082, -1.497, +0.262 | +10.146, -3.159, +0.453 | route deviation (Hausdorff) 16.81 mm |
| VIN_pigtail_red | CURVE | -5.167, -0.665, +0.399 | +10.321, -1.481, +0.704 | route deviation (Hausdorff) 18.73 mm |

Added in B: none

Removed in B: Dashed_assembly_guides_mounting_points, Studio_cyclorama
