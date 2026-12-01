# Object comparison: v2_out_fable.json -> v3_out_fable.json

513 objects in A, 513 in B, 513 common; 504 unchanged (bbox centre and extent within 0.001 mm), 9 changed, 0 added, 0 removed.

| object | type | bbox centre delta xyz (mm) | extent delta xyz (mm) | note |
|---|---|---|---|---|
| COLLISION_esc | MESH | -0.010, +0.000, +0.000 | +0.020, +0.000, +0.000 |  |
| Motor_lead_neg | CURVE | +0.904, +0.018, -0.002 | +1.809, +0.037, -0.003 | route deviation (Hausdorff) 2.00 mm |
| PWM0_ESC_lead_0 | CURVE | -2.545, +2.717, +2.012 | -2.124, +6.169, +3.927 | route deviation (Hausdorff) 8.69 mm |
| PWM0_ESC_lead_1 | CURVE | +2.273, +4.134, +1.013 | +2.673, +8.312, +5.982 | route deviation (Hausdorff) 14.26 mm |
| PWM1_steering_lead_0 | CURVE | -2.228, +0.047, +0.716 | +2.975, -0.054, -1.398 | route deviation (Hausdorff) 16.03 mm |
| PWM1_steering_lead_1 | CURVE | -1.858, +0.046, +0.010 | +3.715, -0.055, +0.019 | route deviation (Hausdorff) 16.03 mm |
| PWM1_steering_lead_2 | CURVE | -1.488, +0.046, -0.696 | +4.455, -0.056, +1.436 | route deviation (Hausdorff) 16.03 mm |
| VIN_pigtail_black | CURVE | -5.021, -1.497, +0.011 | +10.021, -3.159, +0.357 | route deviation (Hausdorff) 16.81 mm |
| VIN_pigtail_red | CURVE | -5.117, -0.665, +0.133 | +10.223, -1.481, +0.307 | route deviation (Hausdorff) 18.73 mm |

Added in B: none

Removed in B: none
