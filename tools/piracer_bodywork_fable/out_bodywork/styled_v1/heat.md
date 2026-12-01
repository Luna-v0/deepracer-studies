# Heat: first-order estimate for the Pi 4B under the styled shell (ESTIMATE; measure before trusting)

Model: lumped steady state. Inside air at a uniform rise dT over ambient; buoyancy (stack height 51 mm between the intake rows and the roof)
drives a vent flow through the series opening A_eff = 18.9 cm2 (intake throat 43.1 cm2 x Cd 0.45, exhaust throat 139.7 cm2 x Cd 0.6);
the shell skin (0.068 m2 x 7.0 W/m2K) conducts/radiates the rest. SoC = inside air + Q_soc x R_soc. Pi load 6.5 W, SoC share 4.0 W.

| quantity | open air | shell, car standing | shell, car moving 2.0 m/s | solid shell (no vents) |
|---|---|---|---|---|
| inside-air rise over ambient (K) | 0 | 7.8 | 2.9 | 13.6 |
| vent flow (l/s) | - | 0.30 | 1.48 | 0 |
| SoC at 25 C ambient (C) | 61 | 74 | 64 | > 80 (throttles) |
| shell penalty on the SoC (K) | - | +13 | +3 | - |

Uncertainty: +-10 K on every absolute SoC temperature (R_soc and Q_soc are the dominant unknowns); the shell PENALTY (+5..+12 K still, +2..+6 K moving) is the more robust number. The model's cooler (20x20x7 passive, under the HAT with 10.3 mm clearance) is ASSUMED (yaml: 'the recommended active cooler is not modelled'); an active cooler (fan) makes the shell penalty ~+2 K.

Vent areas (face / throat): intake 54.4 / 43.1 cm2, exhaust 166.5 / 139.7 cm2, total 220.9 / 182.8 cm2.
Targets from the brief for this pass: total >= 232 (first design), intake >= 60, exhaust >= 60: see checks_table.md for the verdict.

Airflow path: cool air: lower louvre rows (B Z 11..30, both flanks, raked 45 deg down-and-out) -> the 19 mm Pi/HAT gap and the plate strips -> across the SoC heatsink (under the HAT) -> up both sides of the stack (10-18 mm between the stack edge and the wall) and through the HAT's rear/front edges -> plenum 20 mm above the stack -> roof honeycomb (74 cells) + the upper louvre rows + rear louvres.
Plenum: roof inner 69.0 mm above the plate = 20.4 mm above the stack's rigid top (jumper housings) and
37 mm above the HAT PCB. The cooler-to-HAT gap (10.3 mm in the model) is set by the user's stacking header, not by the shell:
the "12 mm free above the cooler" of the brief cannot be met by any shell while the HAT sits over the cooler; the shell leaves the HAT's four edges open to the
flank louvres so the gap is fed from both sides.

After a roll (car on its roof): the flank louvres are vertical and 11+ mm above the plate, nothing points at the ground; the roof honeycomb faces the ground
(cells 9 mm, 2.4 deep: grit can enter only on sand); the raked slots shed water/grit when upright.

## Measurement protocol (real car)
1. Same ambient, same battery state, car static on a bench, camera + inference running (the real load), `vcgencmd measure_temp` every 10 s for 10 min:
   (a) shell off, (b) shell on, (c) shell on with the roof honeycomb taped over (shows how much the roof exhaust does), (d) if available, a 1 m/s fan
   from the front at bumper height (crude "moving" proxy). Log `vcgencmd get_throttled` at the end of each run (0x0 = never throttled).
2. Accept if (b) - (a) <= 12 K at 10 min and (b) stays < 75 C; if not: first add an active cooler (the shell's penalty with a fan is ~2 K), then
   open the two solid nose rocker panels (X 135..143) as a third intake row.
3. Repeat (b) after a 5 min drive: the moving column above predicts a smaller penalty; a larger one means the louvres are not ram-fed as assumed.
