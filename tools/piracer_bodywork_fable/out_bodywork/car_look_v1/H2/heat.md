# Heat: first-order estimate for the Pi 4B under the H2 body (ESTIMATE; measure before trusting)

Lumped steady state as in styled_v1/heat.md: inside air at a uniform rise over ambient; buoyancy over the stack height
(104 mm, grille centre to roof) drives a flow through the series opening A_eff = 10.5 cm2 (counted intake throat
18.0 cm2 x Cd 0.6, exhaust throat 101.0 cm2 x Cd 0.45); the skin (0.166 m2 x 7.0 W/m2K) conducts the rest.
The body floor is open under the whole plate (the brief's "wheels exposed" body sits on the plate edge only): that is an uncounted
second intake, so the standing-car column is pessimistic. Moving: ram pressure on the forward-facing grille (eff. 0.25).

| quantity | open air | body, car standing | body, car moving 2.0 m/s | sealed body (no vents) |
|---|---|---|---|---|
| inside-air rise over ambient (K) | 0 | 4.7 | 2.7 | 5.6 |
| vent flow (l/s) | - | 0.19 | 1.06 | 0 |
| SoC at 25 C ambient (C) | 61 | 71 | 64 | > 80 (throttles) |
| body penalty on the SoC (K) | - | +10 | +3 | - |

Counted openings (face area, mm2): {"window_rear_quarter_exhaust": 2400, "window_door_exhaust": 4291, "fender_gills_intake": 512, "rear_window_exhaust": 2976, "tail_lamp_slots_exhaust": 1056, "centre_led_slot": 288, "roof_slots_exhaust": 1920, "grille_intake": 1440}; intake = 19.5 cm2, exhaust = 129.3 cm2 (targets 60 / 60).
Airflow path: grille (front, low) and fender gills behind the front arches -> nose cavity over the bracket -> around the Pi stack (the
inner sill walls stop at X 50, the body is 25-35 mm outboard of the stack) -> louvred side windows (mid height), rear window louvres and
roof slots (high, rear). Nothing points at the ground after a roll except the open floor.

## Measurement protocol (real car)
1. Same ambient and battery state, camera + inference running: `vcgencmd measure_temp` every 10 s for 10 min: (a) body off, (b) body on,
   (c) body on with the roof slots and rear window taped (shows what the high exhaust does), (d) a 1 m/s fan from the front at grille height.
   Log `vcgencmd get_throttled` at the end of each run.
2. Accept if (b) - (a) <= 12 K at 10 min and (b) stays < 75 C; else add an active cooler first, then open the lower front panel as a wider grille.
