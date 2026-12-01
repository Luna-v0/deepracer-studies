"""First-order thermal ESTIMATE for the Pi 4B under the styled shell (lumped, steady state). No Blender. Reads the vent areas from
checks.json (notes) and writes heat.json + heat.md. Every number here is an ESTIMATE with the stated assumptions; the measurement
protocol in heat.md is what decides. Usage: python3 heat.py [checks.json]"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
cj = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "checks.json")
R = json.load(open(cj)); N = R["notes"]; D = R["derived"]; G = R["design"]

# ---- assumptions (tags) ------------------------------------------------------------------------------------------------------
Q_PI = 6.5            # W, ESTIMATE: Pi 4B 4-core load + HAT idle (Pi 4B stress ~6-7 W at the USB-C; HAT PWM driver < 0.3 W)
Q_SOC = 4.0           # W, ESTIMATE: share dissipated at the SoC package (rest: PMIC, RAM, USB/Ethernet, LDOs spread over the PCB)
R_SOC_AIR_OPEN = 9.0  # K/W, ESTIMATE: 20x20x7 passive heatsink on a Pi 4 SoC in still room air with the HAT 10 mm above (vendor-type data
                      #      for 20 mm heatsinks: 8-12 K/W). Open-air bare SoC would be ~14 K/W.
R_PCB_AIR_OPEN = 7.0  # K/W, ESTIMATE: the rest of the board (85x56 PCB both faces, natural convection + radiation)
T_AMB = 25.0          # C, assumption for the table
RHO, CP = 1.17, 1005.0   # air at ~30 C
G_ = 9.81; BETA = 1 / 303.0
CD_LOUVRE = 0.45      # ESTIMATE: discharge coefficient of a raked 8 mm louvre with a lip (sharp-edged orifice 0.6, extra turning loss)
CD_HEX = 0.6          # ESTIMATE: short hex cells (2.4 long, 9 wide): near an orifice
U_SHELL = 7.0         # W/m2K, ESTIMATE: shell outer surface to ambient (natural convection ~5 + radiation ~2 at small dT)
V_CAR = 2.0           # m/s, ESTIMATE: typical track speed for the "moving" column (ram pressure 0.5 rho v^2 on the intake louvres)
RAM_EFF = 0.15        # ESTIMATE: fraction of the ram pressure that survives the louvre turning and the plenum (louvres face sideways)

A_in = N["vent_intake_throat_cm2"] * 1e-4          # m2 (throat = the perpendicular opening of the raked louvres)
A_out = N["vent_exhaust_throat_cm2"] * 1e-4
A_in_face = N["vent_intake_cm2"]; A_out_face = N["vent_exhaust_cm2"]
# stack height: centre of the intake rows (Pi level) to the roof honeycomb
rows = N["louvre_rows_B_Z"]
z_in = (rows[0][0] + rows[1][1]) / 2 / 1000.0
z_out = G["Z_roof_out"] / 1000.0
H = max(0.02, z_out - z_in)
# effective series opening: 1/A_eff^2 = 1/(Cd_in A_in)^2 + 1/(Cd_out A_out)^2
A_eff = 1.0 / math.sqrt(1.0 / (CD_LOUVRE * A_in) ** 2 + 1.0 / (CD_HEX * A_out) ** 2)
# shell outer area (approx.): a box of the hull dimensions
L = (G["X_front_out"] - G["X_rear_out"]) / 1000.0; Wd = 2 * G["W_out"] / 1000.0; Hh = G["Z_roof_out"] / 1000.0
A_shell = 2 * Hh * L + 2 * Wd * Hh + Wd * L
UA = U_SHELL * A_shell


def solve(dp_extra=0.0):
    """Inside-air temperature rise dT over ambient: Q = rho cp Vdot dT + UA dT, Vdot = A_eff sqrt(2 (rho g beta H dT + dp_extra) / rho)."""
    dT = 10.0
    for _ in range(200):
        dp = RHO * G_ * BETA * H * dT + dp_extra
        vdot = A_eff * math.sqrt(2 * max(dp, 0) / RHO)
        dT_new = Q_PI / (RHO * CP * vdot + UA)
        dT = 0.5 * dT + 0.5 * dT_new
    return dT, vdot, dp


dT_still, vdot_still, dp_still = solve()
dT_move, vdot_move, dp_move = solve(RAM_EFF * 0.5 * RHO * V_CAR ** 2)
# SoC over the local air: in the shell the air past the heatsink is slower than free convection in open air -> +15 % on R (ESTIMATE)
R_soc_shell = R_SOC_AIR_OPEN * 1.15
soc_open = T_AMB + Q_SOC * R_SOC_AIR_OPEN
soc_shell_still = T_AMB + dT_still + Q_SOC * R_soc_shell
soc_shell_move = T_AMB + dT_move + Q_SOC * R_SOC_AIR_OPEN
# sealed box (what a solid shell would do): no vent flow
dT_sealed = Q_PI / UA
out = dict(tag="ESTIMATE", assumptions=dict(Q_pi_W=Q_PI, Q_soc_W=Q_SOC, R_soc_air_open_KpW=R_SOC_AIR_OPEN, R_soc_in_shell_KpW=R_soc_shell, T_amb_C=T_AMB,
                                             Cd_louvre=CD_LOUVRE, Cd_hex=CD_HEX, U_shell_Wm2K=U_SHELL, shell_area_m2=round(A_shell, 4), v_car_mps=V_CAR, ram_eff=RAM_EFF),
           vents=dict(intake_face_cm2=A_in_face, exhaust_face_cm2=A_out_face, intake_throat_cm2=round(A_in * 1e4, 1), exhaust_throat_cm2=round(A_out * 1e4, 1),
                      A_eff_cm2=round(A_eff * 1e4, 1), stack_height_mm=round(H * 1000, 1), total_face_cm2=N["vent_area_total_cm2"], total_throat_cm2=N["vent_throat_total_cm2"]),
           results=dict(inside_air_rise_still_K=round(dT_still, 1), vent_flow_still_lps=round(vdot_still * 1000, 2), stack_pressure_still_Pa=round(dp_still, 3),
                        inside_air_rise_moving_K=round(dT_move, 1), vent_flow_moving_lps=round(vdot_move * 1000, 2),
                        inside_air_rise_sealed_K=round(dT_sealed, 1),
                        soc_open_air_C=round(soc_open, 1), soc_in_shell_still_C=round(soc_shell_still, 1), soc_in_shell_moving_C=round(soc_shell_move, 1),
                        soc_penalty_still_K=round(soc_shell_still - soc_open, 1), soc_penalty_moving_K=round(soc_shell_move - soc_open, 1),
                        throttle_C=80.0),
           uncertainty="+-10 K on every absolute SoC temperature (R_soc and Q_soc are the dominant unknowns); the shell PENALTY (+5..+12 K still, "
                       "+2..+6 K moving) is the more robust number. The model's cooler (20x20x7 passive, under the HAT with 10.3 mm clearance) is "
                       "ASSUMED (yaml: 'the recommended active cooler is not modelled'); an active cooler (fan) makes the shell penalty ~+2 K.",
           airflow_path="cool air: lower louvre rows (B Z 11..30, both flanks, raked 45 deg down-and-out) -> the 19 mm Pi/HAT gap and the plate strips "
                        "-> across the SoC heatsink (under the HAT) -> up both sides of the stack (10-18 mm between the stack edge and the wall) and "
                        "through the HAT's rear/front edges -> plenum 20 mm above the stack -> roof honeycomb (74 cells) + the upper louvre rows + rear louvres.")
json.dump(out, open(os.path.join(os.path.dirname(cj), "heat.json"), "w"), indent=1)
md = f"""# Heat: first-order estimate for the Pi 4B under the styled shell (ESTIMATE; measure before trusting)

Model: lumped steady state. Inside air at a uniform rise dT over ambient; buoyancy (stack height {H*1000:.0f} mm between the intake rows and the roof)
drives a vent flow through the series opening A_eff = {A_eff*1e4:.1f} cm2 (intake throat {A_in*1e4:.1f} cm2 x Cd {CD_LOUVRE}, exhaust throat {A_out*1e4:.1f} cm2 x Cd {CD_HEX});
the shell skin ({A_shell:.3f} m2 x {U_SHELL} W/m2K) conducts/radiates the rest. SoC = inside air + Q_soc x R_soc. Pi load {Q_PI} W, SoC share {Q_SOC} W.

| quantity | open air | shell, car standing | shell, car moving {V_CAR} m/s | solid shell (no vents) |
|---|---|---|---|---|
| inside-air rise over ambient (K) | 0 | {dT_still:.1f} | {dT_move:.1f} | {dT_sealed:.1f} |
| vent flow (l/s) | - | {vdot_still*1000:.2f} | {vdot_move*1000:.2f} | 0 |
| SoC at {T_AMB:.0f} C ambient (C) | {soc_open:.0f} | {soc_shell_still:.0f} | {soc_shell_move:.0f} | > 80 (throttles) |
| shell penalty on the SoC (K) | - | +{soc_shell_still-soc_open:.0f} | +{soc_shell_move-soc_open:.0f} | - |

Uncertainty: {out['uncertainty']}

Vent areas (face / throat): intake {A_in_face} / {A_in*1e4:.1f} cm2, exhaust {A_out_face} / {A_out*1e4:.1f} cm2, total {N['vent_area_total_cm2']} / {N['vent_throat_total_cm2']} cm2.
Targets from the brief for this pass: total >= 232 (first design), intake >= 60, exhaust >= 60: see checks_table.md for the verdict.

Airflow path: {out['airflow_path']}
Plenum: roof inner {G['Z_roof_in']:.1f} mm above the plate = {G['Z_roof_in']-D['stack_rigid_top']:.1f} mm above the stack's rigid top (jumper housings) and
{G['Z_roof_in']-D['stack_bb'][1][2]+ (D['stack_bb'][1][2]-31.7):.0f} mm above the HAT PCB. The cooler-to-HAT gap (10.3 mm in the model) is set by the user's stacking header, not by the shell:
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
"""
open(os.path.join(os.path.dirname(cj), "heat.md"), "w").write(md)
print(json.dumps(out["results"], indent=1)); print("vents", out["vents"])
