"""First-order thermal ESTIMATE for the Pi 4B under a car-look body (lumped, steady state), adapted from styled_v1/heat.py.
No Blender. Reads the vent areas and the body extents from <concept>/checks.json, writes heat.json + heat.md next to it.
Usage: python3 heat_carlook.py <concept>/checks.json"""
import json, math, os, sys
cj = sys.argv[1]
R = json.load(open(cj)); N = R["notes"]; D = R["derived"]; E = N["body_extents_B"]

# ---- assumptions (tags), unchanged from styled_v1/heat.py ---------------------------------------------------------------------
Q_PI = 6.5            # W, ESTIMATE: Pi 4B 4-core load + HAT idle
Q_SOC = 4.0           # W, ESTIMATE: share dissipated at the SoC package
R_SOC_AIR_OPEN = 9.0  # K/W, ESTIMATE: 20x20x7 passive heatsink in still air, HAT 10 mm above
T_AMB = 25.0
RHO, CP = 1.17, 1005.0
G_ = 9.81; BETA = 1 / 303.0
CD_LOUVRE = 0.45      # ESTIMATE: raked 8 mm louvre with a lip
CD_SLOT = 0.6         # ESTIMATE: straight through-slots (grille, rear window, roof)
U_SHELL = 7.0         # W/m2K, ESTIMATE: shell outer surface to ambient
V_CAR = 2.0           # m/s, ESTIMATE
RAM_EFF = 0.25        # ESTIMATE: the grille faces forward (styled_v1's flank louvres used 0.15)
# the body is open underneath (the whole floor): that is a second, uncounted intake. The estimate below uses only the counted
# openings (grille + fender gills + hood louvres), so it is the pessimistic side.

kind = N["vent_kind"]; A = N["vent_area_mm2"]
A_in_face = sum(v for k, v in A.items() if kind[k] == "intake") / 100.0
A_out_face = sum(v for k, v in A.items() if kind[k] == "exhaust") / 100.0
A_in = N["vent_intake_throat_cm2"] * 1e-4; A_out = N["vent_exhaust_throat_cm2"] * 1e-4
# stack height: grille centre (B z of the grille) to the highest exhaust (roof slots / rear window top)
z_in = (N.get("grille_z_centre_B", -12.0)) / 1000.0
z_out = E["roof_max"] / 1000.0
H = max(0.02, z_out - z_in)
A_eff = 1.0 / math.sqrt(1.0 / (CD_SLOT * A_in) ** 2 + 1.0 / (CD_LOUVRE * A_out) ** 2)
L = (E["x"][1] - E["x"][0]) / 1000.0; Wd = 2 * E["W_max"] / 1000.0; Hh = (E["roof_max"] - E["zb_min"]) / 1000.0
A_shell = 2 * Hh * L + 2 * Wd * Hh + Wd * L
UA = U_SHELL * A_shell


def solve(dp_extra=0.0):
    dT = 10.0
    for _ in range(200):
        dp = RHO * G_ * BETA * H * dT + dp_extra
        vdot = A_eff * math.sqrt(2 * max(dp, 0) / RHO)
        dT = 0.5 * dT + 0.5 * Q_PI / (RHO * CP * vdot + UA)
    return dT, vdot, dp


dT_still, vdot_still, dp_still = solve()
dT_move, vdot_move, dp_move = solve(RAM_EFF * 0.5 * RHO * V_CAR ** 2)
R_soc_shell = R_SOC_AIR_OPEN * 1.15
soc_open = T_AMB + Q_SOC * R_SOC_AIR_OPEN
soc_still = T_AMB + dT_still + Q_SOC * R_soc_shell
soc_move = T_AMB + dT_move + Q_SOC * R_SOC_AIR_OPEN
dT_sealed = Q_PI / UA
out = dict(tag="ESTIMATE", concept=R["concept"], assumptions=dict(Q_pi_W=Q_PI, Q_soc_W=Q_SOC, R_soc_air_open_KpW=R_SOC_AIR_OPEN, T_amb_C=T_AMB, Cd_louvre=CD_LOUVRE, Cd_slot=CD_SLOT,
                                                                U_shell_Wm2K=U_SHELL, shell_area_m2=round(A_shell, 4), v_car_mps=V_CAR, ram_eff=RAM_EFF, floor_open_uncounted=True),
           vents=dict(intake_face_cm2=round(A_in_face, 1), exhaust_face_cm2=round(A_out_face, 1), intake_throat_cm2=round(A_in * 1e4, 1), exhaust_throat_cm2=round(A_out * 1e4, 1),
                      A_eff_cm2=round(A_eff * 1e4, 1), stack_height_mm=round(H * 1000, 1), by_opening=A, kinds=kind),
           results=dict(inside_air_rise_still_K=round(dT_still, 1), vent_flow_still_lps=round(vdot_still * 1000, 2), inside_air_rise_moving_K=round(dT_move, 1),
                        vent_flow_moving_lps=round(vdot_move * 1000, 2), inside_air_rise_sealed_K=round(dT_sealed, 1), soc_open_air_C=round(soc_open, 1),
                        soc_in_shell_still_C=round(soc_still, 1), soc_in_shell_moving_C=round(soc_move, 1), soc_penalty_still_K=round(soc_still - soc_open, 1),
                        soc_penalty_moving_K=round(soc_move - soc_open, 1), throttle_C=80.0),
           uncertainty="+-10 K on every absolute SoC temperature; the shell PENALTY is the robust number. The floor is open under the whole body "
                       "(uncounted intake), so the still-air case is pessimistic. Measure before trusting (protocol below).")
json.dump(out, open(os.path.join(os.path.dirname(cj), "heat.json"), "w"), indent=1)
md = f"""# Heat: first-order estimate for the Pi 4B under the {R['concept']} body (ESTIMATE; measure before trusting)

Lumped steady state as in styled_v1/heat.md: inside air at a uniform rise over ambient; buoyancy over the stack height
({H*1000:.0f} mm, grille centre to roof) drives a flow through the series opening A_eff = {A_eff*1e4:.1f} cm2 (counted intake throat
{A_in*1e4:.1f} cm2 x Cd {CD_SLOT}, exhaust throat {A_out*1e4:.1f} cm2 x Cd {CD_LOUVRE}); the skin ({A_shell:.3f} m2 x {U_SHELL} W/m2K) conducts the rest.
The body floor is open under the whole plate (the brief's "wheels exposed" body sits on the plate edge only): that is an uncounted
second intake, so the standing-car column is pessimistic. Moving: ram pressure on the forward-facing grille (eff. {RAM_EFF}).

| quantity | open air | body, car standing | body, car moving {V_CAR} m/s | sealed body (no vents) |
|---|---|---|---|---|
| inside-air rise over ambient (K) | 0 | {dT_still:.1f} | {dT_move:.1f} | {dT_sealed:.1f} |
| vent flow (l/s) | - | {vdot_still*1000:.2f} | {vdot_move*1000:.2f} | 0 |
| SoC at {T_AMB:.0f} C ambient (C) | {soc_open:.0f} | {soc_still:.0f} | {soc_move:.0f} | > 80 (throttles) |
| body penalty on the SoC (K) | - | +{soc_still-soc_open:.0f} | +{soc_move-soc_open:.0f} | - |

Counted openings (face area, mm2): {json.dumps(A)}; intake = {A_in_face:.1f} cm2, exhaust = {A_out_face:.1f} cm2 (targets 60 / 60).
Airflow path: grille (front, low) and fender gills behind the front arches -> nose cavity over the bracket -> around the Pi stack (the
inner sill walls stop at X 50, the body is 25-35 mm outboard of the stack) -> louvred side windows (mid height), rear window louvres and
roof slots (high, rear). Nothing points at the ground after a roll except the open floor.

## Measurement protocol (real car)
1. Same ambient and battery state, camera + inference running: `vcgencmd measure_temp` every 10 s for 10 min: (a) body off, (b) body on,
   (c) body on with the roof slots and rear window taped (shows what the high exhaust does), (d) a 1 m/s fan from the front at grille height.
   Log `vcgencmd get_throttled` at the end of each run.
2. Accept if (b) - (a) <= 12 K at 10 min and (b) stays < 75 C; else add an active cooler first, then open the lower front panel as a wider grille.
"""
open(os.path.join(os.path.dirname(cj), "heat.md"), "w").write(md)
print(json.dumps(out["results"], indent=1)); print("vents", {k: v for k, v in out["vents"].items() if k not in ("by_opening", "kinds")})
