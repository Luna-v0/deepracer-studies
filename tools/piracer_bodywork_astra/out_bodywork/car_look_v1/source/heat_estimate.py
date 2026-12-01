"""Offline, lumped steady-state estimate for first pick C3 only; no CFD or measurements."""
import json, math
from pathlib import Path
OUT=Path(__file__).resolve().parent.parent
checks=json.loads((OUT/'C3/checks.json').read_text())
Ain=checks['vent_areas']['intake_cm2']*1e-4
Aout=checks['vent_areas']['exhaust_cm2']*1e-4

def estimate(cd=.55, height=.07, skin_ua=.18, total_w=6.5, soc_w=4, soc_r=9, speed=0, cp_pressure=.08):
    # Series inlet/outlet losses; no fan credited. Skin UA includes both boundary layers.
    area=1/math.sqrt((cd*Ain)**-2+(cd*Aout)**-2)
    def flow(dt):return area*math.sqrt(2*9.81*height*dt/298.15+cp_pressure*speed**2)
    low,high=0.,100.
    for _ in range(70):
        dt=(low+high)/2
        removed=skin_ua*dt+1.18*1005*flow(dt)*dt
        if removed<total_w:low=dt
        else:high=dt
    dt=(low+high)/2
    return dict(air_rise_C=dt,airflow_L_s=1000*flow(dt),ambient_C=25,
                internal_air_C=25+dt,SoC_C=25+dt+soc_w*soc_r,
                open_car_comparator_SoC_C=25+soc_w*soc_r,
                assumed=dict(discharge_coefficient=cd,vent_height_m=height,skin_UA_W_K=skin_ua,
                total_heat_W=total_w,SoC_heat_W=soc_w,SoC_to_local_air_K_W=soc_r,
                speed_m_s=speed,pressure_coefficient_difference=cp_pressure))

result=dict(concept='C3',status='ESTIMATE ONLY; no thermal acceptance claimed',
    vent_intake_cm2=Ain*1e4,vent_exhaust_cm2=Aout*1e4,
    nominal_stationary=estimate(),nominal_moving=estimate(speed=2),
    adverse_stationary=estimate(cd=.3,height=.04,skin_ua=.10,total_w=9,soc_w=5,soc_r=12),
    favourable_stationary=estimate(cd=.7,height=.09,skin_ua=.25,total_w=5,soc_w=3,soc_r=7),
    method='Solve Q = UA*dT + rho*cp*Aeff*sqrt(2*g*H*dT/T + deltaCp*v^2)*dT. Inlet and outlet discharge areas in series. All loads, coefficients, height and cooler resistance are assumptions, not measured Pi data.',
    limitations=['No CFD, transient solution, fan credit, solar loading, dust filter or measured resistance.',
    'Straight slots may short-circuit around the cooler; represented only by coefficient sensitivity.',
    'Open-car comparator uses the same assumed cooler resistance and is not a model measurement.',
    'Actual ambient increase adds approximately one-for-one to temperatures.',
    'Physical thermal test is required after fit, impact and manufacturing defects are resolved.'])
(OUT/'C3/heat.json').write_text(json.dumps(result,indent=2)+'\n')
lines=['# C3 thermal estimate — first pick only','',result['method'],'',
       '**All temperatures below are estimates at 25 °C ambient. No hardware was tested.**','',
       '| Scenario | Air rise °C | Flow L/s | SoC °C |',
       '|---|---:|---:|---:|']
for key in ['nominal_stationary','nominal_moving','favourable_stationary','adverse_stationary']:
    r=result[key];lines.append(f"| {key.replace('_',' ')} | {r['air_rise_C']:.1f} | {r['airflow_L_s']:.2f} | {r['SoC_C']:.1f} |")
lines+=['',f"Intake {Ain*1e4:.2f} cm²; exhaust {Aout*1e4:.2f} cm². Nominal load 6.5 W total, of which 4 W is assigned to the SoC; assumed cooler resistance 9 K/W. The same assumed cooler on an open car gives 61 °C. The nominal stationary shell penalty is therefore {result['nominal_stationary']['air_rise_C']:.1f} °C. This is a sensitivity calculation, not an inferred operating temperature.",'',
        'Nominal discharge coefficient 0.55, effective vent height 70 mm and overall skin conductance 0.18 W/K. Moving case assumes 2 m/s and pressure-coefficient difference 0.08. The adverse case uses 9 W total, 5 W SoC, 12 K/W cooler resistance, 0.30 discharge coefficient, 40 mm vent height and 0.10 W/K skin conductance. The favourable case uses 5 W total, 3 W SoC and 7 K/W. These deliberately broad assumptions dominate the result.','',
        'Bench validation after engineering repair: log ambient, SoC temperature, clock/throttling flags and electrical power at identical load with the shell off, stationary shell on, and shell on at measured 2 m/s airflow. Start with 10 minutes per condition and extend until the temperature slope settles; 10 minutes alone is not a steady-state guarantee. Keep the same cooler/fan configuration. Compare both the temperature rise and any throttling, inspect airflow past the cooler, and repeat at the intended maximum ambient.','',
        *['- '+s for s in result['limitations']],'']
(OUT/'C3/heat.md').write_text('\n'.join(lines))
print(json.dumps({k:result[k] for k in ['nominal_stationary','nominal_moving','adverse_stationary']},indent=2))
