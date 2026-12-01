# C3 thermal estimate — first pick only

Solve Q = UA*dT + rho*cp*Aeff*sqrt(2*g*H*dT/T + deltaCp*v^2)*dT. Inlet and outlet discharge areas in series. All loads, coefficients, height and cooler resistance are assumptions, not measured Pi data.

**All temperatures below are estimates at 25 °C ambient. No hardware was tested.**

| Scenario | Air rise °C | Flow L/s | SoC °C |
|---|---:|---:|---:|
| nominal stationary | 8.6 | 0.49 | 69.6 |
| nominal moving | 3.5 | 1.42 | 64.5 |
| favourable stationary | 5.5 | 0.56 | 51.5 |
| adverse stationary | 19.6 | 0.30 | 104.6 |

Intake 59.76 cm²; exhaust 66.48 cm². Nominal load 6.5 W total, of which 4 W is assigned to the SoC; assumed cooler resistance 9 K/W. The same assumed cooler on an open car gives 61 °C. The nominal stationary shell penalty is therefore 8.6 °C. This is a sensitivity calculation, not an inferred operating temperature.

Nominal discharge coefficient 0.55, effective vent height 70 mm and overall skin conductance 0.18 W/K. Moving case assumes 2 m/s and pressure-coefficient difference 0.08. The adverse case uses 9 W total, 5 W SoC, 12 K/W cooler resistance, 0.30 discharge coefficient, 40 mm vent height and 0.10 W/K skin conductance. The favourable case uses 5 W total, 3 W SoC and 7 K/W. These deliberately broad assumptions dominate the result.

Bench validation after engineering repair: log ambient, SoC temperature, clock/throttling flags and electrical power at identical load with the shell off, stationary shell on, and shell on at measured 2 m/s airflow. Start with 10 minutes per condition and extend until the temperature slope settles; 10 minutes alone is not a steady-state guarantee. Keep the same cooler/fan configuration. Compare both the temperature rise and any throttling, inspect airflow past the cooler, and repeat at the intended maximum ambient.

- No CFD, transient solution, fan credit, solar loading, dust filter or measured resistance.
- Straight slots may short-circuit around the cooler; represented only by coefficient sensitivity.
- Open-car comparator uses the same assumed cooler resistance and is not a model measurement.
- Actual ambient increase adds approximately one-for-one to temperatures.
- Physical thermal test is required after fit, impact and manufacturing defects are resolved.
