#!/usr/bin/env bash
# final pass after the last geometry edit (FRAME_PROUD 8, X_FACE derived): astra builds with renders (H2 full), then the variants
set -u
cd "$(dirname "$0")/../.."
for c in C1 C2 H1; do
  (./run_blender.sh out_bodywork/car_look_v1/build_carlook.py -- --concept $c --checks smoke --renders front34,side,rear34,front,pov,exploded > runtime/logs/carlook_${c}_astra_f.log 2>&1; echo "$c astra exit $?" >> runtime/logs/carlook_${c}_astra_f.log) &
done
(./run_blender.sh out_bodywork/car_look_v1/build_carlook.py -- --concept H2 --checks full --redressed --renders front34,side,rear34,front,pov,exploded,section > runtime/logs/carlook_H2_astra_f.log 2>&1; echo "H2 astra exit $?" >> runtime/logs/carlook_H2_astra_f.log) &
wait
for v in fable roll4; do
  for c in C1 C2 H1 H2; do
    (./run_blender.sh out_bodywork/car_look_v1/build_carlook.py -- --concept $c --variant $v --checks smoke --renders none > runtime/logs/carlook_${c}_${v}_f.log 2>&1; echo "$c $v exit $?" >> runtime/logs/carlook_${c}_${v}_f.log) &
  done
  wait
done
for c in C1 C2 H1 H2; do python3 out_bodywork/car_look_v1/verify_exports.py out_bodywork/car_look_v1/$c > runtime/logs/carlook_${c}_verify_f.log 2>&1; echo "$c verify exit $?"; done
python3 out_bodywork/car_look_v1/heat_carlook.py out_bodywork/car_look_v1/H2/checks.json > runtime/logs/carlook_H2_heat_f.log 2>&1; echo "heat exit $?"
python3 out_bodywork/car_look_v1/make_sheet.py > runtime/logs/carlook_sheet_f.log 2>&1; echo "sheet exit $?"
echo FINAL_DONE
