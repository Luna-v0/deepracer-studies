#!/usr/bin/env bash
# Final pass for round 6 (E crossover, F upright SUV): astra with all renders (painted + bare), the fable and roll4 car variants
# (checks + side view), the all-1.6 mm mass study, the bare chassis, the common-basis mass and the sheet.
set -u
cd "$(dirname "$0")/../.."
L=runtime/logs; B=out_bodywork/compact_suv_v1/build_suv.py; W=out_bodywork/compact_suv_v1
for c in E F; do
  (./run_blender.sh $B -- --concept $c --checks smoke --renders front34,side,rear34,front,rear,pov,top --bare > $L/suv_${c}_astra_final.log 2>&1; echo "$c astra exit $?" >> $L/suv_${c}_astra_final.log) &
done
wait
for v in fable roll4; do
  for c in E F; do
    (./run_blender.sh $B -- --concept $c --variant $v --checks smoke --renders side,front34 > $L/suv_${c}_${v}_final.log 2>&1; echo "$c $v exit $?" >> $L/suv_${c}_${v}_final.log) &
  done
  wait
done
for c in E F; do
  (./run_blender.sh $B -- --concept $c --thin --checks smoke --renders none > $L/suv_${c}_thin_final.log 2>&1; echo "$c all-1.6 exit $?" >> $L/suv_${c}_thin_final.log) &
done
(./run_blender.sh $B -- --concept chassis --renders front34,side,rear34 > $L/suv_chassis_final.log 2>&1; echo "chassis exit $?" >> $L/suv_chassis_final.log) &
wait
python3 $W/mass_common.py $W/E $W/E/all_1p6_study $W/E/variant_fable $W/E/variant_roll4 $W/F $W/F/all_1p6_study $W/F/variant_fable $W/F/variant_roll4 > $L/suv_mass_common.log 2>&1; echo "mass exit $?"
python3 $W/make_sheet.py > $L/suv_sheet.log 2>&1; echo "sheet exit $?"
tail -qn1 $L/suv_*_final.log
echo FINAL_DONE
