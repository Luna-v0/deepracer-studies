#!/usr/bin/env bash
# Final pass: astra builds with full renders, then the fable and roll4 variants (checks only + A side view), then the thin-skin mass study.
set -u
cd "$(dirname "$0")/../.."
L=runtime/logs
B=out_bodywork/real_car_v2/build_realcar.py
(./run_blender.sh $B -- --concept A --checks smoke --renders front34,side,rear34,front,pov,top --mono > $L/realcar_A_astra_final.log 2>&1; echo "A astra exit $?" >> $L/realcar_A_astra_final.log) &
(./run_blender.sh $B -- --concept B --checks smoke --renders front34,side,rear34,front,pov,top --mono > $L/realcar_B_astra_final.log 2>&1; echo "B astra exit $?" >> $L/realcar_B_astra_final.log) &
wait
for v in fable roll4; do
  for c in A B; do
    (./run_blender.sh $B -- --concept $c --variant $v --checks smoke --renders side,front34 > $L/realcar_${c}_${v}_final.log 2>&1; echo "$c $v exit $?" >> $L/realcar_${c}_${v}_final.log) &
  done
  wait
done
for c in A B; do
  (./run_blender.sh $B -- --concept $c --thin --checks smoke --renders none > $L/realcar_${c}_thin_final.log 2>&1; echo "$c thin exit $?" >> $L/realcar_${c}_thin_final.log) &
done
wait
tail -qn1 $L/realcar_*_final.log
echo FINAL_DONE
