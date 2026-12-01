#!/usr/bin/env bash
# Final pass for concept D: astra with all renders (painted + bare), the fable and roll4 variants, the all-1.6 mm mass study.
set -u
cd "$(dirname "$0")/../.."
L=runtime/logs; B=out_bodywork/cybertruck_v1/build_cyber.py
(./run_blender.sh $B -- --checks smoke --renders front34,side,rear34,front,pov,top --bare > $L/cyber_D_astra_final.log 2>&1; echo "D astra exit $?" >> $L/cyber_D_astra_final.log) &
(./run_blender.sh $B -- --variant fable --checks smoke --renders side > $L/cyber_D_fable_final.log 2>&1; echo "D fable exit $?" >> $L/cyber_D_fable_final.log) &
wait
(./run_blender.sh $B -- --variant roll4 --checks smoke --renders none > $L/cyber_D_roll4_final.log 2>&1; echo "D roll4 exit $?" >> $L/cyber_D_roll4_final.log) &
(./run_blender.sh $B -- --thin --checks smoke --renders none > $L/cyber_D_thin_final.log 2>&1; echo "D all-1.6 exit $?" >> $L/cyber_D_thin_final.log) &
wait
python3 out_bodywork/cybertruck_v1/mass_common.py out_bodywork/cybertruck_v1/D out_bodywork/cybertruck_v1/D/all_1p6_study > $L/cyber_mass_common.log 2>&1; echo "mass exit $?"
tail -qn1 $L/cyber_D_*_final.log
echo FINAL_DONE
