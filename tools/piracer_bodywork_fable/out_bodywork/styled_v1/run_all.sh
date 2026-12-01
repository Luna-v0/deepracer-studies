#!/usr/bin/env bash
# styled_v1 driver: three variants, then Astra's harness on all three, then verify/heat/report. Run from the fable workspace root.
set -u
cd "$(dirname "$0")/../.."
./run_blender.sh out_bodywork/styled_v1/build_styled.py -- --variant astra > runtime/logs/styled_astra_s5.log 2>&1
./run_blender.sh out_bodywork/styled_v1/build_styled.py -- --variant fable --renders hero,front,section > runtime/logs/styled_fable_s5.log 2>&1
./run_blender.sh out_bodywork/styled_v1/build_styled.py -- --variant roll4 --renders hero,front,section > runtime/logs/styled_roll4_s5.log 2>&1
./run_blender.sh out_bodywork/styled_v1/astra_harness/run_styled_checks.py -- astra fable roll4 > runtime/logs/styled_astra_harness_s5.log 2>&1
python3 out_bodywork/verify_exports.py out_bodywork/styled_v1 > runtime/logs/styled_verify_s5.log 2>&1
python3 out_bodywork/styled_v1/heat.py > runtime/logs/styled_heat_s5.log 2>&1
python3 out_bodywork/styled_v1/report_styled.py > runtime/logs/styled_report_s5.log 2>&1
echo ALL_DONE >> runtime/logs/styled_report_s5.log
