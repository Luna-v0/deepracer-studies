#!/usr/bin/env bash
# wrap-up: C1 astra rebuild (checks + exports, renders already match), fable stage for all six, STL file checks, sheet.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; WS="$(cd "$HERE/../.." && pwd)"; cd "$WS"
B="out_bodywork/car_look_v1/tools/build.py"
./run_blender.sh "$B" model/out/piracer_merged.blend -- --variant astra --concepts C1 > runtime/logs/wu_astra_c1.log 2>&1; echo "astra C1 exit $?"
./run_blender.sh "$B" model/out_fable/piracer_merged.blend -- --variant fable --concepts C1,C2,C3,H1,H2,H3 > runtime/logs/wu_fable.log 2>&1; echo "fable exit $?"
cd "$HERE"
python3 tools/verify_stl.py > "$WS/runtime/logs/wu_verify.log" 2>&1; echo "verify exit $?"
python3 tools/make_sheet.py > "$WS/runtime/logs/wu_sheet.log" 2>&1; echo "sheet exit $?"
echo WRAPUP_DONE
