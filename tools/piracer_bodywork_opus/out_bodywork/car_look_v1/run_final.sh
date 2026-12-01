#!/usr/bin/env bash
# final pass after run_all.sh: H2 rebuild (all cars), the 64-case sweep for the first-ranked (C3) on all cars, exploded renders of the
# two to develop, POV re-renders (caption), then the file checks and the sheet.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; WS="$(cd "$HERE/../.." && pwd)"; cd "$WS"
B="out_bodywork/car_look_v1/tools/build.py"; RR="out_bodywork/car_look_v1/tools/rerender.py"
./run_blender.sh "$B" model/out/piracer_merged.blend -- --variant astra --concepts H2,C3 --full64 C3 --render --renders front34,side,rear34,front,pov > runtime/logs/fin_astra.log 2>&1; echo "astra exit $?"
./run_blender.sh "$B" model/out_roll4/piracer_merged.blend -- --variant roll4 --concepts H2,C3 --full64 C3 > runtime/logs/fin_roll4.log 2>&1; echo "roll4 exit $?"
./run_blender.sh "$B" model/out_fable/piracer_merged.blend -- --variant fable --concepts H2,C3 --full64 C3 > runtime/logs/fin_fable.log 2>&1; echo "fable exit $?"
./run_blender.sh "$RR" model/out/piracer_merged.blend -- --concepts C1,C2,H1,H3 --views pov > runtime/logs/fin_pov.log 2>&1; echo "pov exit $?"
./run_blender.sh "$RR" model/out/piracer_merged.blend -- --concepts C3,H1 --views "" --exploded > runtime/logs/fin_expl.log 2>&1; echo "exploded exit $?"
cd "$HERE"
python3 tools/verify_stl.py > "$WS/runtime/logs/fin_verify.log" 2>&1; echo "verify exit $?"
python3 tools/make_sheet.py > "$WS/runtime/logs/fin_sheet.log" 2>&1; echo "sheet exit $?"
echo FINAL_DONE
