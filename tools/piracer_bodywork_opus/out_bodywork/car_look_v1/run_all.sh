#!/usr/bin/env bash
# car_look_v1 (Opus) chain. Run from anywhere; Blender only through the workspace's run_blender.sh (CPU).
#   FULL64=<id> EXPL=<id,id> ./run_all.sh [concept,list]
# 1 astra: build + checks + exports + 5 renders (+ the 64-case sweep for FULL64, exploded renders for EXPL)
# 2 roll4: the astra print on the 4-deg rolled deck (checks)   3 fable: parametric rebuild on the fable car (checks + STLs)
# 4 STL files read back and checked   5 sheet + summary
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; WS="$(cd "$HERE/../.." && pwd)"
IDS="${1:-C1,C2,C3,H1,H2,H3}"
cd "$WS"; mkdir -p runtime/logs
B="out_bodywork/car_look_v1/tools/build.py"
./run_blender.sh "$B" model/out/piracer_merged.blend -- --variant astra --concepts "$IDS" --render --samples 48 --full64 "${FULL64:-}" --exploded "${EXPL:-}" > runtime/logs/cl_astra.log 2>&1; echo "astra exit $?"
./run_blender.sh "$B" model/out_roll4/piracer_merged.blend -- --variant roll4 --concepts "$IDS" --full64 "${FULL64:-}" > runtime/logs/cl_roll4.log 2>&1; echo "roll4 exit $?"
./run_blender.sh "$B" model/out_fable/piracer_merged.blend -- --variant fable --concepts "$IDS" --full64 "${FULL64:-}" > runtime/logs/cl_fable.log 2>&1; echo "fable exit $?"
cd "$HERE"
python3 tools/verify_stl.py > "$WS/runtime/logs/cl_verify.log" 2>&1; echo "verify exit $?"
python3 tools/make_sheet.py > "$WS/runtime/logs/cl_sheet.log" 2>&1; echo "sheet exit $?"
echo ALL_DONE
