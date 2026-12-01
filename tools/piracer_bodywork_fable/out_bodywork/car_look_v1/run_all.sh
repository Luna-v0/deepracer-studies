#!/usr/bin/env bash
# car_look_v1 driver (Fable, round 3). Run from the fable workspace root. CPU Blender through ./run_blender.sh.
# Every concept: astra build + smoke checks + the five renders (+ exploded); fable and roll4 variants with smoke checks, no renders.
# The first-ranked concept (H2) also gets the full 64-case sweep + the re-dressed-routes set, the section render and the heat estimate.
set -u
cd "$(dirname "$0")/../.."
mkdir -p runtime/logs
for c in C1 C2 H1 H2; do
  ./run_blender.sh out_bodywork/car_look_v1/build_carlook.py -- --concept $c --checks smoke --renders front34,side,rear34,front,pov,exploded > runtime/logs/carlook_${c}_astra.log 2>&1
  for v in fable roll4; do
    ./run_blender.sh out_bodywork/car_look_v1/build_carlook.py -- --concept $c --variant $v --checks smoke --renders none > runtime/logs/carlook_${c}_${v}.log 2>&1
  done
  python3 out_bodywork/car_look_v1/verify_exports.py out_bodywork/car_look_v1/$c > runtime/logs/carlook_${c}_verify.log 2>&1
done
./run_blender.sh out_bodywork/car_look_v1/build_carlook.py -- --concept H2 --variant astra --checks full --redressed --renders front34,side,rear34,front,pov,exploded,section > runtime/logs/carlook_H2_full.log 2>&1
python3 out_bodywork/car_look_v1/verify_exports.py out_bodywork/car_look_v1/H2 > runtime/logs/carlook_H2_verify.log 2>&1
python3 out_bodywork/car_look_v1/heat_carlook.py out_bodywork/car_look_v1/H2/checks.json > runtime/logs/carlook_H2_heat.log 2>&1
python3 out_bodywork/car_look_v1/make_sheet.py > runtime/logs/carlook_sheet.log 2>&1
echo ALL_DONE
