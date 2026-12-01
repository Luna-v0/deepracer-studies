#!/usr/bin/env bash
# Run from the workspace root; all authored output stays below car_look_v1.
set -euo pipefail
out=out_bodywork/car_look_v1
for concept in C3 C4 H3 H4; do
  extra=section
  if [[ "$concept" == C3 || "$concept" == H4 ]]; then extra=exploded; fi
  DEVICE=CPU ./run_blender.sh "$out/$concept/build.py" -- all front34 side rear34 front pov "$extra" > "$out/logs/${concept}_rebuild.log" 2>&1
  if [[ "$concept" == C3 ]]; then
    DEVICE=CPU ./run_blender.sh "$out/source/check_concepts.py" -- "$concept" --full > "$out/logs/${concept}_checks_full.log" 2>&1
  else
    DEVICE=CPU ./run_blender.sh "$out/source/check_concepts.py" -- "$concept" > "$out/logs/${concept}_checks.log" 2>&1
  fi
done
python "$out/source/heat_estimate.py"
python "$out/source/package_delivery.py"
DEVICE=CPU ./run_blender.sh "$out/source/verify_package.py" > "$out/logs/package_verify.log" 2>&1
