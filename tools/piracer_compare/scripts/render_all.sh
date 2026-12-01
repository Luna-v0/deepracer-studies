#!/usr/bin/env bash
# All matched renders: 2 models x 2 sets x 5 views, nice 10. Cycles on the GPU (OptiX, else CUDA) for every frame of both models.
set -euo pipefail
cd "$(dirname "$0")/.."
S=${SAMPLES:-192}
export DEVICE=GPU
for SET in A B; do
  scripts/run_blender.sh scripts/render_compare.py fable_build/piracer.blend -- --model fable --set $SET --samples $S --device GPU
  scripts/run_blender.sh scripts/render_compare.py ../piracer_model_astra/out/piracer.blend -- --model astra --set $SET --samples $S --device GPU
done
echo ALL_RENDERS_DONE
