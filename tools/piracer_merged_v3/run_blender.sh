#!/usr/bin/env bash
# Headless Blender at nice 10 with a writable HOME/XDG inside piracer_merged/runtime (nothing is written to ~).
# CPU-only by default. DEVICE=GPU leaves the GPU visible (the user allowed GPU rendering on 2026-10-22).
# Usage: [DEVICE=GPU] ./run_blender.sh <script.py> [blend file] -- [script args]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
RT="$ROOT/runtime"
mkdir -p "$RT"/{home,config,cache,blender,tmp}
SCRIPT="$1"; shift
BLEND=()
if [[ $# -gt 0 && "$1" != "--" ]]; then BLEND=("$1"); shift; fi
cd "$ROOT"
if [[ "${DEVICE:-CPU}" == "GPU" ]]; then GPUENV=(); else GPUENV=(CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ONEAPI_DEVICE_SELECTOR="*:cpu"); fi
exec env HOME="$RT/home" XDG_CONFIG_HOME="$RT/config" XDG_CACHE_HOME="$RT/cache" XDG_DATA_HOME="$RT/home/.local/share" \
  BLENDER_USER_CONFIG="$RT/blender" BLENDER_USER_SCRIPTS="$RT/blender/scripts" TMPDIR="$RT/tmp" \
  "${GPUENV[@]}" PYTHONDONTWRITEBYTECODE=1 \
  nice -n 10 /usr/bin/blender -b "${BLEND[@]}" -t 8 -P "$SCRIPT" "$@"
