#!/usr/bin/env bash
# nice 10, headless Blender with a writable HOME/XDG inside piracer_compare/runtime.
# CPU-only by default (GPUs hidden). DEVICE=GPU leaves the GPU visible (the user freed it for the renders on 2026-10-22).
# Usage: [DEVICE=GPU] scripts/run_blender.sh <script.py> [blend file] -- [script args]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RT="$ROOT/runtime"
mkdir -p "$RT"/{home,config,cache,blender,tmp}
SCRIPT="$1"; shift
BLEND=()
if [[ $# -gt 0 && "$1" != "--" ]]; then BLEND=("$1"); shift; fi
cd "$ROOT"
if [[ "${DEVICE:-CPU}" == "GPU" ]]; then GPUENV=(); else GPUENV=(CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ONEAPI_DEVICE_SELECTOR="*:cpu"); fi
exec env REAL_HOME="$HOME" HOME="$RT/home" XDG_CONFIG_HOME="$RT/config" XDG_CACHE_HOME="$RT/cache" XDG_DATA_HOME="$RT/home/.local/share" \
  BLENDER_USER_CONFIG="$RT/blender" BLENDER_USER_SCRIPTS="$RT/blender/scripts" TMPDIR="$RT/tmp" \
  "${GPUENV[@]}" PYTHONDONTWRITEBYTECODE=1 \
  nice -n 10 /usr/bin/blender -b "${BLEND[@]}" -t 8 -P "$SCRIPT" "$@"
