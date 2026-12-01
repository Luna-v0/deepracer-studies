#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
RT="$HERE/runtime"
mkdir -p "$RT"/{home,config,cache,blender,tmp}
SCRIPT="$1"; shift
BLEND=()
if [[ $# -gt 0 && "$1" != "--" ]]; then BLEND=("$1"); shift; fi
cd "$ROOT"
exec env HOME="$RT/home" XDG_CONFIG_HOME="$RT/config" XDG_CACHE_HOME="$RT/cache" XDG_DATA_HOME="$RT/home/.local/share" BLENDER_USER_CONFIG="$RT/blender" BLENDER_USER_SCRIPTS="$RT/blender/scripts" TMPDIR="$RT/tmp" CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ONEAPI_DEVICE_SELECTOR="*:cpu" PYTHONDONTWRITEBYTECODE=1 nice -n 10 /usr/bin/blender -noaudio -b "${BLEND[@]}" -t 8 -P "$SCRIPT" "$@"
