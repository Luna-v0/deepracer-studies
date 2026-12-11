#!/usr/bin/env bash
# Bootstrap a rented Colab host for the decoupled perception front (job B).
#
# Syncs both repos to the branches this work lives on, gives the container the
# NVIDIA Vulkan ICD Madrona's renderer requires, installs the library against
# the image's own torch (pinned by constraint, never reinstalled), and then
# proves the chain the runner needs: imports, a Vulkan device, the checkpoint's
# hash. Writes /content/bootstrap.status: "ok <genesis sha> <studies sha>" on
# success, "fail <stage>" otherwise. Everything lands in /content/bootstrap.log,
# traced with `set -x` so a failure names the exact command that failed.
set -euo pipefail

LOG=/content/bootstrap.log
STATUS=/content/bootstrap.status
GENESIS_BRANCH=${GENESIS_BRANCH:-dev}
STUDIES_BRANCH=${STUDIES_BRANCH:-examples}
EXTRA=${EXTRA:-vision,analysis,perception}
GENESIS_URL=https://github.com/Luna-v0/deepracer-genesis.git
STUDIES_URL=https://github.com/Luna-v0/deepracer-studies.git

echo "fail init" > "$STATUS"
exec >> "$LOG" 2>&1
set -x
stage=init
trap 'rc=$?; echo "FAILED stage=$stage rc=$rc: $BASH_COMMAND"; echo "fail $stage" > "$STATUS"' ERR

export MPLBACKEND=Agg PYTHONNOUSERSITE=1 GIT_TERMINAL_PROMPT=0
export DEBIAN_FRONTEND=noninteractive

# --- 1. clone / fast-forward both repos -------------------------------------
# A re-run fetches and resets instead of recloning: genesis carries ~6k files
# and a full clone costs minutes. The checkout always ends on the remote tip,
# so a stale working tree can never train an old commit.
stage=clone
sync_repo() {
    local dir=$1 branch=$2 url=$3
    if [ -d "$dir/.git" ]; then
        git -C "$dir" fetch -q --depth 1 origin "$branch"
        git -C "$dir" reset -q --hard FETCH_HEAD
        git -C "$dir" clean -qfdx
    else
        rm -rf "$dir"
        git clone -q --depth 1 -b "$branch" "$url" "$dir"
    fi
}
echo "fail clone" > "$STATUS"
sync_repo /content/deepracer-genesis "$GENESIS_BRANCH" "$GENESIS_URL"
sync_repo /content/deepracer-studies "$STUDIES_BRANCH" "$STUDIES_URL"

# --- 2. Vulkan ICD -----------------------------------------------------------
# The image ships libvulkan.so.1 but no ICD, so Madrona dies in Backend::Init
# with vkCreateInstance -> ERROR_INCOMPATIBLE_DRIVER. The ICD and the GLVND
# client come from libnvidia-gl-<driver major>.
stage=vulkan
if command -v nvidia-smi > /dev/null 2>&1; then
    if ! ls /usr/share/vulkan/icd.d/*.json > /dev/null 2>&1; then
        driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
        major=${driver%%.*}
        echo "installing libnvidia-gl-$major (driver $driver)"
        apt-get update -qq
        apt-get install -y -qq "libnvidia-gl-$major" vulkan-tools
    fi
    devices=$(vulkaninfo --summary 2> /dev/null | grep -c deviceName || true)
    echo "vulkan devices: $devices"
    test "$devices" -ge 1
else
    echo "no nvidia-smi: skipping the Vulkan ICD"
fi

# --- 3. install against the image's torch ------------------------------------
# Colab's torch is the build its driver/CUDA user-mode pair ships with;
# reinstalling it costs 5-10 min and can break that pairing. Pin it by
# constraint so the resolver cannot touch it, and skip the wheel cache (fresh
# VM, one shot).
stage=install
cd /content/deepracer-genesis
python - <<'PY' > /content/pip-constraints.txt
import torch
print("torch==" + torch.__version__.split("+")[0])
PY
cat /content/pip-constraints.txt
python -m pip install -q --no-input --no-cache-dir \
    --constraint /content/pip-constraints.txt -e ".[$EXTRA]"
python -m pip show deepracer-genesis | head -6
python -m pip freeze --all | grep -E "^torch=="

# --- 4. prove the imports the runner actually performs -----------------------
stage=import
cd /content
python - <<'PY'
import torch
import deepracer_genesis
from deepracer_genesis.envs.rewards import speed_band
from deepracer_genesis.perception.features import CNNPerceptionFeatures
from deepracer_genesis.experiment import (
    PPO, CameraEnvironment, Evaluation, RewardShaping, VectorPolicy)
from deepracer_genesis.experiment.rsl_backend import run_rsl
print("genesis", deepracer_genesis.__file__)
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0),
          f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")
print("speed_band", speed_band.__module__ + "." + speed_band.__name__)
print("feature_set", CNNPerceptionFeatures.__module__ + "." + CNNPerceptionFeatures.__name__)
print("run_rsl", run_rsl.__module__ + "." + run_rsl.__name__)
import gs_madrona
print("gs_madrona ok")
PY

# --- 5. the frozen encoder this front trains against -------------------------
stage=checkpoint
CKPT=/content/deepracer-studies/experiments/perception_policy/artifacts/perception_jittered.pt
sha256sum "$CKPT"

stage=ok
echo "ok $(git -C /content/deepracer-genesis rev-parse --short HEAD) $(git -C /content/deepracer-studies rev-parse --short HEAD)" > "$STATUS"
echo "bootstrap done: $(cat "$STATUS")"
