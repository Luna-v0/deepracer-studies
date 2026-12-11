#!/bin/sh
# Bootstrap a rented Colab host for the decoupled perception front (job B).
#
# Clones both repos at the branches this work lives on and installs the library
# into Colab's own interpreter (3.13, which genesis supports). Writes
# /content/bootstrap.status: "ok <step>" on success, "fail <step>" otherwise, and
# appends the pip tail to /content/bootstrap.log.
set -eu

GENESIS_BRANCH=${GENESIS_BRANCH:-dev}
STUDIES_BRANCH=${STUDIES_BRANCH:-examples}
EXTRA=${EXTRA:-vision,analysis,perception}
STATUS=/content/bootstrap.status

echo "fail clone" > "$STATUS"
cd /content
rm -rf /content/deepracer-genesis /content/deepracer-studies
export MPLBACKEND=Agg PYTHONNOUSERSITE=1 GIT_TERMINAL_PROMPT=0
git clone --depth 1 -b "$GENESIS_BRANCH" \
    https://github.com/Luna-v0/deepracer-genesis.git >> /content/bootstrap.log 2>&1
git clone --depth 1 -b "$STUDIES_BRANCH" \
    https://github.com/Luna-v0/deepracer-studies.git >> /content/bootstrap.log 2>&1

echo "fail install" > "$STATUS"
cd /content/deepracer-genesis
python -m pip install -q --no-input -e ".[$EXTRA]" >> /content/bootstrap.log 2>&1
echo "pip tail:" >> /content/bootstrap.log
python -m pip show deepracer-genesis >> /content/bootstrap.log 2>&1 || true

echo "fail import" > "$STATUS"
python - <<'PY' >> /content/bootstrap.log 2>&1
import torch
import deepracer_genesis
from deepracer_genesis.envs.rewards import speed_band
from deepracer_genesis.perception.features import CNNPerceptionFeatures
print("genesis", deepracer_genesis.__file__)
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0),
          f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")
import gs_madrona
print("gs_madrona ok")
PY

echo "fail checkpoint" > "$STATUS"
sha256sum /content/deepracer-studies/experiments/perception_policy/artifacts/perception_jittered.pt \
    >> /content/bootstrap.log 2>&1

echo "ok $(git -C /content/deepracer-genesis rev-parse --short HEAD) $(git -C /content/deepracer-studies rev-parse --short HEAD)" > "$STATUS"
