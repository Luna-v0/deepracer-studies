#!/bin/sh
# Bootstrap a rented Colab host for the speed-band reward search.
#
# Clones both repos at the branches this study lives on and installs the library
# into Colab's own interpreter (3.13, which genesis supports; the STUDIES pin of
# <3.13 is not needed because the experiment runs from its checkout, not as an
# installed package). Writes /content/bootstrap.status: "ok <sha>" on success,
# "fail <step>" otherwise, and appends the pip tail to /content/bootstrap.log.
set -eu

GENESIS_BRANCH=${GENESIS_BRANCH:-dev}
STUDIES_BRANCH=${STUDIES_BRANCH:-examples}
EXTRA=${EXTRA:-hpo,tracking,analysis}
STATUS=/content/bootstrap.status

echo "fail clone" > "$STATUS"
cd /content
rm -rf /content/deepracer-genesis /content/deepracer-studies
export MPLBACKEND=Agg PYTHONNOUSERSITE=1 GIT_TERMINAL_PROMPT=0
git clone --depth 1 -b "$GENESIS_BRANCH" \
    https://github.com/Luna-v0/deepracer-genesis.git
git clone --depth 1 -b "$STUDIES_BRANCH" \
    https://github.com/Luna-v0/deepracer-studies.git

echo "fail install" > "$STATUS"
cd /content/deepracer-genesis
python -m pip install -q --no-input -e ".[$EXTRA]"
echo "pip tail:"
python -m pip show deepracer-genesis 2>/dev/null | head -3

echo "fail import" > "$STATUS"
python - <<'PY'
import torch
import deepracer_genesis
from deepracer_genesis.envs.rewards import speed_band
print("genesis", deepracer_genesis.__file__)
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0),
          f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")
print("speed_band", speed_band.__module__ + "." + speed_band.__name__)
PY

git -C /content/deepracer-genesis rev-parse --short HEAD > /content/genesis.sha
git -C /content/deepracer-studies rev-parse --short HEAD > /content/studies.sha
echo "ok $(cat /content/genesis.sha) $(cat /content/studies.sha)" > "$STATUS"
echo "bootstrap done: $(cat "$STATUS")"
