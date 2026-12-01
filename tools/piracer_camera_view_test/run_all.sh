#!/usr/bin/env bash
# Re-run the whole camera-view test (about 8 minutes, GPU used for a few seconds per render, CPU for the rest).
# Long jobs: start as a transient unit, e.g.
#   systemd-run --user --unit=camtest-final --working-directory=$PWD ./run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
PY=/home/lunav0/.SecretProjects/deepracer-genesis/.venv/bin/python
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
[ -f track/lara_stadium.obj ] || $PY make_track.py
[ -f models/car_astra.obj ] || $PY prep_models.py
$PY run_camera_test.py --variant astra
$PY run_camera_test.py --variant fable
for d in -8 -5 5 8; do
  $PY run_camera_test.py --variant astra --pitch-delta=$d --lenses pin120x80,cm2_62x49
done
$PY make_sheet.py
$PY validate_mask.py
$PY make_readme.py
echo ALL DONE
