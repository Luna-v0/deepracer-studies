#!/usr/bin/env bash
# Harvey: distilled camera student (rsl_rl DAgger from the safe-recipe teacher).
# Resume-aware: each seed continues from runs/distill_camera/<group>/<run>/model_last.pt
# and appends to the log; a finished seed (model.pt + eval_record.json) is skipped.
set -uo pipefail
STUDIES=/home/lunav0/.SecretProjects/deepracer-studies
PY=/home/lunav0/.SecretProjects/deepracer-genesis/.venv/bin/python
LOG="$STUDIES/runs/distill_camera/logs/hrv-diss-distill.log"
mkdir -p "$(dirname "$LOG")"
cd "$STUDIES" || exit 1

echo "=== $(date -Is) dispatch start (unit restart; resuming from checkpoints) ===" >>"$LOG"
for seed in 0 1; do
  echo "=== $(date -Is) seed $seed: leasing fantasy 12000 MiB / 2h ===" >>"$LOG"
  gpu run fantasy --need 12000 --seconds 7200 \
      --purpose "distilled camera student seed $seed" -- \
      "$PY" -m experiments.scripts.distill_camera run --seeds "$seed" >>"$LOG" 2>&1
  rc=$?
  echo "=== $(date -Is) seed $seed exit $rc ===" >>"$LOG"
  if [ "$rc" -ne 0 ]; then
    exit "$rc"
  fi
done
echo "=== $(date -Is) all seeds done ===" >>"$LOG"
exit 0
