#!/bin/sh
# Start N independent workers of the speed-band reward search.
# Each worker gets its own runs root and Optuna study, so no two processes
# contend for one SQLite store. Usage: sh launch_workers.sh [workers] [trials]
set -eu

WORKERS=${1:-4}
TRIALS=${2:-5}
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO=$(CDPATH= cd -- "$DIR/../.." && pwd)
PY=${RSH_PYTHON:-$REPO/.venv/bin/python}
LOGDIR=${RSH_ROOT:-$REPO/runs/reward_speed_hpo}
mkdir -p "$LOGDIR"

i=0
while [ "$i" -lt "$WORKERS" ]; do
    env -u PYTHONPATH MPLBACKEND=Agg RSH_ROOT="$LOGDIR" \
        "$PY" -u "$DIR/run_hpo.py" worker "$i" "$TRIALS" \
        > "$LOGDIR/w$i.log" 2>&1 &
    echo "worker $i -> $LOGDIR/w$i.log (pid $!)"
    i=$((i + 1))
done
