#!/usr/bin/env bash
# Harvey: keep the distill training lease alive while a seed runs.
# Renews every 60 s; exits after 5 consecutive failures (the job released the
# card) or 240 minutes. Safe to run alongside `gpu run`: if no lease exists the
# renew fails harmlessly.
set -uo pipefail
fails=0
for _ in $(seq 1 240); do
  if gpu renew fantasy --seconds 3600 >/dev/null 2>&1; then
    fails=0
  else
    fails=$((fails + 1))
    [ "$fails" -ge 5 ] && exit 0
  fi
  sleep 60
done
exit 0
