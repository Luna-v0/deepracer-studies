#!/usr/bin/env bash
# Overnight distilled-camera debug run (fresh seed 2, proven 7-track/128-env recipe).
# Leases fantasy through the GPU arbiter; resume-aware (continues from model_last.pt
# after a reboot/restart, never from zero). DR_DETERMINISTIC=1 so the record proves
# the determinism flags were on. Do not edit in place while the unit is running.
set -euo pipefail
cd /home/lunav0/.SecretProjects/deepracer-studies
export DR_DETERMINISTIC=1
export GPU_OWNER=agent:harvey-distill-debug
# --need = VRAM MiB; --seconds = lease duration (3 h >> the ~1 h job, no renewer needed).
exec gpu run fantasy --need 10800 --seconds 10800 --purpose "overnight distill debug seed2" -- \
  env -u PYTHONPATH .venv/bin/python -m experiments.scripts.distill_camera \
  run --seeds 2 --steps 9000000
