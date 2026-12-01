#!/usr/bin/env bash
# Astra (codex gpt-6-astra, offline, workspace-write) designs the car-look concepts of round 3. Fresh session (not a resume).
# Output: out_bodywork/car_look_v1/, codex_run/car_look_final.md, codex_run/car_look_events.jsonl. If a usage limit stops it, resume with
#   codex exec resume <thread id from car_look_events.jsonl> ...  (see started.txt for the thread id line).
set -u
cd /home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra
mkdir -p codex_run out_bodywork/car_look_v1
date '+%F %T car_look start' >> codex_run/started.txt
nice -n 10 codex exec -m gpt-6-astra -c model_reasoning_effort=xhigh --sandbox workspace-write -C "$PWD" --json -o codex_run/car_look_final.md \
 "You are the Astra designer in round 3 of the PiRacer bodywork job. Read BRIEF_CAR_LOOK.md in this workspace FIRST and do exactly what it asks for the Astra assignment (4 concepts: C3, C4, H3, H4). Rules: offline (no network), read and write only inside this workspace (you may read the read-only reference folder named in the brief; do not read review_fable/ or other designers' folders), write all outputs under out_bodywork/car_look_v1/, do not modify model/, run Blender headless only through ./run_blender.sh (CPU). Do not run git commit or push. Look at every render you make and fix what looks wrong before you report. Finish with the report format: DONE, CHANGED, VERIFIED, LEFT, DECISIONS, BLOCKED, and write the same report to out_bodywork/car_look_v1/REPORT.md." \
 < /dev/null > codex_run/car_look_events.jsonl 2> codex_run/car_look_stderr.log
echo "car_look exit $?" >> codex_run/started.txt
