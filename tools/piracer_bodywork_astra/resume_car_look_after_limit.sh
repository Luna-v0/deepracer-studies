#!/usr/bin/env bash
# Resume Astra's car-look session after the ChatGPT usage-limit reset (message: try again at Nov 5th 2026 12:23 AM local).
# Thread 01a1a7f3-f000-7a50-868c-ac9dbeb969f8 (first run started 16:05, stopped while rendering H4; C3, C4, H3 partly done).
set -u
cd /home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra
date '+%F %T car_look resume start' >> codex_run/started.txt
nice -n 10 codex exec resume 01a1a7f3-f000-7a50-868c-ac9dbeb969f8 -m gpt-6-astra -c model_reasoning_effort=xhigh -c sandbox_mode=workspace-write --json -o codex_run/car_look_resume_final.md \
 "The usage limit has reset. Continue exactly where you stopped on the round-3 car-look task (same rules: offline, only this workspace, write only into out_bodywork/car_look_v1/, do not modify model/). Finish the remaining concepts and their renders (front34, side, rear34, front, pov, exploded for your best two), the light checks per concept, the full 64-case sweep and the heat estimate for your first pick only, concepts_sheet.png and README.md; LOOK at every render and fix what looks wrong; then write the report (DONE, CHANGED, VERIFIED, LEFT, DECISIONS, BLOCKED) to out_bodywork/car_look_v1/REPORT.md." \
 < /dev/null > codex_run/car_look_resume_events.jsonl 2> codex_run/car_look_resume_stderr.log
echo "car_look resume exit $?" >> codex_run/started.txt
