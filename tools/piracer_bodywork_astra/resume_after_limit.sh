#!/usr/bin/env bash
# Resume Astra's bodywork session after the ChatGPT usage-limit reset (the limit message said: try again at 8:20 PM local, 2026-11-03).
set -u
cd /home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra
date '+%F %T resume start' >> codex_run/started.txt
nice -n 10 codex exec resume 01a1a2a4-02ea-7fb1-a855-7c375bdb0447 -m gpt-6-astra -c model_reasoning_effort=xhigh -c sandbox_mode=workspace-write --json -o codex_run/final.md \
 "The usage limit has reset. Continue exactly where you stopped (same BRIEF.md, same rules: offline, only this workspace, do not read any other piracer_bodywork_* folder, do not modify model/). Remaining: (1) resolve or honestly document the open failures you listed (front/angled narrow-object intrusion through the open front, mass over target: report the mass with a realistic infill/perimeter estimate as well as the 100% solid figure, SD-card access, removal time); (2) rerun the checks for the astra, fable and roll-4 variants and update checks.json; (3) LOOK at the four renders again and fix what is wrong; (4) write out_bodywork/README.md with the concept and rejected alternatives, hazard-by-hazard argument, assumptions, BOM, print and assembly steps and the fit-check checklist; (5) your final message with headings DONE / CHANGED / VERIFIED / LEFT / DECISIONS / BLOCKED, the key numbers and a file list." < /dev/null > codex_run/resume_events.jsonl 2> codex_run/resume_stderr.log
echo "resume exit $?" >> codex_run/started.txt
