#!/usr/bin/env bash
# Resume Astra's cross-review session after the ChatGPT usage-limit reset (message: try again at Nov 4th 2026 1:21 AM local).
set -u
cd /home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_astra
date '+%F %T review resume start' >> codex_run/started.txt
nice -n 10 codex exec resume 01a1a402-e678-7092-9b5a-055d123e641f -m gpt-6-astra -c model_reasoning_effort=xhigh -c sandbox_mode=workspace-write --json -o codex_run/review_final.md \
 "The usage limit has reset. Continue the cross-review exactly where you stopped (same rules: offline, only this workspace, write only into review/, do not modify review_fable/ or out_bodywork/ except what the task allows). Finish tasks (1) to (5): the common-protocol numbers for both designs on the astra, fable and roll4 car variants, the common-basis mass, the honest concept comparison with what breaks first in a hard front hit and a rollover, the merged-design recommendation (build a quick merged variant only if it fits in about 30 minutes), and review/LOG.md. Then give the final message with headings DONE / VERIFIED / FINDINGS / RECOMMENDATION / LEFT, the side-by-side table, concrete defects of each design and the file list." < /dev/null > codex_run/review_resume_events.jsonl 2> codex_run/review_resume_stderr.log
echo "review resume exit $?" >> codex_run/started.txt
