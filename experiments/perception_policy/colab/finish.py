"""Wait for a cell to finish, then recover its holdout and append its ledger row.

Run with ``colab exec -s <session> -f colab/finish.py`` on a host whose cell is
training. The inline holdout needs a second simulator beside the 512-env
training one and runs out of VRAM around track 7 of 12, so a cell can end with
no score at all. This waits for the trainer to exit, re-evaluates its
``model.pt`` in a fresh (empty) GPU process, writes the 12-track holdout into
the cell's ``eval_record.json`` and appends the ledger row ``run_cell`` could
not write.

Environment:
    ``PPH_ROOT``  run root to watch (default ``/content/runs/perception_policy``)
    ``PPH_ENVS``  envs the cell trained at (default 512)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/content/deepracer-studies")
WORK = REPO / "experiments/perception_policy"
ROOT = Path(os.environ.get("PPH_ROOT", "/content/runs/perception_policy"))
ENVS = os.environ.get("PPH_ENVS", "512")
LOG = Path("/content/recover.log")
TRAINER = "runner.py worker"
CHILD = "--child"


def say(msg: str) -> None:
    """Append one timestamped line to the watcher's log.

    Args:
        msg: Line to record.
    """
    with open(LOG, "a") as handle:
        handle.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
        handle.flush()


def _trainer_alive() -> bool:
    """Return whether a training worker is still running."""
    return subprocess.run(["pgrep", "-f", TRAINER],
                          capture_output=True).returncode == 0


def _finish() -> int:
    """Recover the newest cell's holdout and append its done row.

    Returns:
        0 when the record ends up with every holdout track, else 1.
    """
    say("watcher up; waiting for the trainer")
    while _trainer_alive():
        time.sleep(60)
    say("trainer exited")
    records = sorted(ROOT.rglob("eval_record.json"),
                     key=lambda p: p.stat().st_mtime)
    if not records:
        say("no eval_record.json: nothing to recover")
        return 1
    run_dir = records[-1].parent
    data = json.loads(records[-1].read_text())
    train = data.get("train") or {}
    steps = int(train.get("total_env_steps") or 0)
    wall = float(train.get("wall_clock_s") or 0.0)
    fps = float(train.get("steps_per_s") or 0.0)
    say(f"run_dir={run_dir} steps={steps} wall={wall} fps={fps}")
    if not steps:
        say("record has no train block: recover by hand")
        return 1
    cmd = [sys.executable, "recover_holdout.py", str(run_dir), "--envs", ENVS,
           "--steps", str(steps), "--wall", str(wall), "--fps", str(fps)]
    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONNOUSERSITE": "1",
           "PPH_ENVS": ENVS, "PPH_ROOT": str(ROOT), "TMPDIR": "/content/tmp"}
    say("recover: " + " ".join(cmd))
    res = subprocess.run(cmd, cwd=str(WORK), env=env, capture_output=True,
                         text=True, timeout=5400)
    say(f"recover exit={res.returncode}")
    say((res.stdout or "")[-1500:])
    say((res.stderr or "")[-1500:])
    if res.returncode != 0:
        return 1
    record = json.loads((run_dir / "eval_record.json").read_text())
    holdout = record.get("holdout") or {}
    say(f"holdout tracks={len(holdout)}")
    sys.path.insert(0, str(WORK))
    import constants as C                                        # noqa: PLC0415
    from deepracer_genesis.experiment.cv import fold_objective   # noqa: PLC0415
    spec_env = ((record.get("spec") or {}).get("env") or {})
    row = {
        "event": "done", "seed": int(run_dir.name.split("-")[-2]),
        "spec_id": run_dir.name.split("-")[-1],
        "num_envs": int(spec_env.get("num_envs") or 0),
        "obs_dim": C.OBS_DIM, "run_dir": str(run_dir), "reused": False,
        "steps": steps, "early_stopped": bool(train.get("early_stopped")),
        "wall_s": wall, "steps_per_s": fps,
        "completion": float((record.get("metrics") or {}).get(
            "completion_rate", 0.0)),
        "objective": float(fold_objective(record, C.FOLD_TRACKS)),
        "clean": {t: float(holdout[t]["clean_completion_rate"])
                  for t in C.FOLD_TRACKS},
        "recovered_holdout": True,
    }
    with open(ROOT / "cells.jsonl", "a") as handle:
        handle.write(json.dumps(row) + "\n")
    say(f"DONE row: obj={row['objective']:.4f} steps={steps} fps={fps:.0f}")
    return 0


def main() -> int:
    """Detach into the watcher on the first call; watch in the child.

    Returns:
        0 when the detached watcher started (or the child recovered), 1 when
        the checkout is incomplete.
    """
    if CHILD in sys.argv:
        return _finish()
    entry = WORK / "colab" / "finish.py"
    if not entry.exists():
        print(f"missing {entry}: run colab/start.py first")
        return 1
    env = {**os.environ, "PPH_ROOT": str(ROOT), "PPH_ENVS": ENVS}
    with open("/content/finish.out", "w") as out:
        proc = subprocess.Popen(
            ["nohup", sys.executable, str(entry), CHILD], cwd=str(WORK),
            env=env, stdout=out, stderr=subprocess.STDOUT,
            start_new_session=True)
    print(f"watcher pid={proc.pid} root={ROOT} envs={ENVS} log={LOG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
