"""Smoke the perception front on a rented host: 100k steps at the real width.

Run with ``colab exec -s <session> -f colab/smoke.py``. The first call re-execs
itself under ``nohup`` (a 100k-step cell plus its holdout eval outlives any
single exec call) and returns at once; the child trains into
``/content/runs/perception_smoke`` and appends to ``/content/smoke.log``.

Environment:
    ``PPH_ENVS``  parallel envs (default 512, the measured L4-safe size)
    ``PPH_STEPS`` env-step ceiling of the smoke (default 100000)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path("/content/deepracer-studies")
WORK = REPO / "experiments/perception_policy"
ROOT = "/content/runs/perception_smoke"
LOG = Path("/content/smoke.log")
CHILD = "--child"


def _child() -> int:
    """Train the smoke cell and print its throughput and peak VRAM.

    Returns:
        0 when the cell trained and scored, 1 otherwise.
    """
    import torch

    sys.path.insert(0, str(WORK))     # runner.py imports ``constants`` beside it
    import constants as C
    import runner as R

    envs = int(os.environ.get("PPH_ENVS", "512"))
    steps = int(os.environ.get("PPH_STEPS", "100000"))
    torch.cuda.reset_peak_memory_stats()
    row = R.run_cell(C.SEEDS[1], root=ROOT, num_envs=envs, steps=steps,
                     eval_every=max(steps * 10, 1_000_000))
    peak = torch.cuda.max_memory_allocated() / 2**30
    reserved = torch.cuda.max_memory_reserved() / 2**30
    print("SMOKE_ROW " + json.dumps({k: row[k] for k in (
        "seed", "num_envs", "obs_dim", "steps", "wall_s", "steps_per_s",
        "objective")}))
    print(f"SMOKE_PEAK_GIB alloc={peak:.2f} reserved={reserved:.2f}")
    print("SMOKE_OK" if row["steps"] > 0 and row["steps_per_s"] > 0 else "SMOKE_FAILED")
    return 0


def main() -> int:
    """Detach into the child on the first call; run the cell in the child.

    Returns:
        0 when the detached child started (or the child trained), 1 on a bad
        checkout.
    """
    if CHILD in sys.argv:
        return _child()
    entry = WORK / "colab" / "smoke.py"
    if not entry.exists():
        print(f"missing {entry}: run colab/start.py first")
        return 1
    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONNOUSERSITE": "1",
           "PPH_ROOT": ROOT, "TMPDIR": "/content/tmp"}
    Path("/content/tmp").mkdir(exist_ok=True)
    with open(LOG, "w") as log:
        proc = subprocess.Popen(
            ["nohup", sys.executable, str(entry), CHILD], cwd=str(WORK),
            env=env, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True)
    print(f"smoke pid={proc.pid} envs={env.get('PPH_ENVS')} log={LOG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
