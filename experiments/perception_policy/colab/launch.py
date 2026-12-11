"""Start this host's perception cell on a bootstrapped Colab host, detached.

Run with ``colab exec -s <session> -f colab/launch.py``. It starts one worker
(seed 2015481703, the L4's own cell) under ``nohup`` and returns at once, so a
client reply timeout cannot kill the run.

Environment:
    ``PPH_ENVS``   parallel envs (default 512, the measured L4-safe size)
    ``PPH_ROOT``   run root (default /content/runs/perception_policy)
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO = Path("/content/deepracer-studies")
RUN_ROOT = Path(os.environ.get("PPH_ROOT", "/content/runs/perception_policy"))
ENVS = os.environ.get("PPH_ENVS", "512")
LOG = RUN_ROOT / "logs" / "seed2015481703.log"


def main() -> int:
    """Launch the worker detached and print the log path.

    Returns:
        0 when the process started, 1 when the checkout is not bootstrapped.
    """
    entry = REPO / "experiments/perception_policy/runner.py"
    if not entry.exists():
        print(f"missing {entry}: run colab/start.py first")
        return 1
    LOG.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PPH_ENVS": ENVS, "PPH_ROOT": str(RUN_ROOT),
           "MPLBACKEND": "Agg", "PYTHONNOUSERSITE": "1",
           "TMPDIR": "/content/tmp"}
    Path("/content/tmp").mkdir(exist_ok=True)
    subprocess.Popen(
        ["nohup", "python", str(entry), "worker", "1", "2"],
        cwd=str(entry.parent), env=env,
        stdout=open(LOG, "w"), stderr=subprocess.STDOUT,
        start_new_session=True)
    print(f"launched worker 1/2 envs={ENVS} root={RUN_ROOT} log={LOG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
