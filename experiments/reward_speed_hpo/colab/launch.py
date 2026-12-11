"""Start the study's workers on a bootstrapped Colab host, detached.

Run with ``colab exec -f colab/launch.py``; it starts four independent workers
(one runs root and one Optuna study each) under ``nohup`` and returns at once.
The heavy work never runs inside the exec call, so a client reply timeout cannot
kill it.

Environment:
    ``RSH_WORKERS``  worker count (default 4)
    ``RSH_TRIALS``   trials per worker (default 5)
    ``RSH_ROOT``     study root (default /content/runs/reward_speed_hpo)
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO = Path("/content/deepracer-studies")
RUN_ROOT = Path(os.environ.get("RSH_ROOT", "/content/runs/reward_speed_hpo"))
WORKERS = int(os.environ.get("RSH_WORKERS", "4"))
TRIALS = int(os.environ.get("RSH_TRIALS", "5"))
#: Interpreter that has the library installed: the host-bootstrap venv when it
#: exists, otherwise Colab's own python (which `bootstrap.sh` installs into).
VENV_PYTHON = Path("/content/deepracer-genesis/.host-venv/bin/python")


def _python() -> str:
    """Return the interpreter the study's entry point should run under.

    Returns:
        The host-bootstrap venv's python when present, else ``python``.
    """
    return str(VENV_PYTHON) if VENV_PYTHON.exists() else "python"


def main() -> int:
    """Launch every worker detached and print the log paths.

    Returns:
        0 when the processes were spawned.
    """
    status = Path("/content/bootstrap.status")
    if status.exists() and not status.read_text().startswith("ok"):
        print(f"bootstrap is not ok: {status.read_text().strip()}")
        return 1
    if not VENV_PYTHON.exists() and not Path("/content/deepracer-genesis").exists():
        print("no library checkout: run bootstrap_now.py first")
        return 1
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONNOUSERSITE": "1",
           "RSH_ROOT": str(RUN_ROOT)}
    env.pop("PYTHONPATH", None)
    for index in range(WORKERS):
        log = RUN_ROOT / f"w{index}.log"
        cmd = ["nohup", _python(), "-u", str(REPO / "experiments/reward_speed_hpo/run_hpo.py"),
               "worker", str(index), str(TRIALS)]
        with open(log, "w") as handle:
            proc = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=handle,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        print(f"worker {index} pid={proc.pid} log={log}")
    print(f"root={RUN_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
