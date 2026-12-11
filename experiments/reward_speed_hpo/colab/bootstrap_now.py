"""Start the Colab bootstrap detached, then print how to poll it.

Run with ``colab exec -f colab/bootstrap_now.py``. The clone + pip install takes
minutes, so it must not run inside the exec call: this script makes one small
shallow clone (just to get ``bootstrap.sh``), starts it under ``nohup`` and
returns at once.

Poll with::

    colab exec -f colab/status.py --timeout 60
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

STUDIES = Path("/content/deepracer-studies")
STATUS = Path("/content/bootstrap.status")
STUDIES_URL = "https://github.com/Luna-v0/deepracer-studies.git"
STUDIES_BRANCH = os.environ.get("STUDIES_BRANCH", "examples")


def main() -> int:
    """Clone the studies repo if needed, spawn the bootstrap, and return.

    Returns:
        0 when the bootstrap process started, 1 when the clone failed.
    """
    if not (STUDIES / "experiments/reward_speed_hpo/colab/bootstrap.sh").exists():
        subprocess.run(["rm", "-rf", str(STUDIES)], check=False)
        clone = subprocess.run(
            ["git", "clone", "--depth", "1", "-b", STUDIES_BRANCH,
             STUDIES_URL, str(STUDIES)],
            capture_output=True, text=True, timeout=180,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
        if clone.returncode != 0:
            print("clone failed:", clone.stderr.strip()[-800:])
            return 1
    script = STUDIES / "experiments/reward_speed_hpo/colab/bootstrap.sh"
    STATUS.write_text("starting\n")
    with open("/content/bootstrap.log", "w") as log:
        proc = subprocess.Popen(["nohup", "sh", str(script)], cwd="/content",
                                stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
    print(f"bootstrap pid={proc.pid} log=/content/bootstrap.log status={STATUS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
