"""Start the Colab bootstrap detached, then print how to poll it.

Run with ``colab exec -s <session> -f colab/start.py``. The clone + pip install
takes minutes and must not sit inside the exec call: this script makes one small
shallow clone (just to get ``bootstrap.sh``), starts it under ``nohup`` and
returns at once. Poll ``colab/status.py``.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

STUDIES = Path("/content/deepracer-studies")
STUDIES_URL = "https://github.com/Luna-v0/deepracer-studies.git"
STUDIES_BRANCH = os.environ.get("STUDIES_BRANCH", "examples")
BOOTSTRAP = "experiments/perception_policy/colab/bootstrap.sh"


def main() -> int:
    """Clone the studies repo if needed, spawn the bootstrap, and return.

    Returns:
        0 when the bootstrap process started, 1 when the clone failed.
    """
    if not (STUDIES / BOOTSTRAP).exists():
        subprocess.run(["rm", "-rf", str(STUDIES)], check=False)
        clone = subprocess.run(
            ["git", "clone", "--depth", "1", "-b", STUDIES_BRANCH,
             STUDIES_URL, str(STUDIES)],
            capture_output=True, text=True, timeout=180,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
        if clone.returncode != 0:
            print("clone failed:", clone.stderr.strip()[-800:])
            return 1
    subprocess.run(["chmod", "+x", str(STUDIES / BOOTSTRAP)], check=False)
    subprocess.Popen(
        ["nohup", "bash", str(STUDIES / BOOTSTRAP)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True)
    print(f"bootstrap started; poll with colab/status.py "
          f"(log /content/bootstrap.log, status /content/bootstrap.status)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
