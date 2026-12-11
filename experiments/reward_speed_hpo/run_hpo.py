"""Entry point: run one worker of the reward/speed-envelope search.

Usage: ``python run_hpo.py worker 0`` (or ``check`` / ``status``). The folder is
put on ``sys.path`` so the script runs from any working directory, on the local
box or on a rented host.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import hpo  # noqa: E402  (path set above)

if __name__ == "__main__":
    raise SystemExit(hpo.main())
