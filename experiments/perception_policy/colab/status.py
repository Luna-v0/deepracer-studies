"""Report a bootstrapped Colab host's state: GPU, bootstrap, training progress.

Run with ``colab exec -s <session> -f colab/status.py`` between polls. It reads
the bootstrap status, the training log tail and the cell ledger; it never
touches the training process.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

RUN_ROOT = Path(os.environ.get("PPH_ROOT", "/content/runs/perception_policy"))
STATUS = Path("/content/bootstrap.status")
BOOT_LOG = Path("/content/bootstrap.log")
TRAIN_LOG = RUN_ROOT / "logs" / "seed2015481703.log"


def _gpu() -> str:
    """Return one line describing the GPU and its memory use.

    Returns:
        A ``name total used util`` line, or ``none``.
    """
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader"], capture_output=True, text=True,
            timeout=20).stdout.strip() or "none"
    except Exception:
        return "none"


def _tail(path: Path, n: int = 6) -> str:
    """Return the last ``n`` non-empty lines of a file, or a marker.

    Args:
        path: File to read.
        n: Lines to keep.

    Returns:
        The tail joined by newlines, or ``"<missing>"``.
    """
    if not path.exists():
        return "<missing>"
    lines = [line for line in path.read_text(errors="replace").splitlines()
             if line.strip()]
    return "\n".join(lines[-n:])


def main() -> int:
    """Print GPU, bootstrap status, log tail and finished cells.

    Returns:
        0 always (a status probe must never fail the poll).
    """
    print("gpu:", _gpu())
    print("bootstrap:", STATUS.read_text().strip() if STATUS.exists() else "<missing>")
    print("--- bootstrap.log tail ---")
    print(_tail(BOOT_LOG, 8))
    print("--- train log tail ---")
    print(_tail(TRAIN_LOG, 6))
    ledger = TRAIN_LOG.parent.parent / "cells.jsonl"
    if ledger.exists():
        rows = [json.loads(line) for line in ledger.read_text().splitlines() if line]
        for row in rows:
            print("cell:", json.dumps(row)[:400])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
