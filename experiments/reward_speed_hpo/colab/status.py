"""Report a bootstrapped Colab host's state: GPU, log tails, artefact counts.

Run with ``colab exec -f colab/status.py --timeout 60`` between polls of a
running campaign. It reads the study root only; it never touches the training
processes.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

RUN_ROOT = Path(os.environ.get("RSH_ROOT", "/content/runs/reward_speed_hpo"))


def _gpu() -> str:
    """Return one line describing the GPU and its memory use.

    Returns:
        A ``name total used`` line, or ``none``.
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20).stdout.strip()
        return out or "none"
    except Exception:
        return "none"


def _count(pattern: str) -> int:
    """Count files matching a glob under the study root.

    Args:
        pattern: Glob pattern relative to the run root.

    Returns:
        The number of matching files.
    """
    return len(list(RUN_ROOT.glob(pattern)))


def main() -> int:
    """Print the host and run-tree state.

    Returns:
        0 always (a status probe should not fail the caller).
    """
    print("gpu:", _gpu())
    for name in ("/content/bootstrap.status", "/content/genesis.sha",
                 "/content/studies.sha"):
        path = Path(name)
        print(f"{name}: {path.read_text().strip() if path.exists() else 'missing'}")
    cells = sorted(RUN_ROOT.glob("w*/results.jsonl"))
    total = 0
    for path in cells:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        total += len(rows)
        best = max((r["objective"] for r in rows), default=float("nan"))
        print(f"  {path}: {len(rows)} cells, best {best:.4f}")
    print(f"cells done: {total}")
    print(f"eval_records: {_count('w*/**/eval_record.json')}")
    print(f"models: {_count('w*/**/model*.pt')}")
    print(f"study_dbs: {_count('w*/study.db')}")
    for index in range(4):
        log = RUN_ROOT / f"w{index}.log"
        if not log.exists():
            continue
        tail = log.read_text().splitlines()[-4:]
        print(f"--- w{index}.log ---")
        for line in tail:
            print("   ", line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
