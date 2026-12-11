"""Exercise the study end to end at toy scale: one trial, one cell, then report.

Not a test of the science — it proves the plumbing a real campaign depends on:
the Optuna ledger, the per-cell ``results.jsonl``, ``collect.py``'s merge and
``report.py``'s tables. Writes under the scratch root, never the study's tree.

Usage:
    ``python selfcheck.py``
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import constants as C  # noqa: E402
import hpo  # noqa: E402

ROOT = str(Path(C.ROOT).parent / "reward_speed_hpo_selfcheck")


def main() -> int:
    """Run one tiny trial, then collect and report it.

    Returns:
        0 when the ledger, the merge and the report all produced output.
    """
    C.NUM_ENVS = 8
    C.STEPS = 20_000
    C.EVAL_EVERY = 10_000
    C.EARLY_STOP = {"metric": "clean_completion_rate", "patience": 2,
                    "min_steps": 10_000, "min_delta": 0.0}
    C.TRAIN_TRACKS = ("Canada_Training", "Singapore")
    C.FOLD_TRACKS = ("Canada_Training", "Singapore", "2022_may_open")
    C.ROOT = ROOT
    C.WORKER_ROOTS = (str(Path(ROOT) / "w0"),)
    study = hpo.SingleFoldHPO(worker=0, n_trials=1,
                              seeds=(C.SEEDS[0],)).tune()
    print(f"study trials={len(study.trials)} "
          f"values={[t.value for t in study.trials]}")
    python = sys.executable
    for script in ("collect.py", "report.py"):
        proc = subprocess.run([python, str(HERE / script)], capture_output=True,
                              text=True, env={**__import__("os").environ,
                                              "RSH_ROOT": ROOT})
        print(f"--- {script} rc={proc.returncode}")
        print((proc.stdout or proc.stderr).strip()[-2000:])
        if proc.returncode != 0:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
