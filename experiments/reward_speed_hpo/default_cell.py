"""One full 15M-step cell with the owner's default speed_band parameters.

The early-signal cell: same fold, same seed, same fixed PPO/MLP as the search,
but with ``w_prog 1.0, w_band 0.5, w_centre 0.3, w_grip 1.0, w_rate 0.05,
w_lap 10, w_off 10, v_lo 1.5, v_hi 2.5, v_cap 3.0`` and NO early stop, so it
trains the whole budget the study's other cells are allowed.

Usage:
    ``python default_cell.py [steps]``
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import constants as C  # noqa: E402
import hpo  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Train and score the default-parameter cell.

    Args:
        argv: ``[steps]``; defaults to the study's 15M budget.

    Returns:
        0 when the cell produced a scored record.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv:
        C.STEPS = int(argv[0])
    C.EARLY_STOP = None                     # the full budget, as asked
    root = str(Path(C.ROOT).parent / "reward_speed_hpo_default15m")
    started = time.perf_counter()
    cell = hpo.run_cell(dict(C.BASE_HP), C.SEEDS[0], root)
    wall = time.perf_counter() - started
    print(json.dumps({
        "cell": "default_params", "seed": cell.seed, "steps": cell.steps,
        "wall_s": round(wall, 1),
        "steps_per_s": round(cell.steps / wall, 1),
        "objective": round(cell.objective, 4),
        "clean": {k: round(v, 3) for k, v in cell.clean.items()},
        "run_dir": cell.run_dir}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
