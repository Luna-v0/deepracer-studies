"""Measure the study's real training throughput on whatever host runs it.

One short cell of the study's own pipeline (same envs, same PPO, same reward),
scored and timed end to end: the number it prints is the `steps/s` a worker of
this study actually gets on this machine. Run it on the local box and on a
rented host before deciding how many workers fit.

Usage:
    ``python bench.py [steps] [envs]``

Environment overrides: ``RSH_BENCH_STEPS``, ``RSH_BENCH_ENVS``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import constants as C  # noqa: E402
import hpo  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Run one timed cell and print its throughput as JSON.

    Args:
        argv: ``[steps] [envs]``; both optional.

    Returns:
        0 when the cell trained and reported.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    steps = int(argv[0]) if argv else int(os.environ.get("RSH_BENCH_STEPS",
                                                         "200000"))
    envs = int(argv[1]) if len(argv) > 1 else int(os.environ.get("RSH_BENCH_ENVS",
                                                                 "1024"))
    C.NUM_ENVS = envs
    C.STEPS = steps
    C.EVAL_EVERY = steps          # one eval, at the end
    C.EARLY_STOP = {"metric": "clean_completion_rate", "patience": 99,
                    "min_steps": steps, "min_delta": 0.0}
    C.TRAIN_TRACKS = ("Canada_Training",)
    C.FOLD_TRACKS = ("Canada_Training",)
    root = str(Path(C.ROOT).parent / "reward_speed_hpo_bench")
    started = time.perf_counter()
    cell = hpo.run_cell(dict(C.BASE_HP), C.SEEDS[0], root)
    wall = time.perf_counter() - started
    out = {"host": os.uname().nodename, "envs": envs, "steps": cell.steps,
           "wall_s": round(wall, 2), "steps_per_s": round(cell.steps / wall, 1),
           "objective": round(cell.objective, 4),
           "gpu": _gpu_name(), "torch": _torch_version()}
    print(json.dumps(out))
    return 0


def _gpu_name() -> str:
    """Return the visible GPU's name, or ``cpu``.

    Returns:
        The device name reported by torch.
    """
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return "cpu"


def _torch_version() -> str:
    """Return the installed torch version string.

    Returns:
        ``torch.__version__`` or ``unknown``.
    """
    try:
        import torch
        return torch.__version__
    except Exception:
        return "unknown"


if __name__ == "__main__":
    raise SystemExit(main())
