"""Distilled camera student front: thin facade over :mod:`experiments.scripts.dr_distill`.

The round's code now lives concern-split in the ``dr_distill`` package
(``config``/``spec``/``runner``/``cli``). This module stays at the old path —
it is the ``python -m experiments.scripts.distill_camera`` entry point and
the ``import distill_camera`` of ``dr_distill.ipynb`` — and re-exports the
whole namespace, so every existing import path behaves as before.
"""

from __future__ import annotations

from experiments.scripts.dr_distill import (  # noqa: F401
    DISTILL_LR,
    EVAL_EVERY,
    GRADIENT_LENGTH,
    GROUP,
    HOLDOUT_TRACKS,
    INIT_STD,
    LEDGER,
    NUM_ENVS,
    Path,
    ROOT,
    SEEDS,
    Sequence,
    TEACHER_CKPT,
    TOTAL_STEPS,
    _append_ledger,
    _read_scalars,
    argparse,
    base_tracks,
    car_timing_spec,
    dataclasses,
    finished,
    glob,
    json,
    main,
    os,
    resume_path,
    run_distill,
    run_seed,
    smoke,
    spec_for,
    time,
)

__all__ = [
    "DISTILL_LR",
    "EVAL_EVERY",
    "GRADIENT_LENGTH",
    "GROUP",
    "HOLDOUT_TRACKS",
    "INIT_STD",
    "LEDGER",
    "NUM_ENVS",
    "ROOT",
    "SEEDS",
    "TEACHER_CKPT",
    "TOTAL_STEPS",
    "_append_ledger",
    "_read_scalars",
    "argparse",
    "base_tracks",
    "car_timing_spec",
    "dataclasses",
    "finished",
    "glob",
    "json",
    "main",
    "os",
    "resume_path",
    "run_distill",
    "run_seed",
    "smoke",
    "spec_for",
    "time",
    "Path",
    "Sequence",
]

if __name__ == "__main__":
    raise SystemExit(main())
