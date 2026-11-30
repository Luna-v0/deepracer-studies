"""Distilled camera student: rsl_rl DAgger from the safe-recipe feature teacher.

Why: pure-camera PPO is unreliable in this sim (E34: 2/69 trainings learned,
0/4 reproduced on fresh seeds, 14/14 same-seed reruns diverged) while the
feature/proprio policies are reliable (0.866-0.978 completion). The camera
student never has to discover driving from images: it regresses the teacher's
action mean on the observations it visits, with the teacher reading the live
``state`` vector the camera env already emits (bridge evidence:
``dissertation/deepracer-genesis/reports/2026-11-16-distillation-bridge.md``).

The training loop is genesis' own ``run_distill`` (same chunked
learn/eval/holdout/checkpoint body as ``run_rsl``), so a run leaves the same
``eval_record.json``, telemetry, TensorBoard and ``model_last.pt`` resume point.

Usage (from the studies root, genesis venv):
    python -m experiments.scripts.distill_camera smoke            # CPU, minutes
    gpu run fantasy --need 12000 --ttl 14400 -- \
        python -m experiments.scripts.distill_camera run --seeds 0 1

The package splits the old single module by concern: ``config`` (run knobs),
``spec`` (spec construction), ``runner`` (train/resume/ledger/smoke), ``cli``
(argparse front). ``experiments.scripts.distill_camera`` stays as a thin
facade re-exporting this namespace, so the CLI entry point, the notebook
import and ``obs_capture``'s imports are unchanged.
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os
import time
from collections.abc import Sequence
from pathlib import Path

from deepracer_genesis.experiment.rsl_backend import run_distill

from experiments.scripts.car_timing_retrain import HOLDOUT_TRACKS, car_timing_spec

from .cli import main
from .config import (  # noqa: F401
    DISTILL_LR,
    EVAL_EVERY,
    GRADIENT_LENGTH,
    GROUP,
    INIT_STD,
    LEDGER,
    NUM_ENVS,
    ROOT,
    SEEDS,
    TEACHER_CKPT,
    TOTAL_STEPS,
)
from .runner import (  # noqa: F401
    _append_ledger,
    _read_scalars,
    finished,
    resume_path,
    run_seed,
    smoke,
)
from .spec import base_tracks, spec_for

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
