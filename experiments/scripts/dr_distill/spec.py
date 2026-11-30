"""Experiment-spec construction for one distilled-camera seed.

``spec_for`` builds the camera student's spec on the accepted
``car_timing_fs2`` environment; ``base_tracks`` names the training track set
the spec declares.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

from experiments.scripts.car_timing_retrain import HOLDOUT_TRACKS, car_timing_spec

from .config import (
    EVAL_EVERY,
    GROUP,
    NUM_ENVS,
    TOTAL_STEPS,
    _facade,
    require_path,
)


def spec_for(
    seed: int,
    *,
    num_envs: int = NUM_ENVS,
    steps: int = TOTAL_STEPS,
    eval_every: int = EVAL_EVERY,
    backend: str = "gpu",
    holdout: Sequence[str] = HOLDOUT_TRACKS,
):
    """Build one seed's camera spec on the accepted car-timing_fs2 environment.

    Args:
        seed: The spec seed (also the run-dir suffix).
        num_envs: Parallel envs.
        steps: Total env-steps.
        eval_every: Periodic-eval cadence in env-steps (0 disables).
        backend: ``"gpu"`` (Madrona) or ``"cpu"`` (rasterizer, smoke only).
        holdout: Post-training no-DR holdout tracks.

    Returns:
        The validated frozen ExperimentSpec, grouped under :data:`GROUP`.

    Raises:
        FileNotFoundError: If the pre-registered teacher checkpoint is
            missing; the message names DR_TEACHER_CKPT.
    """
    # Fail here, at spec-build time, when the teacher is absent — genesis
    # would otherwise die deep inside torch.load with no env-var hint. Read
    # through the facade so patches of TEACHER_CKPT take effect.
    require_path(_facade().TEACHER_CKPT,
                 "distill teacher checkpoint (env: DR_TEACHER_CKPT)")
    # resolve through the facade: the patchable seams keep working on the
    # front module itself, as they did pre-split (single-module semantics).
    base = _facade().car_timing_spec(
        "car_timing_fs2",
        seed=seed,
        backend=backend,
        num_envs=num_envs,
        tracks=tuple(_facade().base_tracks()),
        holdout=tuple(holdout),
        steps=steps,
        eval_every=eval_every,
        draw=f"distill_s{seed}",
    )
    return dataclasses.replace(base, group=GROUP)


def base_tracks() -> tuple[str, ...]:
    """The training tracks car_timing_fs2 uses (same 7-track set as safe_recipe).

    Returns:
        Track names, in the order the spec declares them.
    """
    from experiments.scripts.car_timing_retrain import TRAIN_TRACKS

    return tuple(TRAIN_TRACKS)
