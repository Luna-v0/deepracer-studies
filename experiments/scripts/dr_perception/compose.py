"""Composing the round's CNN with the frozen feature policy, closed loop.

These specs are never trained: the composed pipeline plugs a retrained
CNN into dr_feature's stack and scores it on the no-DR holdout, exactly
as the single-module round did.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from deepracer_genesis.experiment import (
    PPO,
    CameraEnvironment,
    Evaluation,
    RewardShaping,
    VectorPolicy,
)
from deepracer_genesis.experiment.evaluator import (
    build_single_track_sim,
    evaluate_on_tracks,
)
from deepracer_genesis.experiment.visualize import _rsl_actor
from deepracer_genesis.perception.features import CNNPerceptionFeatures

from experiments.scripts import car_timing_retrain as ct

from .config import EVAL_NUM_ENVS

if TYPE_CHECKING:
    from deepracer_genesis.experiment import ExperimentSpec


def find_feature_policy_ckpt(root: str = "runs/dr_feature",
                             variant: str = "full",
                             seed: int = 0) -> str | None:
    """Locate a finished dr_feature policy checkpoint for composition.

    Args:
        root: The feature round's runs root.
        variant: Which condition's policy composes with the CNN
            (``"full"`` for the deployment recipe, ``"none"`` for the
            no-DR ceiling).
        seed: Preferred seed; the first match under any seed wins.

    Returns:
        Path to ``model.pt`` or None when that round has not run.
    """
    base = Path(root) / variant
    if not base.is_dir():
        return None
    hits = sorted(base.glob(f"*-{seed}-*/model.pt")) or \
        sorted(base.glob("*/model.pt"))
    return str(hits[0]) if hits else None


def compose_spec_for(cnn_ckpt: str, seed: int, *,
                     num_envs: int = EVAL_NUM_ENVS) -> ExperimentSpec:
    """Build the composed pipeline spec: camera env, frozen CNN, feature MLP.

    Mirrors dr_feature's stack with the state swapped for
    ``CNNPerceptionFeatures`` (the round's frozen feature policy consumes
    it unchanged); the closed-loop holdout itself strips all DR via
    ``build_single_track_sim``, so no DR stage goes on here.

    Args:
        cnn_ckpt: The condition's ``model.pt`` from :func:`train_condition`.
        seed: Eval seed (drives env reset order).
        num_envs: Parallel envs per holdout track.

    Returns:
        A spec whose training budget is nominal (it is never trained).
    """
    pipe = (
        CameraEnvironment(
            num_envs=num_envs,
            tracks=ct.HOLDOUT_TRACKS,
            resolution=ct.RESOLUTION,
            frame_stack=4,
            random_direction=True,
            control_dt_s=ct.CONTROL_DT_S,
            feature_set=CNNPerceptionFeatures,
            feature_params={"checkpoint": str(cnn_ckpt)},
        )
        >> VectorPolicy(keys=("state",),
                        mlp={"hidden": (256, 256), "activation": "relu"})
        >> RewardShaping(fn=ct.reward_speed_target, scales=ct.REWARD_SCALES,
                         params={"target_speed": ct.TARGET_SPEED})
        >> PPO(**ct.PPO_BEST, horizon_s=ct.HORIZON_S,
               lam_horizon_s=ct.LAM_HORIZON_S)
        >> Evaluation(real_tracks=ct.HOLDOUT_TRACKS,
                      eval_num_envs=num_envs)
    )
    return pipe.build(seed=seed, total_env_steps=1, eval_every_steps=1,
                      group="dr_perception", variant="composed_holdout")


def closed_loop_holdout(cnn_ckpt: str, policy_ckpt: str, seed: int, *,
                        tracks: Sequence[str] = ct.HOLDOUT_TRACKS,
                        num_envs: int = EVAL_NUM_ENVS) -> dict:
    """Score one retrained CNN through the frozen policy, no DR anywhere.

    The composed pipeline's transfer read: a fresh nominal sim per track
    (``build_single_track_sim`` strips every DR slice), the stored
    dr_feature weights driving CNN-estimated features.

    Args:
        cnn_ckpt: The condition's perception checkpoint.
        policy_ckpt: A finished feature-policy ``model.pt``.
        seed: Eval seed.
        tracks: Holdout tracks (the round's 4 by default).
        num_envs: Episodes per track.

    Returns:
        ``{track: metrics}`` exactly as ``evaluate_on_tracks`` reports;
        gate with :func:`pick_completion` (clean_completion_rate first).
    """
    spec = compose_spec_for(cnn_ckpt, seed, num_envs=num_envs)
    out = {}
    for track in tracks:
        sim = build_single_track_sim(spec, track, num_envs)
        actor = _rsl_actor(spec, policy_ckpt, sim)
        with torch.inference_mode():
            out[track] = evaluate_on_tracks(
                actor, (track,), sim_factory=lambda t, s=sim: s)[track]
    return out


def record_holdout(root: str, condition: str, seed: int, holdout: dict) -> dict:
    """Merge a closed-loop holdout dict into a run's perception record.

    Args:
        root: The round's runs root.
        condition: Condition name (the matrix's ``name``).
        seed: The run's seed.
        holdout: ``{track: metrics}`` from :func:`closed_loop_holdout`.

    Returns:
        The updated record.

    Raises:
        FileNotFoundError: When that run has no perception record yet.
    """
    path = Path(root) / condition / f"seed{seed}" / "perception_record.json"
    if not path.is_file():
        raise FileNotFoundError(f"train that condition first: {path}")
    rec = json.loads(path.read_text())
    rec["holdout"] = holdout
    path.write_text(json.dumps(rec, indent=2))
    return rec
