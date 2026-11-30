"""Observation-side DR round: supervised retrains of the perception CNN.

Completes H2's two-sided decoupled round (proposal.typ :108): the three
observation groups (camera_geometry, image, background) act on the CNN's
training frames, the three policy groups act in ``dr_feature.ipynb``. Each
condition retrains the stock ``PerceptionCNN`` (genesis
``experiments/perception/train_cnn.py`` recipe) with the condition's DR
applied offline to the frame cache, scores it per-channel RMSE on
DR-stripped holdout frames, and (optionally) through the composed
pipeline's no-DR closed-loop holdout. Nothing launches here without the
caller; the notebook ships ``RUN = False``.

The package splits the old single module by concern: ``config`` (run
knobs), ``groups`` (observation slice), ``augment`` (frame-space DR and
dataset), ``train`` (the retrains), ``matrix`` (plan/run), ``results``
(gates and tables), ``compose`` (closed-loop composition). This facade
re-exports the whole namespace, so ``dr_perception`` stays a drop-in
module import for the notebook and tests.

Set ``DEEPRACER_DATA_ROOT`` (relative to the notebook cwd, per the retired
camera proofs) BEFORE importing this module: genesis reads it once at import.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from deepracer_genesis.datasets.splits import PRINTED_TRACKS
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
from deepracer_genesis.experiment.visualize import _rsl_actor  # noqa: F401
from deepracer_genesis.perception.dataset import RolloutDataset
from deepracer_genesis.perception.features import CNNPerceptionFeatures
from deepracer_genesis.perception.model import (
    CHANNEL_NAMES,
    SIGMA,
    PerceptionCNN,
    save_checkpoint,
)
from deepracer_genesis.randomization.image_aug import apply_image_aug
from torch import nn
from torch.utils.data import DataLoader, Subset

from experiments.scripts import car_timing_retrain as ct
from experiments import dr_optimization

from .augment import (  # noqa: F401
    DRPerceptionDataset,
    _apply_geometry,
    _make_loaders,
    _sample_geometry,
    offline_aug_config,
    resolve_dataset_tracks,
)
from .compose import (
    closed_loop_holdout,
    compose_spec_for,
    find_feature_policy_ckpt,
    record_holdout,
)
from .config import (
    BATCH,
    COLLECT_SUFFIX,
    DATASET_SUFFIX,
    EPOCHS,
    EVAL_NUM_ENVS,
    LR,
    RENDER_FOV_DEG,
    SMOKE_STACKS,
    STRIDE,
    TRAIN_TRACKS,
    VAL_MAX,
    WEIGHT_DECAY,
)
from .groups import (  # noqa: F401
    _OBSERVATION_GROUPS,
    background_bank_ready,
    observation_groups,
    perception_matrix,
)
from .matrix import plan_matrix, run_perception_matrix
from .results import (  # noqa: F401
    _gate_values,
    _track_values,
    combined_conditions_frame,
    e19_track_rule,
    load_perception_results,
    pick_completion,
    pixel_shift_note,
    rmse_table,
)
from .train import (  # noqa: F401
    _val_mse,
    evaluate_rmse,
    train_condition,
)

__all__ = [
    "BATCH",
    "CHANNEL_NAMES",
    "COLLECT_SUFFIX",
    "DATASET_SUFFIX",
    "EPOCHS",
    "EVAL_NUM_ENVS",
    "LR",
    "PPO",
    "PRINTED_TRACKS",
    "RENDER_FOV_DEG",
    "SIGMA",
    "SMOKE_STACKS",
    "STRIDE",
    "TRAIN_TRACKS",
    "TYPE_CHECKING",
    "VAL_MAX",
    "WEIGHT_DECAY",
    "CNNPerceptionFeatures",
    "CameraEnvironment",
    "DRPerceptionDataset",
    "DataLoader",
    "Evaluation",
    "Path",
    "PerceptionCNN",
    "RewardShaping",
    "RolloutDataset",
    "Sequence",
    "Subset",
    "VectorPolicy",
    "apply_image_aug",
    "background_bank_ready",
    "build_single_track_sim",
    "closed_loop_holdout",
    "combined_conditions_frame",
    "compose_spec_for",
    "ct",
    "dr_optimization",
    "e19_track_rule",
    "evaluate_on_tracks",
    "evaluate_rmse",
    "find_feature_policy_ckpt",
    "json",
    "load_perception_results",
    "nn",
    "np",
    "observation_groups",
    "offline_aug_config",
    "os",
    "perception_matrix",
    "pick_completion",
    "pixel_shift_note",
    "plan_matrix",
    "record_holdout",
    "resolve_dataset_tracks",
    "rmse_table",
    "run_perception_matrix",
    "save_checkpoint",
    "torch",
    "train_condition",
]