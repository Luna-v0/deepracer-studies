"""Run knobs for the observation-side DR round in one settings module.

Corpus suffixes, render geometry, the genesis train_cnn recipe
constants, and the closed-loop holdout budget live here; the concern
modules import them (plus the ``_facade`` seam helper) from this leaf.
"""

from __future__ import annotations

import sys
from types import ModuleType

from deepracer_genesis.datasets.splits import PRINTED_TRACKS

from experiments.scripts import car_timing_retrain as ct


def _facade() -> ModuleType:
    """The dr_perception package module: the live, patchable namespace.

    Internal callers resolve the patchable seams (``resolve_dataset_tracks``
    and the ``_OBSERVATION_GROUPS`` cache) through it at call time, so
    patches onto ``dr_perception`` — the tests' stub fixture — take effect
    exactly as they did in the pre-split single module.

    Returns:
        The imported package module this submodule belongs to.
    """
    return sys.modules[__package__]


#: The camera frames are rendered at the DR range's top FOV and cropped
#: down (dr_optimization group comment): 52 deg vFOV, crop 38-52.
RENDER_FOV_DEG = 52.0


#: Rollout-corpus suffix of the frames the CNN round trains on. Reuses
#: the retired camera proofs' as-rendered collections (tracks present);
#: tracks are collected under a fresh suffix, never over the old dirs.
DATASET_SUFFIX = "_proof"
COLLECT_SUFFIX = "_drp"


#: Superset of the round's frame corpus: the DR round's 7 train tracks
#: minus the two printed car-side TEST tracks (proposal :1828 reserves
#: them; GLM review (d) #1 flagged the leak — the CNN round must not
#: repeat it).
TRAIN_TRACKS = tuple(t for t in ct.TRAIN_TRACKS if t not in PRINTED_TRACKS)


# --- training recipe: mirrors genesis experiments/perception/train_cnn.py ---
EPOCHS = 8
BATCH = 64
LR = 1e-4
WEIGHT_DECAY = 1e-4
VAL_MAX = 60_000
STRIDE = 1
SMOKE_STACKS = 256


#: Episodes per closed-loop holdout track (proposal :1832 "64 episodes").
EVAL_NUM_ENVS = 64
