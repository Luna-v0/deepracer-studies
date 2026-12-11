"""Settings for the decoupled perception front (frozen CNN + 29-input MLP).

One import pins the fold, the seeds, the budget, the frozen encoder, the
campaign-best PPO block and the tuned ``speed_band`` reward. Nothing here is
searched: every constant is the value a cell trains under, recorded in the
spec's content hash.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from deepracer_genesis.datasets import ORIGINAL_TRACKS, PRINTED_TRACKS
from deepracer_genesis.envs.rewards import SPEED_BAND_DEFAULTS
from deepracer_genesis.experiment import OBJECTIVE_VERSION, build_folds
from deepracer_genesis.randomization.catalog import BY_NAME

#: Studies-repo root, resolved from this file (constants.py lives two levels down).
_REPO_ROOT: str = str(Path(__file__).resolve().parents[2])

# --- Track split: the campaign's fold 0 ------------------------------------
#: Physical printed car tracks: reserved, never trained or validated on.
TEST_TRACKS: tuple[str, ...] = tuple(PRINTED_TRACKS)
#: CV pool: the curated originals minus the printed car tracks.
POOL: tuple[str, ...] = tuple(
    track for track in ORIGINAL_TRACKS if track not in TEST_TRACKS)
#: Folds of the canonical five-fold split the campaign used (same seed).
FOLDS: tuple[tuple[str, ...], ...] = build_folds(POOL, 5, 0)
#: The one fold every cell trains and scores on.
FOLD_INDEX: int = 0
#: The 12 holdout tracks: the study's objective is their mean clean completion.
FOLD_TRACKS: tuple[str, ...] = tuple(FOLDS[FOLD_INDEX])
#: Training tracks: the pool minus the validation block (47 tracks).
TRAIN_TRACKS: tuple[str, ...] = tuple(
    track for track in POOL if track not in FOLD_TRACKS)

# --- Budget, seeds, early stop ---------------------------------------------
#: Fixed RNG seed for the training-seed draw (the campaign's own draw).
SEED_RNG_SEED: int = 1802
#: Upper bound for the draw: largest signed 32-bit integer.
SEED_UPPER_BOUND: int = 2**31 - 1
#: The campaign's whole seed draw, so the two cells are the campaign's first two.
SEED_DRAW: tuple[int, ...] = tuple(
    np.random.default_rng(SEED_RNG_SEED)
    .integers(0, SEED_UPPER_BOUND, size=5)
    .tolist())
#: The two seeds this front is measured on (the campaign's first two).
SEEDS: tuple[int, ...] = SEED_DRAW[:2]
#: PPO env-step ceiling per cell; early stop is the real stop.
STEPS: int = 15_000_000
#: In-loop eval cadence: ten evals across the 15M ceiling.
EVAL_EVERY: int = 1_500_000
#: Plateau stop on the in-loop clean-lap rate (the owner's standard rule).
EARLY_STOP: dict = {"metric": "clean_completion_rate", "patience": 3,
                    "min_steps": 3_000_000, "min_delta": 0.0}
#: Render eval figures: off, the campaign measured them as pure overhead.
CHARTS: bool = False
#: Checkpoint the keeper copies to ``model_best.pt``: the campaign's metric, so
#: a cell's kept checkpoint is comparable to the campaign's own. The exported
#: artefact is ``model.pt`` — the exact policy the recorded holdout measured.
BEST_METRIC: str = "mean_progress_m"

# --- Host sizing ------------------------------------------------------------
#: Parallel envs for a cell. 352 is the measured local camera ceiling (384 OOMs);
#: a 22 GB L4 runs 512 (measured L4-safe). Override per host with ``PPH_ENVS``.
NUM_ENVS: int = int(os.environ.get("PPH_ENVS", "352"))
#: Decision period of the car (ADR 0005); also the camera frame interval.
CONTROL_DT_S: float = 0.07
#: Look-ahead waypoints exposed to the classic vector (unused by this front).
LOOKAHEAD_K: int = 10
#: Render / stack geometry the frozen encoder was trained on.
RESOLUTION: tuple[int, int] = (160, 120)
FRAME_STACK: int = 4
CAMERA_FOV_DEG: float = 52.0
CAMERA_TILT_DEG: float = 12.3
#: The CV/HPO objective (same quantity, same version as the campaign).
OBJECTIVE: str = OBJECTIVE_VERSION

# --- The one shared randomised condition -----------------------------------
#: Catalogue knob that supplies the condition (`direction`).
DR_KNOB: str = "direction"
#: Per-episode CW/CCW flip probability: the catalogue's wide value.
DIRECTION_FLIP_P: float = BY_NAME[DR_KNOB].wide
#: Condition label recorded in the spec and in the run-dir variant.
DR_NAME: str = "simple_dr"
#: Keep the default spawn randomization (random waypoint + jitter).
RANDOM_START: bool = True

# --- Fixed architecture (never searched) -----------------------------------
#: Decision head: two 256-wide ReLU layers, the campaign's fixed MLP.
FIXED_MLP: dict = {"hidden": (256, 256), "activation": "relu"}
#: The frozen encoder checkpoint: the v1 (7-channel) PerceptionCNN, 12 input
#: channels (4 stacked frames). Shipped in-repo so a rented host needs no
#: extra transfer; override with ``PPH_CKPT`` to score a different encoder.
PERCEPTION_CKPT: str = os.environ.get("PPH_CKPT") or str(
    Path(_REPO_ROOT) / "experiments/perception_policy/artifacts"
    / "perception_jittered.pt")
#: Actor input width: 7 CNN channels + 22 onboard (a pure function of the 7
#: plus the clipped action history), matched against ``dr_onnx.policy_features``.
OBS_DIM: int = 29

# --- PPO: the campaign's best trial, frozen --------------------------------
#: PPO block of campaign trial `a8405a1f52c1` (best of its 20, 0.756 mean over
#: three seeds), identical for every cell of this front.
PPO_BEST: dict = {
    "lr": 2.489930946898371e-4,
    "entropy_coef": 4.6109949355929575e-3,
    "epochs": 6,
    "minibatches": 8,
    "clip": 0.21731100810039858,
    "horizon_s": 5.6136076611515335,
    "lam_horizon_s": 0.30997976331699006,
}

# --- Reward: the tuned speed_band winner -----------------------------------
#: The eight searched axes of the winning reward trial.
SPEED_BAND_WINNER: dict = {
    "w_prog": 0.51, "w_band": 0.44, "w_grip": 2.92, "w_off": 6.31,
    "w_lap": 6.76, "w_centre": 0.11, "v_lo": 1.50, "v_hi": 2.64, "v_cap": 2.84,
}
#: Preset constants the winner inherited: w_rate, a_max, v_ref, band_floor.
SPEED_BAND_FIXED: dict = {
    name: SPEED_BAND_DEFAULTS[name]
    for name in ("w_rate", "a_max", "v_ref", "band_floor")}
#: Every constant the `speed_band` preset requires (it has no hidden defaults).
BAND_REWARD_PARAMS: dict = {**SPEED_BAND_FIXED, **SPEED_BAND_WINNER}
#: The preset returns the reward verbatim when it is scaled, so scales stay empty.
BAND_REWARD_SCALES: dict = {}
#: Terminal penalty the env would add on top of the preset's own ``w_off``;
#: zeroed so an off-track exit is charged exactly once.
CRASH_PENALTY: float = 0.0

# --- Run roots --------------------------------------------------------------
#: Run root; the dashboard reads everything under it.
ROOT: str = os.environ.get(
    "PPH_ROOT", os.path.join(_REPO_ROOT, "runs", "perception_policy"))
#: Group recorded in every spec (the dashboard groups panels by it).
GROUP: str = "perception_policy"


def cells(seeds: tuple[int, ...] | None = None) -> list[tuple[int, str]]:
    """Return every ``(seed, host tag)`` cell in run order.

    Args:
        seeds: Seeds to run; None means :data:`SEEDS`.

    Returns:
        One cell per seed, tagged with the machine it is meant for.
    """
    order = SEEDS if seeds is None else seeds
    return [(seed, "local" if seed == SEEDS[0] else "l4")
            for seed in order]
