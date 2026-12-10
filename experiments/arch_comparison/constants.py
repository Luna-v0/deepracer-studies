"""Shared constants for the architecture-comparison notebooks.

Data only — no experiment logic; one import pins the shared condition, folds,
architectures and HPO space for every pipeline.
"""

# Tuning map: the owner may edit the track split (TEST_TRACKS/POOL), KFOLD_*,
# SEEDS, STEPS/EVAL_EVERY/EARLY_STOP, MLP_WIDTH/MLP_DEPTH/MLP_ACTIVATION,
# CAMERA_CNN, PERCEPTION_CNN, REWARD_SCALES/PPO_BEST, HPO_SPACE,
# DISTILL_HPO_SPACE and OPTUNA_N_TRIALS. The DR block (DR_KNOB, RANDOM_START)
# is the experiment's constant: change it only as a unit and identically for
# every pipeline, never per pipeline.

import math
import os
from pathlib import Path

import numpy as np
from deepracer_genesis.datasets import ORIGINAL_TRACKS, PRINTED_TRACKS
from deepracer_genesis.experiment import OBJECTIVE_VERSION as _LIB_OBJECTIVE
from deepracer_genesis.randomization.catalog import BY_NAME

#: Studies-repo root, resolved from this file (constants.py lives two levels down).
_REPO_ROOT: str = str(Path(__file__).resolve().parents[2])

# --- Budget, seeds, early stop ---------------------------------------------
#: Fixed RNG seed for the independent training-seed draw. The same five values
#: come out on every machine; no seed is typed by hand.
SEED_RNG_SEED: int = 1802
#: Number of independent training seeds the draw returns.
SEED_COUNT: int = 5
#: Upper bound for the seed draw: 2**31 - 1 is the largest signed 32-bit
#: integer, so every drawn seed fits torch/rsl's seed argument unchanged.
SEED_UPPER_BOUND: int = 2**31 - 1
#: Independent training seeds, derived once from SEED_RNG_SEED.
SEEDS: tuple[int, ...] = tuple(
    np.random.default_rng(SEED_RNG_SEED)
    .integers(0, SEED_UPPER_BOUND, size=SEED_COUNT)
    .tolist())
#: PPO env-step ceiling, IDENTICAL for every pipeline: the comparison is at
#: equal budget. Early stop is the real stop.
STEPS: int = 15_000_000
#: In-loop eval cadence: every 1.5M steps, ten evals across the 15M ceiling.
EVAL_EVERY: int = 1_500_000
#: Render eval figures (TensorBoard trajectories + the run's charts/ folder).
#: Output only: never training. A launch may flip it off to skip matplotlib.
CHARTS: bool = True
#: Graceful plateau stop on the study's own quantity, clean laps. Owner's
#: standard rule: three consecutive evals without beating the best prior value,
#: never before 3M env steps.
EARLY_STOP: dict = {"metric": "clean_completion_rate", "patience": 3,
                    "min_steps": 3_000_000, "min_delta": 0.0}
#: The CV/HPO objective. The definition and scoring live in the library;
#: pinned here so every spec records the objective it was built for, and never
#: searched as an axis.
OBJECTIVE_VERSION: str = _LIB_OBJECTIVE

# --- K-fold track split -----------------------------------------------------
#: Physical printed car tracks: excluded from the CV pool and never trained or
#: validated on; reserved out of the split and not read by this study.
TEST_TRACKS: tuple[str, ...] = tuple(PRINTED_TRACKS)
#: CV pool: the curated originals minus the printed car tracks. Every fold
#: trains on this pool minus its validation block and validates on the block.
POOL: tuple[str, ...] = tuple(
    track for track in ORIGINAL_TRACKS if track not in TEST_TRACKS)
#: Number of CV folds.
KFOLD_N_SPLITS: int = 5
#: Fixed KFold shuffle seed, shared by every pipeline, so the split (and thus
#: every fold's validation tracks) is byte-identical across the comparison.
KFOLD_SEED: int = 0

# --- The one shared randomised condition -----------------------------------
#: Catalogue knob that supplies the shared DR arm (the catalogue's `direction`).
DR_KNOB: str = "direction"
#: Per-episode CW/CCW flip probability: the catalogue's wide value (0.5 is a
#: 50/50 coin flip per episode). Derived, so it cannot drift from the catalogue.
DIRECTION_FLIP_P: float = BY_NAME[DR_KNOB].wide
#: Keep the default spawn randomization: a random waypoint plus lateral/yaw
#: jitter per episode. Env and policy stages default it on; passed explicitly
#: so every spec records it.
RANDOM_START: bool = True
#: Condition label, also the spec variant and the study name.
DR_NAME: str = "simple_dr"
#: DR axes deliberately left nominal. Not knobs to enable: the condition keeps
#: the rest of the DR surface off, so all four pipelines face the same simple
#: condition.
NOMINAL_DR: tuple[str, ...] = (
    "latency", "action noise", "steering asymmetry", "friction", "mass",
    "centre of mass", "track width", "camera geometry", "image", "background")

# --- Fixed architectures (NOT searched) ------------------------------------
#: Decision head shared by every pipeline: two 256-wide ReLU layers. The head
#: is identical across pipelines so the observation encoder is the only
#: architectural difference.
MLP_WIDTH: int = 256
MLP_DEPTH: int = 2
MLP_ACTIVATION: str = "relu"
FIXED_MLP: dict = {"hidden": (MLP_WIDTH,) * MLP_DEPTH,
                   "activation": MLP_ACTIVATION}
#: Architecture keys a search could tune. Deliberately absent from every HPO
#: space, so the architecture is fixed by this file alone.
ARCH_KEYS: tuple[str, ...] = ("mlp_width", "mlp_depth", "mlp_activation")
#: Camera trunk for e2e and the distillation student: the stock DR-ablation CNN
#: (16/32/64 channels, 8/4/3 kernels, 4/2/1 strides).
CAMERA_CNN: dict = {"channels": (16, 32, 64), "kernels": (8, 4, 3),
                    "strides": (4, 2, 1), "activation": "relu"}
#: Stacked camera frames; also sets the input channel count of both CNNs.
CAMERA_FRAME_STACK: int = 4
#: Frozen perception encoder: the stock supervised PerceptionCNN architecture
#: (4 convs, 128-wide head, 7 predicted channels at 120x160 input).
PERCEPTION_CNN: dict = {
    "in_channels": 3 * CAMERA_FRAME_STACK, "n_targets": 7,
    "input_hw": (120, 160),
    "channels": (32, 64, 64, 64), "kernels": (5, 3, 3, 3),
    "strides": (2, 2, 2, 2), "head": 128}
#: One fixed architecture per pipeline, visible here and recorded in the spec.
FIXED_ARCH: dict = {
    "feature": {"encoder": "none", "cnn": None, "mlp": FIXED_MLP},
    "e2e": {"encoder": "camera CNN", "cnn": CAMERA_CNN, "mlp": FIXED_MLP},
    "perception": {"encoder": "frozen PerceptionCNN",
                   "cnn": PERCEPTION_CNN, "mlp": FIXED_MLP},
    "distill": {"encoder": "camera CNN (student)", "cnn": CAMERA_CNN,
                "mlp": FIXED_MLP},
}

# --- Environment, reward, PPO base -----------------------------------------
#: Parallel envs, identical for every pipeline: budget is env steps, not wall
#: clock, so the step ceiling is the controlled quantity.
NUM_ENVS: int = 128
RESOLUTION: tuple[int, int] = (160, 120)
#: Car's measured vertical FOV and tilt (docs/reference/calibration.md).
CAMERA_FOV_DEG: float = 52.0
CAMERA_TILT_DEG: float = 12.3
#: Look-ahead waypoints exposed to the feature vector.
LOOKAHEAD_K: int = 10
#: Decision period of the car (ADR 0005); also the camera frame interval.
CONTROL_DT_S: float = 0.07
TARGET_SPEED: float = 1.6
#: Reward preset, identical for every pipeline. HPO may rescale the searched
#: terms; the preset itself is not an axis.
REWARD_SCALES: dict = {
    "progress": 10.0, "speed": 0.6, "centered": 1.0, "heading": 0.5,
    "steering": 0.3, "action_rate": 0.05, "off_track": 2.0, "steering_sq": 1.0}
#: Frozen PPO baseline (the round-1 HPO winner): trial 0 of every study and
#: the fixed config every trial starts from.
PPO_BEST: dict = {"lr": 1.5529021289627495e-4,
                  "entropy_coef": 3.68356162276608e-3, "epochs": 5,
                  "minibatches": 4}
#: Discount and GAE horizons kept in seconds from the 50 Hz reference
#: (ADR 0005): gamma = exp(-control_dt / horizon_s).
_DT_50HZ_S: float = 0.02
_GAMMA_50HZ: float = 0.995
_GAE_LAMBDA_50HZ: float = 0.95
HORIZON_S: float = -_DT_50HZ_S / math.log(_GAMMA_50HZ)        # ~3.99 s
LAM_HORIZON_S: float = -_DT_50HZ_S / math.log(_GAE_LAMBDA_50HZ)  # ~0.39 s
#: Frozen base merged under every sampled PPO trial. horizon_s/lam_horizon_s
#: are here because they are the searched discount axes (ADR 0005), not in the
#: library's default PPO axis set; clip is searched the same way. The searched
#: reward weights are base_hp entries too, so the library's baseline enqueue
#: (which only enqueues keys present in base_hp) is trial 0 exactly.
PPO_BASE_HP: dict = {
    **PPO_BEST, "clip": 0.2, "horizon_s": HORIZON_S,
    "lam_horizon_s": LAM_HORIZON_S,
    "reward_scale.progress": REWARD_SCALES["progress"],
    "reward_scale.speed": REWARD_SCALES["speed"],
    "reward_scale.centered": REWARD_SCALES["centered"],
    "reward_scale.heading": REWARD_SCALES["heading"],
    "reward_scale.action_rate": REWARD_SCALES["action_rate"],
    "reward_scale.off_track": REWARD_SCALES["off_track"],
}

# --- HPO space (PPO + reward axes only) ------------------------------------
#: The search space for the three PPO pipelines (feature, e2e, perception).
#: Architecture and DR never appear here; the library refuses budget keys,
#: objective/metric names and any axis the experiment does not consume.
HPO_SPACE: dict = {
    "lr": {"type": "float", "low": 5e-5, "high": 1e-3, "log": True},
    "entropy_coef": {"type": "float", "low": 1e-3, "high": 1e-2, "log": True},
    "epochs": {"type": "int", "low": 3, "high": 8},
    "minibatches": {"type": "int", "low": 2, "high": 8},
    "clip": {"type": "float", "low": 0.1, "high": 0.3},
    "horizon_s": {"type": "float", "low": 2.0, "high": 6.0},
    "lam_horizon_s": {"type": "float", "low": 0.2, "high": 1.0},
    "reward_scale.progress": {"type": "float", "low": 5.0, "high": 20.0},
    "reward_scale.speed": {"type": "float", "low": 0.1, "high": 2.0,
                           "log": True},
    "reward_scale.centered": {"type": "float", "low": 0.5, "high": 2.0},
    "reward_scale.heading": {"type": "float", "low": 0.1, "high": 1.0},
    "reward_scale.action_rate": {"type": "float", "low": 0.01, "high": 0.2,
                                 "log": True},
    "reward_scale.off_track": {"type": "float", "low": 1.0, "high": 5.0},
}
#: Axes the comparison fixes on purpose. Listed for the status print and the
#: README; none of these names appears in HPO_SPACE or DISTILL_HPO_SPACE.
EXCLUDED_AXES: tuple[str, ...] = (
    "architecture: mlp_width, mlp_depth, mlp_activation, cnn",
    "DR: direction, random_start, latency, noise, friction, mass, width",
    "budget: steps, eval_every",
    "objective: clean_completion_rate.v1",
)
#: Trials per study; the env var makes a smoke run possible without editing
#: this file (ARCH_HPO_TRIALS=2).
OPTUNA_N_TRIALS: int = int(os.environ.get("ARCH_HPO_TRIALS", "20"))
#: Seeds per fold in every trial: ALL SEEDS. The study's best trial IS the
#: model, so the search itself must carry seed variance: every trial is scored
#: on all SEEDS in every fold.
OPTUNA_TRIAL_SEEDS: tuple[int, ...] = SEEDS
#: Training cells per condition: trials x folds x seeds.
#: Default 20 x 5 x 5 = 500 cells per condition (2,000 across four pipelines),
#: each at the full STEPS ceiling; early stop may end a cell sooner.
CELLS_PER_CONDITION: int = OPTUNA_N_TRIALS * KFOLD_N_SPLITS * len(OPTUNA_TRIAL_SEEDS)

# --- Distillation pipeline --------------------------------------------------
#: Pre-registered teacher (safe_recipe stage 1, seed 4), a feature-policy PPO
#: checkpoint. Env override first, repo-relative second.
TEACHER_CKPT: str = os.environ.get("ARCH_TEACHER_CKPT") or str(
    Path(_REPO_ROOT)
    / "runs/safe_recipe_20261111/ckpt/stage1/safe_wide_s4/model_008978432.pt")
#: Student exploration std and the DAgger-only knobs, mirrored from the DR
#: ablation's distillation recipe.
INIT_STD: float = 0.3
DISTILL_LR: float = 3e-4
GRADIENT_LENGTH: int = 24
DISTILL_LOSS_TYPE: str = "mse"
#: Frozen distillation recipe (trial 0 and the base under every sample).
DISTILL_BASE_HP: dict = {"lr": DISTILL_LR, "epochs": 1, "init_std": INIT_STD,
                         "gradient_length": GRADIENT_LENGTH}
#: The distillation search space: the axes run_distill consumes. PPO-only axes
#: (entropy, minibatches, gamma) never reach distill_train_cfg and reward
#: weights are unused by distillation, so searching them would be a no-op.
DISTILL_HPO_SPACE: dict = {
    "lr": {"type": "float", "low": 5e-5, "high": 1e-3, "log": True},
    "epochs": {"type": "int", "low": 1, "high": 5},
    "init_std": {"type": "float", "low": 0.1, "high": 0.6},
    "gradient_length": (4, 6, 8, 12, 24),
}

# --- Perception encoder checkpoint -----------------------------------------
#: Frozen PerceptionCNN checkpoint the decoupled-perception pipeline reads.
#: Env override first, repo-relative second. The run needs the file; building
#: and planning the spec do not. It must read 12 channels (4 stacked frames)
#: and either record the 0.07 s frame interval or predate the field.
PERCEPTION_CKPT: str = os.environ.get("ARCH_PERCEPTION_CKPT") or str(
    Path(_REPO_ROOT) / "runs/cnn/perception_jittered.pt")

# --- Run roots and tracking -------------------------------------------------
PIPELINES: tuple[str, ...] = ("feature", "e2e", "perception", "distill")
ROOTS: dict = {
    "feature": "runs/arch_comparison/feature",
    "e2e": "runs/arch_comparison/e2e",
    "perception": "runs/arch_comparison/perception",
    "distill": "runs/arch_comparison/distill",
}
MLFLOW_EXPERIMENT: str = "arch_comparison"
#: SQLITE store under the shared run root, so a real run never drops an
#: mlflow.db into the notebook folder; point MLFLOW_TRACKING_URI at a server
#: to share.
_MLFLOW_STORE_DIR: str = os.path.join(_REPO_ROOT, "runs", MLFLOW_EXPERIMENT)
os.makedirs(_MLFLOW_STORE_DIR, exist_ok=True)
MLFLOW_TRACKING_URI: str = os.environ.get(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{os.path.join(_MLFLOW_STORE_DIR, 'mlflow.db')}")
