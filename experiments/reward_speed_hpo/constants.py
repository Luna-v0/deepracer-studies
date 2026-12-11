"""Constants for the reward and speed-envelope HPO.

One import pins the fold, the seeds, the budget, the campaign-best PPO block and
the searched reward/envelope axes; every number that defines a run lives here.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from deepracer_genesis.datasets import ORIGINAL_TRACKS, PRINTED_TRACKS
from deepracer_genesis.experiment import OBJECTIVE_VERSION, build_folds
from deepracer_genesis.physics.limits import MAX_SPEED, MIN_SPEED
from deepracer_genesis.randomization.catalog import BY_NAME

#: Studies-repo root, resolved from this file (constants.py lives two levels down).
_REPO_ROOT: str = str(Path(__file__).resolve().parents[2])

# --- Track split: one fold, printed tracks reserved ------------------------
#: Physical printed car tracks: reserved, never trained or validated on.
TEST_TRACKS: tuple[str, ...] = tuple(PRINTED_TRACKS)
#: CV pool: the curated originals minus the printed car tracks.
POOL: tuple[str, ...] = tuple(
    track for track in ORIGINAL_TRACKS if track not in TEST_TRACKS)
#: Folds of the canonical five-fold split the campaign used (same seed).
FOLDS: tuple[tuple[str, ...], ...] = build_folds(POOL, 5, 0)
#: The one fold this study trains and scores on (owner's single-fold call).
FOLD_INDEX: int = 0
#: Validation tracks: the study's objective is their mean clean completion.
FOLD_TRACKS: tuple[str, ...] = tuple(FOLDS[FOLD_INDEX])
#: Training tracks: the pool minus the validation block (47 tracks).
TRAIN_TRACKS: tuple[str, ...] = tuple(
    track for track in POOL if track not in FOLD_TRACKS)
#: Failing tracks the search must lift, reported individually.
FAILING_TRACKS: tuple[str, ...] = (
    "Canada_Training", "hamption_open", "FS_June2020", "New_York_Track",
    "caecer_loop")
#: Tracks that already score near-perfect; a search that wrecks them fails.
EASY_TRACKS: tuple[str, ...] = ("Singapore", "2022_may_open", "2022_may_pro")

# --- Budget, seeds, early stop ---------------------------------------------
#: Fixed RNG seed for the training-seed draw (the campaign's own draw).
SEED_RNG_SEED: int = 1802
#: Seeds the draw returns; two are used here, the campaign's first two.
SEED_COUNT: int = 5
#: Upper bound for the draw: largest signed 32-bit integer.
SEED_UPPER_BOUND: int = 2**31 - 1
#: All five campaign seeds, derived once so no seed is typed by hand.
SEEDS_ALL: tuple[int, ...] = tuple(
    np.random.default_rng(SEED_RNG_SEED)
    .integers(0, SEED_UPPER_BOUND, size=SEED_COUNT)
    .tolist())
#: Seeds per trial: the first two of the campaign's draw.
SEEDS: tuple[int, ...] = SEEDS_ALL[:2]
#: PPO env-step ceiling per cell; early stop is the real stop.
STEPS: int = 15_000_000
#: In-loop eval cadence: ten evals across the 15M ceiling.
EVAL_EVERY: int = 1_500_000
#: Plateau stop on the in-loop clean-lap rate (owner's standard rule).
EARLY_STOP: dict = {"metric": "clean_completion_rate", "patience": 3,
                    "min_steps": 3_000_000, "min_delta": 0.0}
#: Render eval figures; off because the campaign measured it as pure overhead.
CHARTS: bool = False
#: Parallel envs, identical to the campaign.
NUM_ENVS: int = 1024
#: Decision period and look-ahead of the car (ADR 0005).
CONTROL_DT_S: float = 0.07
LOOKAHEAD_K: int = 10
#: The CV/HPO objective: same quantity, same version as the campaign.
OBJECTIVE: str = OBJECTIVE_VERSION
#: Top of the physics speed range; the cap axis maps this value to "no cap".
MAX_SPEED: float = MAX_SPEED

# --- The one shared randomised condition ------------------------------------
#: Catalogue knob that supplies the condition (`direction`).
DR_KNOB: str = "direction"
#: Per-episode CW/CCW flip probability: the catalogue's wide value.
DIRECTION_FLIP_P: float = BY_NAME[DR_KNOB].wide
#: Condition label recorded as the spec variant and the study name.
DR_NAME: str = "simple_dr"
#: Keep the default spawn randomization (random waypoint + jitter).
RANDOM_START: bool = True

# --- Fixed architecture (never searched) ------------------------------------
#: Decision head: two 256-wide ReLU layers, the campaign's fixed MLP.
FIXED_MLP: dict = {"hidden": (256, 256), "activation": "relu"}

# --- PPO: the campaign's best trial, frozen --------------------------------
#: Campaign trial `a8405a1f52c1` (best of its 20 trials, 0.756 mean over three
#: seeds) — the PPO half of that config, held fixed for every trial here.
PPO_BEST: dict = {
    "lr": 2.489930946898371e-4,
    "entropy_coef": 4.6109949355929575e-3,
    "epochs": 6,
    "minibatches": 8,
    "clip": 0.21731100810039858,
    "horizon_s": 5.6136076611515335,
    "lam_horizon_s": 0.30997976331699006,
}
#: Reward preset shared by every run: the built-in shaping minus the searched
#: weights. `steering` / `steering_sq` stay fixed like the campaign's.
REWARD_SCALES: dict = {"steering": 0.3, "steering_sq": 1.0}
#: Reward fn: pulls the speed term toward `target_speed` instead of rewarding
#: speed linearly, so a target and a cap can shape the equilibrium.
REWARD_FN: str = "speed_target"

# --- The campaign baseline (control A) -------------------------------------
#: Reward weights of the campaign's best trial: progress >> speed is exactly
#: the bang-bang driver this study is testing.
BASELINE_SCALES: dict = {
    "progress": 7.089145208761378,
    "speed": 1.1231565259139888,
    "centered": 1.0965152554783004,
    "heading": 0.2488187774052395,
    "action_rate": 0.16095945183126245,
    "off_track": 2.3910634389820262,
}
#: Campaign target speed (m/s).
BASELINE_TARGET_SPEED: float = 1.6
#: Campaign top speed: the physics cap, i.e. no spec-level cap.
BASELINE_SPEED_CAP: float = MAX_SPEED
#: Speed cap of the owner's evaluation-side fix (`throttle_scale=0.60`):
#: 0.1 + 0.60 * (4.0 - 0.1) = 2.44 m/s. Used by controls B/C/D.
DIAGNOSTIC_CAP: float = MIN_SPEED + 0.60 * (MAX_SPEED - MIN_SPEED)

# --- Searched axes: reward weights + driving envelope ----------------------
#: The eight searched axes. `progress` and `speed` are ranged so their RATIO
#: can cross 1 (the prerequisite for a target-speed equilibrium); the campaign
#: searched 5-20 against 0.1-2.0, i.e. a ratio that never exceeded 0.4.
#: `speed_cap` is `EnvSpec.max_speed` — a spec constant, not a DR draw; 4.0 is
#: the physics default, mapped to None so control A reproduces the campaign.
#: The 2.2 m/s floor is physical: the 60 m tracks cannot complete a lap inside
#: the 30 s episode at a lower average speed.
SPACE: dict = {
    "reward_scale.progress": {"type": "float", "low": 0.5, "high": 20.0,
                              "log": True},
    "reward_scale.speed": {"type": "float", "low": 0.5, "high": 40.0,
                           "log": True},
    "reward_scale.centered": {"type": "float", "low": 0.2, "high": 3.0},
    "reward_scale.heading": {"type": "float", "low": 0.05, "high": 2.0,
                             "log": True},
    "reward_scale.action_rate": {"type": "float", "low": 0.01, "high": 0.5,
                                 "log": True},
    "reward_scale.off_track": {"type": "float", "low": 0.5, "high": 8.0},
    "target_speed": {"type": "float", "low": 1.4, "high": 3.0},
    "speed_cap": {"type": "float", "low": 2.2, "high": MAX_SPEED},
}
#: Frozen base merged under every sampled trial: the campaign-best PPO, the
#: baseline reward weights and the envelope defaults.
BASE_HP: dict = {
    **PPO_BEST,
    **{f"reward_scale.{k}": v for k, v in BASELINE_SCALES.items()},
    "target_speed": BASELINE_TARGET_SPEED,
    "speed_cap": BASELINE_SPEED_CAP,
}
#: Axes fixed on purpose; listed for the status print and the README.
EXCLUDED_AXES: tuple[str, ...] = (
    "architecture: mlp_width, mlp_depth, mlp_activation, cnn",
    "PPO: lr, entropy_coef, epochs, minibatches, clip, horizon_s, lam_horizon_s",
    "DR: direction, random_start, latency, noise, friction, mass, width",
    "budget: steps, eval_every, num_envs",
    "objective: clean_completion_rate.v1",
)
#: Seeded point per worker, evaluated before TPE starts. One worker each so the
#: three controls and one reward-only probe are all in the design:
#: A reproduces the campaign, B adds only the owner's cap, C adds a
#: speed-dominant reward on top of the cap, D goes further on the same idea
#: with no cap (the reward-only arm).
SEEDED_BY_WORKER: tuple[dict, ...] = (
    {},
    {"speed_cap": DIAGNOSTIC_CAP},
    {"reward_scale.progress": 3.0, "reward_scale.speed": 12.0,
     "reward_scale.centered": 1.1, "reward_scale.heading": 0.25,
     "reward_scale.action_rate": 0.16, "reward_scale.off_track": 2.4,
     "target_speed": 2.2, "speed_cap": DIAGNOSTIC_CAP},
    {"reward_scale.progress": 2.0, "reward_scale.speed": 20.0,
     "reward_scale.centered": 1.5, "reward_scale.heading": 0.5,
     "reward_scale.action_rate": 0.1, "reward_scale.off_track": 3.0,
     "target_speed": 1.8},
)
#: Optuna trials across the study: three controls + one probe + 16 TPE draws.
OPTUNA_N_TRIALS: int = int(os.environ.get("RSH_TRIALS", "20"))
#: Independent workers: one process, one root, one Optuna study each.
WORKERS: int = int(os.environ.get("RSH_WORKERS", "4"))
#: Trials each worker owns (20 / 4 = 5).
TRIALS_PER_WORKER: int = max(1, OPTUNA_N_TRIALS // WORKERS)
#: TPE seed; each worker adds WORKER_SEED_STRIDE * index so chains differ.
TPE_SEED: int = 7
WORKER_SEED_STRIDE: int = 1000
#: Random trials before TPE exploits: short chains need a small startup.
TPE_STARTUP_TRIALS: int = 3

# --- Run roots and tracking -------------------------------------------------
#: Run root; the dashboard reads everything under it.
ROOT: str = os.path.join(_REPO_ROOT, "runs", "reward_speed_hpo")
#: Worker roots: one Optuna SQLite store per worker, all under ROOT.
WORKER_ROOTS: tuple[str, ...] = tuple(
    os.path.join(ROOT, f"w{i}") for i in range(WORKERS))
#: Group label recorded in every spec (run dir = root/group/variant-seed-id).
GROUP: str = "reward_speed_hpo/feature"
#: MLflow experiment name.
MLFLOW_EXPERIMENT: str = "reward_speed_hpo"

# --- Control A record (campaign, for the report) ---------------------------
#: Campaign run root the baseline per-track table is read from (read-only).
#: `feature_keepdr` is the campaign re-evaluated under the study's own
#: condition (direction kept), i.e. the protocol this study scores with; its
#: best trial is the same reward config as the nominal `feature` campaign's.
CAMPAIGN_ROOT: str = os.path.join(
    _REPO_ROOT, "runs", "arch_comparison", "feature_keepdr")
#: Group label the campaign recorded (run dir = root/<group>/<variant>-seed-id).
CAMPAIGN_GROUP: str = "arch_comparison/feature"
