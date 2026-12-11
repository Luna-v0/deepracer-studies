"""Constants for the reward and speed-envelope HPO.

One import pins the fold, the seeds, the budget, the campaign-best PPO block and
the searched `speed_band` constants; every number that defines a run lives here.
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
#: Reward fn: the owner's trapezoid speed band, weighted inside the formula.
REWARD_FN: str = "speed_band"
#: Every constant the preset reads, with the owner's defaults. The eight
#: searched axes override the matching entries; the rest stay fixed.
REWARD_PARAMS: dict = dict(SPEED_BAND_DEFAULTS)
#: Terminal penalty the env's own termination path would add on top of the
#: preset's `w_off`; zeroed so an off-track exit is charged exactly once.
CRASH_PENALTY: float = 0.0
#: Minimum taper width (m/s) enforced when a sample puts `v_cap` at or below
#: `v_hi`. The searched ranges allow `v_hi == v_cap == 2.8`, which the preset
#: rejects (it needs `v_hi < v_cap`); the objective projects such a sample onto
#: `v_cap = v_hi + V_CAP_MIN_TAPER` and records the effective value.
V_CAP_MIN_TAPER: float = 0.1

# --- The campaign baseline (control A) -------------------------------------
#: Reward weights of the campaign's best trial: progress >> speed is exactly
#: the bang-bang driver this study is testing. Used only to LOCATE the
#: campaign's own runs for the per-track comparison (this study's reward has
#: no `reward_scales` at all).
BASELINE_SCALES: dict = {
    "progress": 7.089145208761378,
    "speed": 1.1231565259139888,
    "centered": 1.0965152554783004,
    "heading": 0.2488187774052395,
    "action_rate": 0.16095945183126245,
    "off_track": 2.3910634389820262,
}
#: Campaign target speed (m/s), for the record.
BASELINE_TARGET_SPEED: float = 1.6

# --- Searched axes: the band, the terms, the envelope ----------------------
#: The nine searched axes, all of them `reward_params` entries: the eight
#: weights/edges the owner opened up plus the three band edges. `w_rate`,
#: `a_max`, `v_ref` and `band_floor` stay fixed and are listed in
#: :data:`EXCLUDED_AXES`.
SPACE: dict = {
    "w_band": {"type": "float", "low": 0.25, "high": 2.0},
    "w_grip": {"type": "float", "low": 0.5, "high": 3.0},
    "w_off": {"type": "float", "low": 5.0, "high": 20.0},
    "w_lap": {"type": "float", "low": 5.0, "high": 20.0},
    "w_centre": {"type": "float", "low": 0.1, "high": 0.6},
    "w_prog": {"type": "float", "low": 0.5, "high": 2.0},
    "v_lo": {"type": "float", "low": 1.2, "high": 1.8},
    "v_hi": {"type": "float", "low": 2.2, "high": 2.8},
    "v_cap": {"type": "float", "low": 2.8, "high": 3.5},
}
#: Frozen base merged under every sampled trial: the campaign-best PPO plus the
#: preset's full parameter set (searched entries are overwritten per trial).
BASE_HP: dict = {**PPO_BEST, **REWARD_PARAMS}
#: Axes fixed on purpose; listed for the status print and the README.
EXCLUDED_AXES: tuple[str, ...] = (
    "architecture: mlp_width, mlp_depth, mlp_activation, cnn",
    "PPO: lr, entropy_coef, epochs, minibatches, clip, horizon_s, lam_horizon_s",
    "DR: direction, random_start, latency, noise, friction, mass, width",
    "reward: w_rate=0.05, a_max=9.81, v_ref=2.0, band_floor=0.3",
    "budget: steps, eval_every, num_envs",
)
#: Seeded point per worker, evaluated before TPE starts. Four deliberately
#: different corners of the space so the four chains do not open with the same
#: cell: the owner's design, a narrow/high-grip band, a wide/low-grip band and
#: a lap-hunting point.
SEEDED_BY_WORKER: tuple[dict, ...] = (
    {},
    {"v_lo": 1.6, "v_hi": 2.2, "v_cap": 2.8, "w_band": 1.0, "w_grip": 2.0,
     "w_prog": 1.5},
    {"v_lo": 1.2, "v_hi": 2.8, "v_cap": 3.5, "w_band": 0.25, "w_grip": 0.5},
    {"w_lap": 20.0, "w_off": 20.0, "w_centre": 0.6, "w_prog": 2.0,
     "w_band": 1.5, "v_lo": 1.5, "v_hi": 2.5, "v_cap": 3.2},
)
#: Optuna trials across the study: four seeded points + 16 TPE draws.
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
ROOT: str = os.environ.get(
    "RSH_ROOT", os.path.join(_REPO_ROOT, "runs", "reward_speed_hpo"))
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
