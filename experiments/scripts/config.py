"""Single source of truth for the constants shared by the dr_* notebooks.

Constants only — no experiment code. Each dr_* notebook is otherwise
self-contained: it inlines its own condition matrix, run loop, aggregation,
decision rules and plots, and imports nothing shared except this file (plus
the deepracer_genesis library and the standard stack). Budget, seeds, tracks,
env/reward/PPO knobs, the car-calibrated DR group values and the K-fold split
parameters all live here so a change propagates to every front at once.
"""

import math
import os
from pathlib import Path

from deepracer_genesis.datasets import ORIGINAL_TRACKS, PRINTED_TRACKS

#: Repo root, resolved from this file (config.py lives two levels down),
#: never from the cwd.
_REPO_ROOT: Path = Path(__file__).resolve().parents[2]


def require_path(value: str | os.PathLike[str], what: str) -> Path:
    """Resolve a configured filesystem path, failing loudly when it is absent.

    Args:
        value: The path to check (env override or repo-relative default).
        what: What the path is, naming its env var, e.g.
            ``"distill teacher checkpoint (env: DR_TEACHER_CKPT)"``.

    Returns:
        ``Path(value)``, so callers can chain.

    Raises:
        FileNotFoundError: If the path does not exist; the message repeats
            ``what`` (with its env var) and the offending path.
    """
    path = Path(value)
    if not path.exists():
        raise FileNotFoundError(f"{what} does not exist: {path}")
    return path

# --- Budget, seeds and decision thresholds ---------------------------------
#: The proposal's five seeds (proposal.typ, conditions x 5 seeds).
SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
#: First-round ablation budget ceiling (env-steps), uniform across PPO fronts
#: (Luna 2026-11-23): each cell trains up to 9M but early-stops on plateau.
ABLATION_STEPS: int = 9_000_000
#: Periodic-eval cadence divisor: EVAL_EVERY = ABLATION_STEPS // EVAL_EVERY_DIVISOR.
EVAL_EVERY_DIVISOR: int = 6
#: Graceful early-stop: stop after `patience` evals with no improvement >
#: min_delta on `metric`, never before `min_steps` frames.
EARLY_STOP: dict = {"metric": "completion_rate", "patience": 3,
                    "min_steps": 3_000_000, "min_delta": 0.0}
#: E19 clean-lap threshold: mean completion >= 0.70 over the five seeds.
E19_THRESHOLD: float = 0.70
#: RQ2: full DR within 10 percentage points of the best single group.
RQ2_MARGIN_PP: float = 10.0

# --- K-fold split parameters (sklearn KFold; single train/holdout for now) -
#: Number of folds for the train/test K-fold validation layer.
KFOLD_N_SPLITS: int = 5
#: Seed fixing sklearn KFold(shuffle=True)'s permutation (shuffle is required:
#: the curated track order is not a random draw).
KFOLD_SEED: int = 0
#: Fraction of the pool held out per fold, i.e. 1 / KFOLD_N_SPLITS. Kept
#: explicit because it is the genesis TrackDataset test_fraction the folds
#: parallel.
KFOLD_TEST_FRACTION: float = 0.2

# --- Optuna search budget (the HPO layer) ----------------------------------
#: Trials per Optuna study: TPE sampler + Hyperband pruner over the folds.
OPTUNA_N_TRIALS: int = 20
#: Seeds per fold during the search; the winning config is refit with SEEDS.
OPTUNA_TRIAL_SEEDS: tuple[int, ...] = (0,)

# --- DR groups --------------------------------------------------------------
#: The six DR groups of tab:dr-groups, in proposal order.
GROUPS: tuple[str, ...] = ("camera_geometry", "image", "background",
                           "actuators", "physics", "track_width")
#: Groups that can affect a feature-vector policy (no camera observations).
FEATURE_GROUPS: tuple[str, ...] = ("actuators", "physics", "track_width")

# --- Tracks -----------------------------------------------------------------
#: Printed car tracks reserved as TEST (proposal.typ :1828-1830): never used
#: for training or selection. Sourced from the genesis split module.
RESERVED_TEST_TRACKS: tuple[str, ...] = PRINTED_TRACKS
#: DR-round training pool: curated leak-free originals (62) minus reserved (3).
TRAIN_POOL: tuple[str, ...] = tuple(
    t for t in ORIGINAL_TRACKS if t not in RESERVED_TEST_TRACKS)
#: The car_timing base training set (7 tracks), kept for reference/fronts that
#: reproduce the proven recipe rather than the full pool.
BASE_TRAIN_TRACKS: tuple[str, ...] = (
    "reinvent_base", "Oval_track", "Mexico_track", "China_track",
    "reInvent2019_track", "2022_summit_speedway", "caecer_loop")
#: Post-training DR-stripped holdout eval tracks (the car_timing set).
HOLDOUT_TRACKS: tuple[str, ...] = (
    "Bowtie_track", "New_York_Track", "thunder_hill_open", "arctic_open")

# --- Environment / reward / PPO --------------------------------------------
NUM_ENVS: int = 128
RESOLUTION: tuple[int, int] = (160, 120)
#: DR-notebook camera render geometry (centre crop of the car's wider view).
CAMERA_FOV_DEG: float = 52.0
CAMERA_TILT_DEG: float = 12.3
CAMERA_FRAME_STACK: int = 4
#: Car timing placeholder until the Evo is measured (ADR 0005).
CONTROL_DT_S: float = 0.07
TARGET_SPEED: float = 1.6
REWARD_SCALES: dict = {
    "progress": 10.0, "speed": 0.6, "centered": 1.0, "heading": 0.5,
    "steering": 0.3, "action_rate": 0.05, "off_track": 2.0, "steering_sq": 1.0}
#: final_d1's PPO (round-1 HPO winner).
PPO_BEST: dict = {"lr": 1.5529021289627495e-4,
                  "entropy_coef": 3.68356162276608e-3, "epochs": 5,
                  "minibatches": 4}
_DT_50HZ_S: float = 0.02
_GAMMA_50HZ: float = 0.995
_GAE_LAMBDA_50HZ: float = 0.95
#: gamma = exp(-T / H): keep final_d1's horizons in seconds (ADR 0005).
HORIZON_S: float = -_DT_50HZ_S / math.log(_GAMMA_50HZ)        # ~3.99 s
LAM_HORIZON_S: float = -_DT_50HZ_S / math.log(_GAE_LAMBDA_50HZ)  # ~0.39 s

# --- Distilled-camera (DAgger) front ---------------------------------------
#: Pre-registered teacher (safe_recipe stage 1, seed 4: 99.8% no-halt). Env
#: override first (DR_TEACHER_CKPT), repo-relative second — the *.pt itself is
#: gitignored, so a fresh clone must fetch it or point the env var at it.
TEACHER_CKPT: str = os.environ.get("DR_TEACHER_CKPT") or str(
    _REPO_ROOT
    / "runs/safe_recipe_20261111/ckpt/stage1/safe_wide_s4/model_008978432.pt")
#: Student exploration std (the genuinely new DAgger knob).
INIT_STD: float = 0.3
DISTILL_LR: float = 3e-4
#: rsl-rl's default 15 does not divide genesis' 24 steps/iter.
GRADIENT_LENGTH: int = 24

# --- Background photo bank --------------------------------------------------
#: BG-20k leaf dir holding the jpgs (image_aug globs non-recursively). Env
#: override first (DR_BACKGROUND_BANK), repo-relative ``data/bg20k`` second.
#: The bank is downloaded, never committed (62 jpgs, testval split, on the
#: machine the studies were first run on) — export the env var to point at
#: your copy, or at the real train split once it lands.
BACKGROUND_BANK: str = os.environ.get("DR_BACKGROUND_BANK") or str(
    _REPO_ROOT / "data/bg20k")

# --- Car-calibrated DR group values (plain data) ---------------------------
#: One entry per group: ``camera`` (DomainRandomizationCamera kwargs), ``rand``
#: (DomainRandomizationPhysics kwargs), ``extra`` (appended stage params keyed
#: by stage kind) and ``needs_camera``. Values trace to
#: docs/reference/calibration.md where measured; the rest are (proposed)
#: pending the car session. The notebooks build genesis stages from this data.
DR_VALUES: dict = {
    # Measured: vFOV 43.6 +/- 1 deg centre-equivalent; render 52, crop 38-52.
    "camera_geometry": {
        "camera": {"camera_jitter": {"pitch_deg": 2.0, "pos_m": 0.01,
                                     "fov_deg": (38.0, 52.0)},
                   "camera_mount_height_m": (-0.03, -0.02)},
        "rand": {}, "extra": {}, "needs_camera": False},
    # brightness/hue/blur are the car_timing recipe values; rest (proposed).
    "image": {
        "camera": {"brightness": (0.7, 1.3), "contrast": (0.8, 1.2),
                   "saturation": (0.8, 1.2), "hue": 0.05, "blur": 0.3,
                   "noise": 0.02, "gamma": (0.85, 1.15), "white_balance": 0.10,
                   "vignette": 0.15, "shot_noise": 0.02, "cutout": 0.05,
                   "frame_drop": 0.05, "latency_steps": 1},
        "rand": {}, "extra": {"track_appearance": {"strength": 0.6}},
        "needs_camera": False},
    # Route B post-render sky replacement (image_aug.py).
    "background": {
        "camera": {}, "rand": {},
        "extra": {"background": {"probability": 0.5}}, "needs_camera": True},
    # Measured: throttle scale 0.45, deadband 0.35, steering pull [1/1.7, 1.7];
    # trim 0.12 and latency 30-90 ms are placeholders until the Evo is measured.
    "actuators": {
        "camera": {}, "rand": {},
        "extra": {"actions": {
            "steer_noise": 0.05, "speed_noise": 0.05,
            "latency_ms": (30.0, 90.0), "latency_jitter_ms": 10.0,
            "decision_drop": 0.05,
            "steer_asym_ratio_range": (1.0 / 1.7, 1.7),
            "steer_asym_trim": 0.12, "steer_asym_symmetric_frac": 0.2,
            "throttle_scale": 0.45, "throttle_deadband": 0.35}},
        "needs_camera": False},
    "physics": {
        "camera": {},
        "rand": {"friction": (0.6, 1.4), "mass": 0.2, "com": 0.01,
                 "gains": (0.8, 1.2)},
        "extra": {}, "needs_camera": False},
    "track_width": {
        "camera": {}, "rand": {"track_width": (0.85, 1.15)},
        "extra": {}, "needs_camera": False},
}