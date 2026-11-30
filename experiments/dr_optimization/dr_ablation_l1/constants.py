"""Shared constants for the five dr_ablation_l1 architecture notebooks.

Data only — no experiment logic — plus one tiny path guard (require_path)
for loud failures on a missing filesystem constant. The notebooks inline
their own condition machinery, K-fold engine, spec builder and result
handling; this is the only file they share.
"""

import glob
import math
import os
from pathlib import Path

#: Repo root, resolved from this file (constants.py lives three levels down).
_REPO_ROOT: str = str(Path(__file__).resolve().parents[3])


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

# --- Budget, seeds, thresholds ---------------------------------------------
#: Five independent training seeds; the unit of replication for every PPO arm.
SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
#: PPO env-step ceiling for the level-1 ablation; early stop is the real stop.
ABLATION_STEPS: int = 9_000_000
#: In-loop eval cadence: ABLATION_STEPS // divisor (six evals at 9M).
EVAL_EVERY_DIVISOR: int = 6
#: Graceful plateau stop on the study's OWN quantity: clean laps. The periodic
#: in-loop eval reports clean_completion_rate (evaluator.aggregate_episodes),
#: the same metric the 'clean_completion' objective reads from the fold eval,
#: so early stop and selection cannot disagree. min_steps is 0 by design: a
#: stop needs patience + 1 evals, so the floor is structural — (patience + 1)
#: x eval_every = 4 x 1.5M = 6M steps — and any smaller value would be dead.
EARLY_STOP: dict = {"metric": "clean_completion_rate", "patience": 3,
                    "min_steps": 0, "min_delta": 0.0}
#: E19 clean-lap threshold: mean over five seeds >= 0.70 on at least two tracks.
E19_THRESHOLD: float = 0.70

# --- K-fold track CV --------------------------------------------------------
#: Folds over the CV pool; every track is validated exactly once.
KFOLD_N_SPLITS: int = 5
#: sklearn KFold random_state; shuffle=True fixes the fold assignment.
KFOLD_SEED: int = 0

# --- Optuna HPO (TUNE=True path only) ---------------------------------------
#: Trials per Optuna study (TPE + Hyperband over the K folds).
OPTUNA_N_TRIALS: int = 20
#: One seed per fold during the search; the winner is refit with all SEEDS.
OPTUNA_TRIAL_SEEDS: tuple[int, ...] = (0,)

# --- Track roles ------------------------------------------------------------
#: The four fixed sim-eval tracks. Never in the CV pool, never in a fold.
HOLDOUT_TRACKS: tuple[str, ...] = (
    "Bowtie_track", "New_York_Track", "thunder_hill_open", "arctic_open")
#: The three printed car tracks (also excluded from the CV pool). The proposal
#: names two (reinvent_base, Oval); the code reserves di_track as the oval twin.
PRINTED_TRACKS: tuple[str, ...] = (
    "reinvent_base", "Oval_track", "di_track")

# --- Architecture-specific DR sets -----------------------------------------
#: All six groups, in proposal order. Used only as the source vocabulary.
GROUPS: tuple[str, ...] = (
    "camera_geometry", "image", "background", "actuators", "physics",
    "track_width")
#: Camera-observation architectures (e2e, distill, frozen CNN): the five groups
#: that can reach the image path or the actuation. track_width is feature-only
#: in the current generator (the rendered map is fixed), so it is not listed.
GROUPS_CAMERA: tuple[str, ...] = (
    "camera_geometry", "image", "background", "actuators", "physics")
#: Policy-only (decoupled feature) architecture: no observation-side groups.
#: Actuation, dynamics and the track-width physics; a Gaussian on the feature
#: vector is the only observation-side candidate for a later layer.
GROUPS_FEATURE: tuple[str, ...] = ("actuators", "physics", "track_width")
#: Supervised perception: observation-side only; no actuation or dynamics.
GROUPS_PERCEPTION: tuple[str, ...] = (
    "camera_geometry", "image", "background")

# --- Run roots and tracking -------------------------------------------------
#: Per-architecture run roots (the run dir itself is spec.run_dir(root)).
ROOTS: dict = {
    "e2e": "runs/dr_ablation_l1/e2e",
    "feature": "runs/dr_ablation_l1/feature",
    "distill": "runs/dr_ablation_l1/distill",
    "frozen_cnn": "runs/dr_ablation_l1/frozen_cnn",
    "perception": "runs/dr_ablation_l1/perception",
}
#: MLflow experiment prefix; each notebook uses "<prefix>/<architecture>".
MLFLOW_EXPERIMENT: str = "dr_ablation_l1"
#: Default MLflow store is SQLITE (not a file store), placed under the shared
#: run root at the repo top so real runs never drop an mlflow.db into the
#: notebook folder; point MLFLOW_TRACKING_URI at a server to share.
_MLFLOW_STORE_DIR: str = os.path.join(_REPO_ROOT, "runs", "dr_ablation_l1")
os.makedirs(_MLFLOW_STORE_DIR, exist_ok=True)
MLFLOW_TRACKING_URI: str = os.environ.get(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{os.path.join(_MLFLOW_STORE_DIR, 'mlflow.db')}")
#: TensorBoard event roots; rsl_rl writes under the run dir it is given.
TENSORBOARD_ROOT: str = "runs/dr_ablation_l1"

# --- Frozen-CNN front (BLOCKED on the backend) --------------------------------
#: Encoder source for frozen_cnn: the e2e front's baseline ("none") winner.
#: e2e run dirs are <ROOTS["e2e"]>/<MLFLOW_EXPERIMENT>/e2e/none-<seed>-<id>,
#: so the checkpoint is resolved from this glob at import time; until a real
#: e2e baseline run exists, FROZEN_CKPT stays the unresolved pattern and the
#: front remains blocked either way (see frozen_cnn.ipynb).
FROZEN_CKPT_GLOB: str = (
    f"{ROOTS['e2e']}/{MLFLOW_EXPERIMENT}/e2e/none-*/model.pt")
_FROZEN_MATCHES: list = sorted(glob.glob(FROZEN_CKPT_GLOB))
FROZEN_CKPT: str = _FROZEN_MATCHES[-1] if _FROZEN_MATCHES else FROZEN_CKPT_GLOB
#: Encoded observation width of the frozen e2e CNN trunk.
FROZEN_DIM: int = 128

# --- Supervised perception budget ------------------------------------------
#: Perception is not PPO: 9M frames do not apply. Eight epochs over the corpus.
PERCEPTION_EPOCHS: int = 8
PERCEPTION_BATCH: int = 64

# --- Environment / reward / PPO --------------------------------------------
#: Parallel environments per cell (genesis vectorized env).
NUM_ENVS: int = 128
#: Camera render resolution of the policy, (width, height).
RESOLUTION: tuple[int, int] = (160, 120)
#: DR-notebook camera geometry: the car's measured vertical FOV and tilt.
CAMERA_FOV_DEG: float = 52.0
CAMERA_TILT_DEG: float = 12.3
#: Frames stacked into one observation.
CAMERA_FRAME_STACK: int = 4
#: Decision period of the car (ADR 0005), also the camera frame interval.
CONTROL_DT_S: float = 0.07
#: Target speed of the built-in shaping, m/s.
TARGET_SPEED: float = 1.6
#: Reward term scales of the deepracer reward.
REWARD_SCALES: dict = {
    "progress": 10.0, "speed": 0.6, "centered": 1.0, "heading": 0.5,
    "steering": 0.3, "action_rate": 0.05, "off_track": 2.0, "steering_sq": 1.0}
#: Frozen PPO baseline (final_d1, the round-1 HPO winner): the enqueued trial
#: 0 of an Optuna study and the config the refit reuses.
PPO_BEST: dict = {"lr": 1.5529021289627495e-4,
                  "entropy_coef": 3.68356162276608e-3, "epochs": 5,
                  "minibatches": 4}
#: Discount and GAE horizons kept in seconds from the 50 Hz reference.
_DT_50HZ_S: float = 0.02
_GAMMA_50HZ: float = 0.995
_GAE_LAMBDA_50HZ: float = 0.95
HORIZON_S: float = -_DT_50HZ_S / math.log(_GAMMA_50HZ)        # ~3.99 s
LAM_HORIZON_S: float = -_DT_50HZ_S / math.log(_GAE_LAMBDA_50HZ)  # ~0.39 s

# --- Distilled-camera (DAgger) front ---------------------------------------
#: Pre-registered teacher (safe_recipe stage 1, seed 4). Env override first
#: (DR_TEACHER_CKPT), repo-relative second — the *.pt itself is gitignored, so
#: a fresh clone must fetch it or point the env var at it.
TEACHER_CKPT: str = os.environ.get("DR_TEACHER_CKPT") or str(
    Path(_REPO_ROOT)
    / "runs/safe_recipe_20261111/ckpt/stage1/safe_wide_s4/model_008978432.pt")
#: Student exploration std, the DAgger-only knob.
INIT_STD: float = 0.3
DISTILL_LR: float = 3e-4
#: rsl-rl's default 15 does not divide genesis' 24 steps per iteration.
GRADIENT_LENGTH: int = 24

# --- Background photo bank --------------------------------------------------
#: BG-20k leaf dir holding the jpgs (image_aug globs non-recursively). Env
#: override first (DR_BACKGROUND_BANK), repo-relative ``data/bg20k`` second;
#: the original machine's downloaded bank lives at ``/mnt/hd/data/bg20k/testval``
#: — export the env var to retarget there, or once the real train split lands.
BACKGROUND_BANK: str = os.environ.get("DR_BACKGROUND_BANK") or str(
    Path(_REPO_ROOT) / "data/bg20k")

# --- Car-calibrated DR group values ----------------------------------------
#: One entry per group: ``camera`` (DomainRandomizationCamera kwargs), ``rand``
#: (DomainRandomizationPhysics kwargs), ``extra`` (stage params keyed by kind)
#: and ``needs_camera``. Measured values trace to docs/reference/calibration.md;
#: the rest are proposed pending the car session. ``experiments/scripts/config.py``
#: carries the same table for the dr_* notebooks and the package;
#: ``tests/test_dr_ablation_l1_notebooks.py`` pins the two against each other.
DR_VALUES: dict = {
    "camera_geometry": {
        "camera": {"camera_jitter": {"pitch_deg": 2.0, "pos_m": 0.01,
                                     "fov_deg": (38.0, 52.0)},
                   "camera_mount_height_m": (-0.03, -0.02)},
        "rand": {}, "extra": {}, "needs_camera": False},
    "image": {
        "camera": {"brightness": (0.7, 1.3), "contrast": (0.8, 1.2),
                   "saturation": (0.8, 1.2), "hue": 0.05, "blur": 0.3,
                   "noise": 0.02, "gamma": (0.85, 1.15), "white_balance": 0.10,
                   "vignette": 0.15, "shot_noise": 0.02, "cutout": 0.05,
                   "frame_drop": 0.05, "latency_steps": 1},
        "rand": {}, "extra": {"track_appearance": {"strength": 0.6}},
        "needs_camera": False},
    "background": {
        "camera": {}, "rand": {},
        "extra": {"background": {"probability": 0.5}}, "needs_camera": True},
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
