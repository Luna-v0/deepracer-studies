"""Shared constants for the dr_ablation_l1 architecture notebooks and arms.

Data only — no experiment logic — plus one tiny path guard (require_path)
for loud failures on a missing filesystem constant. The notebooks import the
K-fold/HPO engine and the knob catalogue from deepracer_genesis and keep
their own spec builder; this is the only file they share.
"""

import glob
import math
import os
from pathlib import Path

import numpy as np

from deepracer_genesis.experiment import OBJECTIVE_VERSION as _LIB_OBJECTIVE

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
#: PPO env-step ceiling for the level-1 ablation; early stop is the real stop.
ABLATION_STEPS: int = 9_000_000
#: In-loop eval cadence: ABLATION_STEPS // divisor.
EVAL_EVERY_DIVISOR: int = 6
#: Graceful plateau stop on the study's OWN quantity: clean laps. Three
#: consecutive periodic evals without beating the best prior value, and never
#: before 3M env steps (the owner's standard rule across experiments).
EARLY_STOP: dict = {"metric": "clean_completion_rate", "patience": 3,
                    "min_steps": 3_000_000, "min_delta": 0.0}
#: E19 clean-lap threshold: mean over SEEDS >= 0.70 on at least two tracks.
E19_THRESHOLD: float = 0.70

# --- K-fold track CV --------------------------------------------------------
KFOLD_N_SPLITS: int = 5
#: Fixed KFold shuffle seed so every front evaluates on the identical track split.
KFOLD_SEED: int = 0

# --- Optuna HPO -------------------------------------------------------------
#: Trials per condition's study; the env var makes the campaign budget
#: adjustable without editing this file (DR_HPO_TRIALS=4 for a smoke run).
OPTUNA_N_TRIALS: int = int(os.environ.get("DR_HPO_TRIALS", "20"))
#: Seeds per fold during the search. There is no refit stage, so the study's
#: best trial IS the model and the search itself must carry seed variance:
#: every trial is scored on all SEEDS in every fold.
OPTUNA_TRIAL_SEEDS: tuple[int, ...] = SEEDS

# --- Track roles ------------------------------------------------------------
#: Fixed sim-eval holdout tracks: reserved so refit reads them once after selection.
HOLDOUT_TRACKS: tuple[str, ...] = (
    "Bowtie_track", "New_York_Track", "thunder_hill_open", "arctic_open")
#: Physical printed car tracks (excluded from CV). The proposal names
#: reinvent_base and Oval; di_track is reserved as the oval twin.
PRINTED_TRACKS: tuple[str, ...] = (
    "reinvent_base", "Oval_track", "di_track")

# --- Architecture-specific DR sets -----------------------------------------
#: Source vocabulary of DR groups in proposal order.
GROUPS: tuple[str, ...] = (
    "camera_geometry", "image", "background", "actuators", "physics",
    "track_width")
#: Camera fronts (e2e, distill, frozen CNN): track_width is excluded because
#: the rendered map is fixed in the current generator.
GROUPS_CAMERA: tuple[str, ...] = (
    "camera_geometry", "image", "background", "actuators", "physics")
#: Policy-only (decoupled feature) architecture: actuation, dynamics and
#: track-width physics. An optional Gaussian input-noise knob on the feature
#: vector is wired alongside these groups, off by default for existing runs.
GROUPS_FEATURE: tuple[str, ...] = ("actuators", "physics", "track_width")
#: Default Gaussian std for the optional feature input-noise DR knob when enabled.
FEATURE_INPUT_NOISE_STD: float = 0.02
#: Default MLP architecture for vector-policy fronts (feature, frozen_cnn).
#: Width and activation can be overridden via hyper-parameter search.
MLP_WIDTH: int = 256
MLP_DEPTH: int = 2
MLP_ACTIVATION: str = "relu"
MLP_DEFAULT: dict = {
    "hidden": (MLP_WIDTH,) * MLP_DEPTH,
    "activation": MLP_ACTIVATION,
}
#: Neutral physics defaults used when pinning non-physics rand keys (e.g.
#: track_width) so DomainRandomizationPhysics does not silently enable physics DR.
NEUTRAL_PHYSICS_ARGS: dict = {
    "friction": (1.0, 1.0),
    "mass": 0.0,
    "com": 0.0,
    "gains": (1.0, 1.0),
    "armature": (0.0, 0.0),
}
#: Supervised perception: observation-side only; no actuation or dynamics.
GROUPS_PERCEPTION: tuple[str, ...] = (
    "camera_geometry", "image", "background")

# --- Run roots and tracking -------------------------------------------------
ROOTS: dict = {
    "e2e": "runs/dr_ablation_l1/e2e",
    "feature": "runs/dr_ablation_l1/feature",
    "distill": "runs/dr_ablation_l1/distill",
    "frozen_cnn": "runs/dr_ablation_l1/frozen_cnn",
    "perception": "runs/dr_ablation_l1/perception",
}
MLFLOW_EXPERIMENT: str = "dr_ablation_l1"
#: Default MLflow store is SQLITE (not a file store), placed under the shared
#: run root at the repo top so real runs never drop an mlflow.db into the
#: notebook folder; point MLFLOW_TRACKING_URI at a server to share.
_MLFLOW_STORE_DIR: str = os.path.join(_REPO_ROOT, "runs", "dr_ablation_l1")
os.makedirs(_MLFLOW_STORE_DIR, exist_ok=True)
MLFLOW_TRACKING_URI: str = os.environ.get(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{os.path.join(_MLFLOW_STORE_DIR, 'mlflow.db')}")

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
FROZEN_DIM: int = 128

# --- Supervised perception budget ------------------------------------------
#: Perception is supervised, not PPO: 9M env-step ceiling does not apply.
PERCEPTION_EPOCHS: int = 8
PERCEPTION_BATCH: int = 64

# --- Environment / reward / PPO --------------------------------------------
NUM_ENVS: int = 128
RESOLUTION: tuple[int, int] = (160, 120)
#: Car's measured vertical FOV and tilt.
CAMERA_FOV_DEG: float = 52.0
CAMERA_TILT_DEG: float = 12.3
CAMERA_FRAME_STACK: int = 4
#: Decision period of the car (ADR 0005), also the camera frame interval.
CONTROL_DT_S: float = 0.07
TARGET_SPEED: float = 1.6
REWARD_SCALES: dict = {
    "progress": 10.0, "speed": 0.6, "centered": 1.0, "heading": 0.5,
    "steering": 0.3, "action_rate": 0.05, "off_track": 2.0, "steering_sq": 1.0}
#: Frozen PPO baseline (final_d1, the round-1 HPO winner): the enqueued trial
#: 0 of an Optuna study and the frozen config every arm starts from.
PPO_BEST: dict = {"lr": 1.5529021289627495e-4,
                  "entropy_coef": 3.68356162276608e-3, "epochs": 5,
                  "minibatches": 4}
#: Discount and GAE horizons kept in seconds from the 50 Hz reference.
_DT_50HZ_S: float = 0.02
_GAMMA_50HZ: float = 0.995
_GAE_LAMBDA_50HZ: float = 0.95
HORIZON_S: float = -_DT_50HZ_S / math.log(_GAMMA_50HZ)        # ~3.99 s
LAM_HORIZON_S: float = -_DT_50HZ_S / math.log(_GAE_LAMBDA_50HZ)  # ~0.39 s

# --- Per-knob feature front (one HPO study per knob) ------------------------
#: Run-root / study-name leaf for this front.
FEATURE_ARCH: str = "feature"
#: Every search cell trains to this ceiling; EARLY_STOP is the real stop.
FEATURE_STEPS: int = 15_000_000
#: In-loop eval cadence: ten evals across the 15M ceiling, so the plateau rule
#: (three quiet evals after the 3M floor) can still fire before the end.
FEATURE_EVAL_EVERY: int = 1_500_000
#: The study objective (mean clean-lap completion rate, versioned). The
#: definition and the scoring live in the library; pinned here so every spec
#: records the objective it was built for, and never searched as an axis.
OBJECTIVE_VERSION: str = _LIB_OBJECTIVE
#: Trial-0 baseline: the PPO best plus the MLP defaults, all admitted by the
#: spaces below so Optuna can enqueue this exact config first.
FEATURE_BASE_HP: dict = {
    **PPO_BEST,
    "mlp_width": MLP_WIDTH,
    "mlp_depth": MLP_DEPTH,
    "mlp_activation": MLP_ACTIVATION,
}
#: Architecture axes the builder strips from the PPO kwargs and feeds to the
#: MLP instead; every one is searched, nothing about the MLP is fixed.
FEATURE_ARCH_KEYS: tuple[str, ...] = (
    "mlp_width", "mlp_depth", "mlp_activation")
#: One HPO space for every knob: PPO hyper-parameters, MLP width/depth and
#: activation, and the reward-shaping weights. The ``reward_scale.<term>``
#: axes are searched like any other and are split out of the trainer kwargs by
#: the library's split_hp; the objective can never appear here (HPOSearch
#: refuses an objective/metric key outright).
FEATURE_HP_SPACE: dict = {
    "lr": {"type": "float", "low": 5e-5, "high": 1e-3, "log": True},
    "entropy_coef": {"type": "float", "low": 1e-3, "high": 1e-2, "log": True},
    "epochs": {"type": "int", "low": 3, "high": 8},
    "minibatches": {"type": "int", "low": 2, "high": 8},
    "mlp_width": (64, 128, 256, 512),
    "mlp_depth": {"type": "int", "low": 1, "high": 3},
    "mlp_activation": ("relu", "elu", "tanh"),
    # reward shaping weights (the built-in terms, scaled by REWARD_SCALES)
    "reward_scale.progress": {"type": "float", "low": 5.0, "high": 20.0},
    "reward_scale.speed": {"type": "float", "low": 0.1, "high": 2.0, "log": True},
    "reward_scale.action_rate": {"type": "float", "low": 0.01, "high": 0.2,
                                 "log": True},
    "reward_scale.off_track": {"type": "float", "low": 1.0, "high": 5.0},
}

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
#: override first (DR_BACKGROUND_BANK), repo-relative ``data/bg20k`` second.
#: The bank is downloaded, never committed; export the env var to point at
#: your copy, or at the real train split once it lands.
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

# --- Per-knob values for the feature front's one-knob conditions -----------
# The widened value, the spec target and the prerequisites of every knob now
# live on the catalogue entries themselves (Knob.wide / .target / .requires);
# each notebook's grid loop turns the eligible ones into arms with arm_for().
# Nothing about a knob's arm is duplicated here.

# --- Offline-distillation three-arm front ------------------------------------
#: Absolute so the notebook resolves its own artifacts from any working
#: directory (it may be exported and run as a script). Run dirs land under
#: ROOT/<group>/<variant>-<seed>-<id>, i.e. runs/dr_ablation_l1/distill_offline.
DISTILL_OFFLINE_ROOT: str = os.path.join(_REPO_ROOT, "runs")
DISTILL_OFFLINE_GROUP: str = f"{MLFLOW_EXPERIMENT}/distill_offline"
#: This front's own folder: group the specs record, plus its checkpoints.
DISTILL_OFFLINE_DIR: str = os.path.join(DISTILL_OFFLINE_ROOT, DISTILL_OFFLINE_GROUP)
#: Base for the collected (frame, teacher action) dataset; the notebook appends
#: the collection shape and seed so a config change cannot overwrite a run.
DISTILL_OFFLINE_DATA: str = os.path.join(DISTILL_OFFLINE_DIR, "data")
#: Teacher precedence: the env override, then a checkpoint under the DR
#: ablation feature runs, then the pre-registered safe_recipe teacher a fresh
#: clone can fetch (the feature front has not produced runs yet). Two patterns
#: because the CV notebooks resolve their relative ROOT under either the repo
#: root or their own folder, depending on where they were launched.
DISTILL_OFFLINE_TEACHER_ENV: str = "DR_TEACHER_CKPT"
DISTILL_OFFLINE_TEACHER_GLOB: tuple[str, ...] = (
    os.path.join(_REPO_ROOT, ROOTS["feature"], "**", "model*.pt"),
    os.path.join(str(Path(__file__).resolve().parent),
                 ROOTS["feature"], "**", "model*.pt"),
)
DISTILL_OFFLINE_TEACHER_FALLBACK: str = TEACHER_CKPT
#: Sim track the teacher is rolled out on and every arm is evaluated on.
DISTILL_OFFLINE_TRACKS: tuple[str, ...] = ("reinvent_base",)
#: Teacher rollout: control steps per env x parallel envs = recorded frames.
DISTILL_COLLECT_ENVS: int = 24
DISTILL_COLLECT_STEPS: int = 256
DISTILL_COLLECT_SEED: int = 0
#: Held-out slice of the collected frames: whole episodes of every Nth env.
DISTILL_HOLDOUT_ENV_EVERY: int = 5
#: Offline behaviour cloning: supervised passes and frames per gradient step.
DISTILL_OFFLINE_EPOCHS: int = 2
DISTILL_OFFLINE_BATCH: int = 64
#: Rollout steps per env per DAgger iteration (rsl-rl's on-policy horizon).
DISTILL_HORIZON: int = 24
#: Fixed distillation recipe: the DAgger knobs the library runner consumes.
DISTILL_HP: dict = {
    "lr": DISTILL_LR,
    "init_std": INIT_STD,
    "epochs": 1,
    "gradient_length": GRADIENT_LENGTH,
}
#: DAgger camera-step budget, IDENTICAL for the offline+DAgger and DAgger-only
#: arms; 320 iters x 128 envs x 24 steps = 983,040. A longer DAgger-only run
#: would win for the wrong reason, so this constant is the controlled variable.
DISTILL_DAGGER_STEPS: int = 983_040
#: Fallback guard: a student action is executed while every channel is within
#: this distance of the teacher's (normalized action units); beyond it the
#: teacher drives. The trust rate is measured under exactly this rule.
DISTILL_FALLBACK_DEV: float = 0.25
#: Closed-loop evaluation: parallel envs and the seed every pass rebuilds with.
DISTILL_EVAL_ENVS: int = 32
DISTILL_EVAL_SEED: int = 1234
