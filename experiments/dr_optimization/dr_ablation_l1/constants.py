"""Shared constants for the five dr_ablation_l1 architecture notebooks.

Data only — no experiment logic — plus one tiny path guard (require_path)
for loud failures on a missing filesystem constant. The notebooks import the
K-fold/HPO engine from deepracer_genesis.experiment and keep their own spec
builder and result handling; this is the only file they share.
"""

import glob
import math
import os
from pathlib import Path

import numpy as np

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
OPTUNA_N_TRIALS: int = 20
#: One seed per fold during the search; the winner is refit with all SEEDS.
OPTUNA_TRIAL_SEEDS: tuple[int, ...] = (0,)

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

# --- Per-knob feature front (one HPO study per knob) ------------------------
#: Run-root / study-name leaf for this front.
FEATURE_ARCH: str = "feature"
#: Both the search cells and the winner refit train to this ceiling; the
#: EARLY_STOP rule is the real stop.
FEATURE_STEPS: int = 35_000_000
#: In-loop eval cadence kept at 1.5M (the cadence the old 9M budget used), so
#: the plateau rule means the same thing at 35M; 3M floor -> first stop at 6M.
FEATURE_EVAL_EVERY: int = 1_500_000
#: Trial-0 / refit baseline: the PPO best plus the MLP defaults, all admitted
#: by the spaces below so Optuna can enqueue this exact config first.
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
#: One HPO space for every knob: PPO hyper-parameters plus MLP width, depth
#: and activation. The same study settings apply to every condition.
FEATURE_HP_SPACE: dict = {
    "lr": {"type": "float", "low": 5e-5, "high": 1e-3, "log": True},
    "entropy_coef": {"type": "float", "low": 1e-3, "high": 1e-2, "log": True},
    "epochs": {"type": "int", "low": 3, "high": 8},
    "minibatches": {"type": "int", "low": 2, "high": 8},
    "mlp_width": (64, 128, 256, 512),
    "mlp_depth": {"type": "int", "low": 1, "high": 3},
    "mlp_activation": ("relu", "elu", "tanh"),
}
#: Completed runs the measured wall-clock projection is formed from; the
#: report uses their observed steps/s and early-stop step, never a worst case.
PACE_SAMPLE: int = 5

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
#: Widened value per catalogue knob, keyed by ``Knob.name``. These are the
#: calibrated group values the earlier group-wide ablation used, split per
#: knob; every value is in the shape its spec field expects (a ``(lo, hi)``
#: range for dynamics, a scalar magnitude for the noise/trim knobs). A knob
#: added to the catalogue without an entry falls back to its catalogue Space
#: in the notebook, so it still becomes a condition automatically.
DR_KNOB_VALUES: dict = {
    "friction": (0.6, 1.4),
    "mass_shift": 0.2,
    "com_shift": 0.01,
    "steer_kp_scale": (0.8, 1.2),
    "wheel_kv_scale": (0.8, 1.2),
    "armature": (0.0, 0.01),
    "track_width_scale": (0.85, 1.15),
    "steer_noise": 0.05,
    "speed_noise": 0.05,
    "delay_steps": 3,
    "latency_ms": (30.0, 90.0),
    "latency_jitter_ms": 10.0,
    "decision_drop": 0.05,
    "steer_asym_ratio": (1.0 / 1.7, 1.7),
    "steer_asym_trim": 0.12,
    "steer_asym_symmetric_frac": 0.2,
    "throttle_scale": 0.45,
    "throttle_deadband": 0.35,
    "obs_noise": FEATURE_INPUT_NOISE_STD,
}
#: Catalogue knobs whose note declares a prerequisite, so they cannot act in a
#: one-knob arm (the library refuses to build them alone). Excluded from the
#: generated conditions with the reason carried into the status print.
DR_DEPENDENT_KNOBS: dict = {
    "throttle_deadband": "needs throttle_scale set",
    "steer_asym_symmetric_frac":
        "needs steer_asym_ratio or steer_asym_trim set",
}
