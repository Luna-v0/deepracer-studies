"""Preliminary HPO at the DeepRacer Evo's timing: feature and camera policies.

One PPO search space for both studies (same knobs, same ranges), live-std PPO.
"""

# Help and dry run: uv run --project ../deepracer-genesis --no-sync \
#     python -m experiments.scripts.hpo_prelim -h
# Detached launch (the line is saved as runs/hpo_prelim/launch.sh):
#     systemd-run --user --collect --unit=dr-hpo-prelim -p TimeoutStopSec=30 \
#         --working-directory=<studies root> --setenv=PATH=$PATH \
#         -p StandardOutput=append:<root>/runs/hpo_prelim/pipeline.log \
#         -p StandardError=append:<root>/runs/hpo_prelim/pipeline.log \
#         <uv> run --project ../deepracer-genesis --no-sync \
#         python -m experiments.scripts.hpo_prelim pipeline
# Stop everything (driver, the running trial, any eval): one command, clean:
#     systemctl --user stop dr-hpo-prelim.service
# Resume: bash runs/hpo_prelim/launch.sh. The studies continue from
# runs/hpo_prelim/study.db (a trial killed mid-run is failed by its stale heartbeat
# and retried once with the same parameters); finished retrains and evals are
# skipped. Progress: python -m experiments.scripts.hpo_prelim status; child
# output goes to runs/hpo_prelim/jobs/.
#
# What is fixed, per the car-timing variants (experiments/scripts/car_timing_retrain.py):
# 70 ms decisions + the ADR 0005 timing DR, the steering_sq reward, the 7 training
# tracks with random direction, physics DR, held-out tracks for the final eval,
# PPOLiveStd (init_std 0.6, std kept live in [0.1, 1.0], adaptive lr capped at
# 1e-3). Camera trials are variant car_timing_fs2_livestd (2 frames 70 ms apart,
# camera geometry DR) with only the PPO knobs and the env count drawn.
# What is searched: PPO_SPACE (both studies), plus the env count (both; ranges per
# modality, since a feature env costs ~0.2 MiB and a camera env ~40 MiB of VRAM)
# and, for features only, three MLP sizes.
# What the trials are scored by: S_HPO = mean over the held-out tracks of
# mean_speed_mps / (1 + c * halts/episodes), the proposal's Eq 3.1 with
# c = HALT_PENALTY_C (the rates and the mean speed per track from the stored
# per-episode counts; score, holdout_value). Blocks without a recorded speed
# score 0.0, so the objective applies to evals that record mean_speed_mps.

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import optuna
from deepracer_genesis.experiment import (
    Algo,
    AsymmetricCameraPolicy,
    CameraEnvironment,
    DomainRandomizationActions,
    DomainRandomizationCamera,
    DomainRandomizationPhysics,
    DomainRandomizationTrackAppearance,
    Evaluation,
    ExperimentSpec,
    FeatureEnvironment,
    RewardShaping,
    VectorPolicy,
    run,
)
from deepracer_genesis.randomization.spaces import Choice, FloatRange, IntRange

from experiments.scripts.car_timing_retrain import (
    CAMERA_TILT_DEG,
    CONTROL_DT_S,
    DECISION_DROP,
    FINAL_STEPS,
    FINAL_TAKEOFF_MIN,
    FOV_DEG,
    FOV_RANGE_DEG,
    HOLDOUT_TRACKS,
    HORIZON_S,
    LAM_HORIZON_S,
    LATENCY_JITTER_MS,
    LATENCY_MS,
    PITCH_JITTER_DEG,
    POS_JITTER_M,
    PPO_BEST,
    RESOLUTION,
    REWARD_SCALES,
    TARGET_SPEED,
    TRAIN_TRACKS,
    TakeoffFailed,
    reward_speed_target,
)
from experiments.scripts.live_std import INIT_STD, PPOLiveStd

STUDIES_ROOT = Path(__file__).resolve().parents[2]
GENESIS_ROOT = STUDIES_ROOT.parent / "deepracer-genesis"
ROOT = "runs/hpo_prelim"
STORAGE = f"sqlite:///{ROOT}/study.db"
UNIT = "dr-hpo-prelim.service"
#: Optional phone-notification hook (notify() degrades to log-only when the
#: script is missing). Env override first (DR_NOTIFY_SCRIPT), repo-relative
#: ``tools/notify.sh`` second; the original machine keeps its hook at
#: ``/mnt/hd/Repos/maintenance/_global/scripts/notify.sh`` — export the env
#: var to that path to keep notifications.
NOTIFY = Path(os.environ.get("DR_NOTIFY_SCRIPT")
              or STUDIES_ROOT / "tools" / "notify.sh")
#: car-timing eval battery checkout (feature_eval_phase() skips with a log
#: line when its run_all.py is missing). Env override first
#: (DR_FEATURE_EVAL_DIR); the default reproduces the original machine's
#: scratch copy under ``~/.cache`` (``/home/lunav0/.cache/...`` pre-portability).
FEATURE_EVAL_DIR = Path(
    os.environ.get("DR_FEATURE_EVAL_DIR")
    or Path.home() / ".cache/claude-agent-scratch/car-timing-eval/feature_hpo"
)

#: total GPU hours for both studies, the feature eval and every retrain
BUDGET_H = 30.0
FRAME_STACK = 2  # camera: 2 frames 70 ms apart (variant A / live-std)
LIVE_STD_DISTRIBUTION = {"std_range": (0.1, 1.0), "init_std": INIT_STD}

# ---------------------------------------------------------------------------
# The search space
#
# Ranges, from the earlier studies (deepracer-studies runs/*/study.db):
# - lr: the feature proof's 36 completed trials sat at 1.2-2.7e-4, the bottom of its
#   [1e-4, 1e-2]; the camera round-1 winner was 1.55e-4 in [3e-5, 6e-4]. PPOLiveStd
#   caps the adaptive lr at 1e-3, so draws above it would be silently clipped.
# - desired_kl: new. Under rsl-rl's adaptive schedule lr is only the starting point
#   (x1.5 per minibatch until the KL sits within [kl/2, 2 kl]); the KL target sets
#   the step size. Every earlier run used 0.01, the centre of this log range.
# - entropy_coef: proof winners 5.6-8.1e-3, camera winner 3.7e-3; the camera
#   rounds searched [3e-4, 1e-2] / [3e-4, 2e-2]. With the std kept live and capped
#   at 1.0, a large bonus can no longer blow the std up (the 0.01 runaway).
# - epochs [3, 8] and clip [0.1, 0.3]: examples/hpo.py; no edge pinning in the
#   proof study (winners 3-7 and 0.14-0.26).
# - minibatches: the proof winners pinned at 2, the smallest of {2, 4, 8}: 1 added.
# - horizon (rollout steps per env): never searched (24 everywhere); at 70 ms 24
#   decisions are 1.68 s of driving. Camera draws must fit in VRAM (memory model).
# - horizon_s / lam_horizon_s: gamma and GAE lambda as time horizons (ADR 0005),
#   independent of the 70 ms period. The proof pinned at gamma 0.98 (1.0 s at
#   50 Hz), the lowest choice; the camera preferred 0.995 (3.99 s). final_d1's
#   lambda 0.95 is 0.39 s; [0.2, 3] s spans lambda 0.71-0.98 at 70 ms.
PPO_SPACE = {
    "lr": FloatRange(5e-5, 1e-3, log=True),
    "desired_kl": FloatRange(3e-3, 3e-2, log=True),
    "entropy_coef": FloatRange(3e-4, 2e-2, log=True),
    "epochs": IntRange(3, 8),
    "clip": FloatRange(0.1, 0.3),
    "minibatches": Choice([1, 2, 4, 8]),
    "horizon": Choice([16, 24, 32, 48]),
    "horizon_s": FloatRange(0.5, 8.0, log=True),
    "lam_horizon_s": FloatRange(0.2, 3.0, log=True),
}
#: feature MLP sizes; "medium" is genesis's default feature MLP
FEATURE_MLPS = {"small": (128, 64), "medium": (256, 128, 64), "large": (512, 256, 128)}
#: per-modality knobs (not PPO): the env count spans 4x around each usual value
MODALITY_SPACE = {
    "feature": {
        "num_envs": Choice([1024, 2048, 4096]),
        "mlp": Choice(list(FEATURE_MLPS)),
    },
    "camera": {"num_envs": Choice([64, 128, 256])},
}
#: final_d1 / live-std's hand-set PPO, enqueued as trial 0 of both studies
BASELINE_PPO = {
    "lr": PPO_BEST["lr"],
    "desired_kl": 0.01,
    "entropy_coef": PPO_BEST["entropy_coef"],
    "epochs": PPO_BEST["epochs"],
    "clip": 0.2,
    "minibatches": PPO_BEST["minibatches"],
    "horizon": 24,
    "horizon_s": HORIZON_S,
    "lam_horizon_s": LAM_HORIZON_S,
}
BASELINE = {
    "feature": {**BASELINE_PPO, "num_envs": 2048, "mlp": "medium"},
    "camera": {**BASELINE_PPO, "num_envs": 128},
}

# ---------------------------------------------------------------------------
# VRAM model (measured offline, 4060 Ti): peak ~= a * x + b GiB with
# x = T * N * |o| * 4 B (the rollout buffer), within 14 %. It was fit at 4
# minibatches; fewer minibatches hold a larger slice of the batch's activations
# at once, so below 4 the non-storage part of the slope is scaled by 4 / mb
# (the 2026-09-25 sizing note) and never shrunk above 4.
STATE_DIM = 28  # ClassicFeatures with lookahead_k=10 (the critic's "state")
CAMERA_OBS_FLOATS = 3 * FRAME_STACK * RESOLUTION[0] * RESOLUTION[1] + STATE_DIM
MEM_SLOPE = 2.32
MEM_INTERCEPT_GIB = 2.17
MEM_FIT_MINIBATCHES = 4
#: the in-process held-out eval builds one 64-env camera sim per track on top of
#: the training sim: measured +1.78 GiB for the 4 tracks (N=256 calibration,
#: 7966 -> 9746 MiB); the model's probe never ran it
HOLDOUT_EXTRA_GIB = 2.0
VRAM_LIMIT_GIB = 14.0
#: free VRAM required on top of a job's predicted peak before it launches
VRAM_MARGIN_GIB = 1.0
FEATURE_PEAK_GIB = 2.5  # 2048 feature envs measured 1.26 GiB with the holdout


def rollout_gib(num_envs: int, horizon: int, obs_floats: int) -> float:
    """The memory model's x: rollout-buffer GiB ``T * N * |o| * 4``."""
    return horizon * num_envs * obs_floats * 4 / 2**30


def mem_slope(minibatches: int) -> float:
    """The model's slope at a minibatch count (never below the fitted 2.32)."""
    if minibatches >= MEM_FIT_MINIBATCHES:
        return MEM_SLOPE
    return 1.0 + (MEM_SLOPE - 1.0) * MEM_FIT_MINIBATCHES / minibatches


def predicted_peak_gib(
    num_envs: int, horizon: int, minibatches: int, obs_floats: int = CAMERA_OBS_FLOATS
) -> float:
    """Predicted process peak VRAM of a camera job (training + holdout), in GiB."""
    x = rollout_gib(num_envs, horizon, obs_floats)
    return mem_slope(minibatches) * x + MEM_INTERCEPT_GIB + HOLDOUT_EXTRA_GIB


def camera_fits(params: dict) -> bool:
    """Whether a camera draw's predicted peak is within :data:`VRAM_LIMIT_GIB`."""
    peak = predicted_peak_gib(
        params["num_envs"], params["horizon"], params["minibatches"]
    )
    return peak <= VRAM_LIMIT_GIB


# ---------------------------------------------------------------------------
# Study settings


@dataclass(frozen=True)
class StudyConfig:
    """One study's budget, pruning and retrain settings.

    Attributes:
        kind: ``"feature"`` or ``"camera"``.
        trials: Trials that train (VRAM-pruned draws are not counted).
        min_trials: Trials the budget gate lets through with SOFT_OVERRUN_H.
        eval_every: Env-steps between periodic evals.
        evals: Periodic evals in a full trial (Hyperband's max resource).
        startup_trials: TPE's random start-up trials.
        parked_floor_m: Mean progress below this at a periodic eval prunes a trial.
        parked_from_eval: First eval (1-based) the floor applies to.
        trial_h: Upper bound on one full trial's GPU hours (budget gate).
        final_steps: Env-steps of a retrain.
        final_evals: Periodic evals in a retrain.
        final_configs: Top configurations retrained (at most).
        final_seeds: Spec seeds of every retrain (trials train with seed 0).
        takeoff_guard: Stop a retrain whose first eval is below FINAL_TAKEOFF_MIN.
    """

    kind: str
    trials: int
    min_trials: int
    eval_every: int
    evals: int
    startup_trials: int
    parked_floor_m: float
    parked_from_eval: int
    trial_h: float
    final_steps: int
    final_evals: int
    final_configs: int
    final_seeds: tuple[int, ...]
    takeoff_guard: bool

    @property
    def study_name(self) -> str:
        return f"prelim_{self.kind}"

    @property
    def trial_steps(self) -> int:
        return self.eval_every * self.evals


STUDIES = {
    "feature": StudyConfig(
        kind="feature",
        trials=50,
        min_trials=40,
        eval_every=750_000,
        evals=6,
        startup_trials=10,
        parked_floor_m=2.0,
        parked_from_eval=2,
        trial_h=0.1,
        final_steps=9_000_000,
        final_evals=9,
        final_configs=3,
        final_seeds=(1, 2),
        takeoff_guard=False,
    ),
    "camera": StudyConfig(
        kind="camera",
        trials=16,
        min_trials=12,
        eval_every=1_100_000,
        evals=4,
        startup_trials=6,
        parked_floor_m=2.0,
        parked_from_eval=2,
        trial_h=1.0,
        final_steps=FINAL_STEPS,
        final_evals=8,
        final_configs=3,
        final_seeds=(1, 2),
        takeoff_guard=True,
    ),
}
#: retrains that must fit before any optional one (2 configs x 2 seeds)
REQUIRED_RETRAINS = 4
#: GPU hours past BUDGET_H a study may use to reach min_trials, and a required
#: retrain to run at all
SOFT_OVERRUN_H = 1.0
#: camera training steps/s by env count when a pick has no measurement (calibration
#: 2026-10-16, baseline PPO: 1.00 / 1.65 / 2.9 s per iteration). The PPO update is
#: ~57 % of an iteration at N=256, so epochs and minibatches move this a lot: a
#: pick's own median rsl-rl "Steps per second" (``train_sps``) is used when known
CAMERA_SPS_BY_ENVS = {64: 1540.0, 128: 1860.0, 256: 2120.0}
CAMERA_SPS_FALLBACK = 1860.0
#: a full-length camera retrain beyond its training steps: 8 periodic evals
#: (~35 s each at N=256), the holdout eval (~70 s), the build, plus margin
CAMERA_RETRAIN_OVERHEAD = 1.02
CAMERA_RETRAIN_FIXED_H = 0.25
#: S_HPO halt penalty c, proposal Eq 3.1: score_h = v_h / (1 + c * eta_h) with
#: v_h the held-out track's mean speed (m/s) and eta_h = halts/episodes. The
#: proposal fixes c = 10; sweep c in {1, 10, 100} for the sensitivity check
#: (the score takes c as an argument, and every on-disk eval records
#: mean_speed_mps, so the sweep runs without new training).
HALT_PENALTY_C = 10.0
FEATURE_EVAL_CONDS = ("a_native", "b_dt70", "d_dt70_lat50", "k_dt70_catalog")
FEATURE_EVAL_TRACKS = ("reinvent_base", "Oval_track", "Bowtie_track", "New_York_Track")
T026_RUN_DIR = str(
    STUDIES_ROOT / "experiments/runs/proof/proof_feature_hpo/t026-0-00fa5f4b3935"
)


def score(metrics: dict, c: float = HALT_PENALTY_C) -> float:
    """One held-out track's S_HPO, proposal Eq 3.1: speed over 1 + c * halt rate.

    Replaces the old completion-minus-penalties form, which saturated at the
    top and ignored how fast a finished lap was.

    Args:
        metrics: One eval's per-track metrics. ``mean_speed_mps`` is the
            stored mean speed (m/s); ``halts`` over ``episodes`` is the halt
            rate (episodes restart after a halt, flip, lap or the time limit,
            so ``episodes`` exceeds the parallel env count; it is the only
            valid denominator). A missing speed scores 0.0, and
            ``{"episodes": 0}`` has no halt rate: the speed alone.
        c: Halt penalty, proposal Eq 3.1 (default ``HALT_PENALTY_C``; pass
            1/10/100 for the sensitivity check).

    Returns:
        ``mean_speed_mps / (1 + c * halts/episodes)`` when ``episodes > 0``,
        else ``mean_speed_mps``.
    """
    speed = metrics.get("mean_speed_mps")
    speed = float(speed) if speed is not None else 0.0
    episodes = int(metrics.get("episodes", 0) or 0)
    if episodes <= 0:
        return speed
    halts = int(metrics.get("halts", 0) or 0)
    return speed / (1.0 + c * halts / episodes)


def holdout_value(holdout: dict, tracks: Sequence[str] = HOLDOUT_TRACKS) -> float:
    """The objective: mean per-track :func:`score` (S_HPO) over the held-out tracks.

    Args:
        holdout: ``EvalRecord.holdout`` (track -> metrics).
        tracks: Tracks that must all be present.

    Returns:
        The mean score.

    Raises:
        RuntimeError: A track is missing (the in-process holdout eval failed).
    """
    missing = [t for t in tracks if t not in holdout]
    if missing:
        raise RuntimeError(f"holdout eval missing tracks {missing}")
    return sum(score(holdout[t]) for t in tracks) / len(tracks)


# ---------------------------------------------------------------------------
# Specs


@dataclass(frozen=True)
class LiveStdVectorPolicy(VectorPolicy):
    """``VectorPolicy`` that also passes rsl-rl distribution overrides.

    Attributes:
        distribution: Merged into the actor's ``distribution_cfg``.
    """

    distribution: dict | None = None

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        spec = super().apply(spec)
        dist = dict(self.distribution) if self.distribution else None
        return replace(spec, policy=replace(spec.policy, distribution=dist))


def ppo_stage(params: dict) -> Algo:
    """PPOLiveStd with the drawn PPO knobs."""
    return Algo(cls=PPOLiveStd, **{name: params[name] for name in PPO_SPACE})


def action_dr() -> DomainRandomizationActions:
    """The car-timing variants' action and timing DR (ADR 0005 placeholders)."""
    return DomainRandomizationActions(
        steer_noise=0.02,
        speed_noise=0.05,
        latency_ms=LATENCY_MS,
        latency_jitter_ms=LATENCY_JITTER_MS,
        decision_drop=DECISION_DROP,
    )


def reward_stage() -> RewardShaping:
    """final_d1's reward with the steering_sq term (the car-timing variants')."""
    return RewardShaping(
        fn=reward_speed_target,
        scales=REWARD_SCALES,
        params={"target_speed": TARGET_SPEED},
    )


def hpo_spec(
    kind: str,
    params: dict,
    *,
    steps: int,
    eval_every: int,
    variant: str,
    group: str,
    seed: int = 0,
    backend: str = "gpu",
    tracks: Sequence[str] = TRAIN_TRACKS,
    holdout: Sequence[str] = HOLDOUT_TRACKS,
    charts: bool = False,
    telemetry_envs: int = 16,
) -> ExperimentSpec:
    """Build one validated feature or camera spec at the car's timing.

    Args:
        kind: ``"feature"`` or ``"camera"``.
        params: PPO_SPACE knobs plus the modality's (``num_envs``, feature ``mlp``).
        steps: Total env-steps.
        eval_every: Periodic-eval cadence in env-steps.
        variant: Run-dir variant name.
        group: Run-dir group.
        seed: Spec seed.
        backend: ``"gpu"`` or ``"cpu"`` (smoke only).
        tracks: Training tracks.
        holdout: Held-out tracks of the final nominal eval (empty: none).
        charts: Render the eval charts.
        telemetry_envs: Envs recorded in each periodic eval's telemetry.

    Returns:
        The frozen spec.
    """
    if kind == "feature":
        env = FeatureEnvironment(
            backend=backend,
            num_envs=params["num_envs"],
            tracks=tuple(tracks),
            random_direction=True,
            control_dt_s=CONTROL_DT_S,
        )
        stages = (
            env
            >> DomainRandomizationPhysics()
            >> LiveStdVectorPolicy(
                keys=("state",),
                mlp={"hidden": FEATURE_MLPS[params["mlp"]], "activation": "elu"},
                distribution=LIVE_STD_DISTRIBUTION,
            )
        )
    elif kind == "camera":
        # variant car_timing_fs2_livestd, stage for stage
        stages = (
            CameraEnvironment(
                render="madrona",
                backend=backend,
                resolution=RESOLUTION,
                fov=FOV_DEG,
                camera_tilt_deg=CAMERA_TILT_DEG,
                num_envs=params["num_envs"],
                tracks=tuple(tracks),
                frame_stack=FRAME_STACK,
                random_direction=True,
                control_dt_s=CONTROL_DT_S,
                frame_interval_s=CONTROL_DT_S,
                obs_routing=None,
            )
            >> DomainRandomizationTrackAppearance(strength=0.6)
            >> DomainRandomizationCamera(
                brightness=(0.7, 1.3),
                hue=0.05,
                blur=0.3,
                camera_jitter={
                    "pitch_deg": PITCH_JITTER_DEG,
                    "pos_m": POS_JITTER_M,
                    "fov_deg": FOV_RANGE_DEG,
                },
            )
            >> DomainRandomizationPhysics()
            >> AsymmetricCameraPolicy(
                actor_keys=("camera",),
                critic_keys=("camera", "state"),
                distribution=LIVE_STD_DISTRIBUTION,
            )
        )
    else:
        raise ValueError(f"unknown study kind {kind!r}")
    pipe = stages >> action_dr() >> reward_stage() >> ppo_stage(params)
    pipe = pipe >> Evaluation(
        real_tracks=tuple(holdout), charts=charts, telemetry_envs=telemetry_envs
    )
    return pipe.build(
        seed=seed,
        total_env_steps=steps,
        eval_every_steps=eval_every,
        group=group,
        variant=variant,
    )


# ---------------------------------------------------------------------------
# Optuna


def suggest(trial: optuna.Trial, kind: str) -> dict:
    """Draw the shared PPO knobs, then the modality's own.

    Args:
        trial: The Optuna trial.
        kind: ``"feature"`` or ``"camera"``.

    Returns:
        The drawn parameters (``mlp`` as its FEATURE_MLPS label).
    """
    params = {name: space.suggest(trial, name) for name, space in PPO_SPACE.items()}
    for name, space in MODALITY_SPACE[kind].items():
        params[name] = space.suggest(trial, name)
    return params


def make_pruner(cfg: StudyConfig) -> optuna.pruners.HyperbandPruner:
    """Hyperband over periodic evals: resource = eval index (1 .. cfg.evals)."""
    return optuna.pruners.HyperbandPruner(
        min_resource=1, max_resource=cfg.evals, reduction_factor=3
    )


def make_storage(heartbeat: bool) -> optuna.storages.RDBStorage:
    """The sqlite storage; children beat so a killed trial is failed and retried."""
    Path(ROOT).mkdir(parents=True, exist_ok=True)
    if not heartbeat:
        return optuna.storages.RDBStorage(STORAGE)
    return optuna.storages.RDBStorage(
        STORAGE,
        heartbeat_interval=60,
        grace_period=300,
        failed_trial_callback=optuna.storages.RetryFailedTrialCallback(max_retry=1),
    )


def load_study(kind: str, *, heartbeat: bool = False) -> optuna.Study:
    """Create or load a study; a new study gets the baseline enqueued as trial 0.

    The sampler seed is the trial count, so each child process (one trial each)
    draws a different start-up configuration.

    Args:
        kind: ``"feature"`` or ``"camera"``.
        heartbeat: Use the heartbeat storage (trial children only).

    Returns:
        The Optuna study.
    """
    cfg = STUDIES[kind]
    study = optuna.create_study(
        study_name=cfg.study_name,
        storage=make_storage(heartbeat),
        direction="maximize",
        pruner=make_pruner(cfg),
        load_if_exists=True,
    )
    if not study.trials and not study.user_attrs.get("baseline_enqueued"):
        study.set_user_attr("baseline_enqueued", True)
        study.set_user_attr("baseline", BASELINE[kind])
        study.enqueue_trial(BASELINE[kind])
    seed = (0 if kind == "feature" else 10_000) + len(study.trials)
    study.sampler = optuna.samplers.TPESampler(
        seed=seed, n_startup_trials=cfg.startup_trials, multivariate=True
    )
    return study


def stop(trial: optuna.Trial, outcome: str, reason: str) -> None:
    """Record why a trial stopped, then prune it.

    Args:
        trial: The Optuna trial.
        outcome: Tag: ``"parked"``, ``"hyperband"`` or ``"vram_predicted"``.
        reason: Human-readable detail.

    Raises:
        optuna.TrialPruned: Always.
    """
    trial.set_user_attr("outcome", outcome)
    trial.set_user_attr("reason", reason)
    raise optuna.TrialPruned(f"{outcome}: {reason}")


def _free_vram_mib() -> int | None:
    """Free MiB on GPU 0, or None without nvidia-smi."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return int(out.stdout.split()[0])


def wait_for_vram(
    need_mib: int, *, timeout_s: float = 6 * 3600, poll_s: float = 60
) -> tuple[int | None, float]:
    """Block until GPU 0 has ``need_mib`` free; never touches other processes.

    Args:
        need_mib: Free MiB required.
        timeout_s: Give up (raise) after this long.
        poll_s: Seconds between checks.

    Returns:
        The free MiB seen (None without nvidia-smi) and the seconds waited.

    Raises:
        RuntimeError: Still too little free VRAM after ``timeout_s``.
    """
    t0 = time.time()
    while True:
        free = _free_vram_mib()
        if free is None or free >= need_mib:
            return free, time.time() - t0
        if time.time() - t0 > timeout_s:
            raise RuntimeError(
                f"GPU 0: {free} MiB free < {need_mib} MiB for {timeout_s} s"
            )
        print(f"[hpo] waiting for VRAM: {free} MiB free < {need_mib} MiB", flush=True)
        time.sleep(poll_s)


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _git_diff_sha(repo: Path) -> str:
    out = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(repo), "diff", "HEAD"],
        capture_output=True,
        check=False,
    )
    return hashlib.sha256(out.stdout).hexdigest()[:12]


def provenance() -> dict:
    """Hashes of the code a job ran: this module, the two imported ones, both trees."""
    here = Path(__file__).resolve().parent
    return {
        "hpo_prelim": _file_sha(here / "hpo_prelim.py"),
        "car_timing_retrain": _file_sha(here / "car_timing_retrain.py"),
        "live_std": _file_sha(here / "live_std.py"),
        "studies_diff": _git_diff_sha(STUDIES_ROOT),
        "genesis_diff": _git_diff_sha(GENESIS_ROOT),
    }


def _ledger_write(entry: dict) -> None:
    path = Path(ROOT) / "ledger.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(entry) + "\n")


def ledger_hours(path: Path | None = None) -> float:
    """GPU hours spent so far (the sum of every job's ``gpu_s``)."""
    path = path or Path(ROOT) / "ledger.jsonl"
    if not path.exists():
        return 0.0
    total = 0.0
    for line in path.read_text().splitlines():
        if line.strip():
            total += float(json.loads(line).get("gpu_s", 0.0))
    return total / 3600.0


def _peak_sampler():
    from experiments.scripts.memory_probe import _ProcessPeakSampler

    return _ProcessPeakSampler(interval_s=2.0)


def objective(trial: optuna.Trial, kind: str) -> float:
    """Train one drawn configuration and score it on the held-out tracks.

    Args:
        trial: The Optuna trial.
        kind: ``"feature"`` or ``"camera"``.

    Returns:
        :func:`holdout_value` of the finished run.

    Raises:
        optuna.TrialPruned: A predicted OOM, a parked draw or a Hyperband cut.
    """
    cfg = STUDIES[kind]
    params = suggest(trial, kind)
    trial.set_user_attr("params", params)
    trial.set_user_attr("provenance", provenance())
    trial.set_user_attr("job", os.environ.get("DR_HPO_JOB", ""))
    if kind == "camera":
        x = rollout_gib(params["num_envs"], params["horizon"], CAMERA_OBS_FLOATS)
        peak = predicted_peak_gib(
            params["num_envs"], params["horizon"], params["minibatches"]
        )
        trial.set_user_attr("rollout_gib", round(x, 3))
        trial.set_user_attr("pred_peak_gib", round(peak, 3))
        if peak > VRAM_LIMIT_GIB:
            stop(
                trial,
                "vram_predicted",
                f"predicted peak {peak:.1f} GiB > {VRAM_LIMIT_GIB} GiB "
                f"(N={params['num_envs']}, T={params['horizon']}, "
                f"mb={params['minibatches']}); never launched",
            )
    else:
        peak = FEATURE_PEAK_GIB
    free, waited = wait_for_vram(int((peak + VRAM_MARGIN_GIB) * 1024))
    trial.set_user_attr("free_vram_mib_at_start", free)
    trial.set_user_attr("vram_wait_s", round(waited, 1))
    spec = hpo_spec(
        kind,
        params,
        steps=cfg.trial_steps,
        eval_every=cfg.eval_every,
        variant=f"t{trial.number:03d}",
        group=f"hpo_prelim_{kind}",
    )
    run_dir = spec.run_dir(ROOT)
    trial.set_user_attr("spec_id", spec.id())
    trial.set_user_attr("run_dir", run_dir)
    evals: list[dict] = []

    def on_eval(frames: int, metrics: dict) -> None:
        step = len(evals) + 1
        value = score(metrics)
        evals.append(
            {
                "step": step,
                "frames": frames,
                "wall_s": round(time.time() - t0, 1),
                "score": value,
                **{
                    k: metrics.get(k)
                    for k in (
                        "completion_rate",
                        "mean_progress_m",
                        "mean_return",
                        "offtrack_rate",
                        "lap_time_s",
                        "mean_speed_mps",
                        "episodes",
                        "halts",
                        "flips",
                    )
                },
            }
        )
        trial.set_user_attr("evals", evals)
        trial.report(value, step)
        progress = metrics.get("mean_progress_m", 0.0) or 0.0
        if step >= cfg.parked_from_eval and progress < cfg.parked_floor_m:
            stop(
                trial,
                "parked",
                f"{progress:.2f} m at eval {step} ({frames:,} steps), "
                f"floor {cfg.parked_floor_m} m",
            )
        if trial.should_prune():
            stop(trial, "hyperband", f"ranked below peers at eval {step} ({value:.4f})")

    t0 = time.time()
    sampler = _peak_sampler()
    try:
        with sampler:
            record = run(spec, root=ROOT, on_eval=on_eval)
    finally:
        wall = time.time() - t0
        trained = evals[-1]["frames"] if evals else 0
        trial.set_user_attr("wall_s", round(wall, 1))
        trial.set_user_attr("trained_frames", trained)
        trial.set_user_attr("proc_peak_mib", sampler.peak_bytes // 2**20)
        trial.set_user_attr("torch_peak_mib", _torch_peak_mib())
        trial.set_user_attr("train_sps", train_sps())
        _ledger_write(
            {
                "job": os.environ.get("DR_HPO_JOB", ""),
                "what": f"{kind} trial {trial.number}",
                "gpu_s": round(wall, 1),
                "end": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
    trial.set_user_attr("steps_per_s", record.train.get("steps_per_s"))
    trial.set_user_attr("final_train", _compact(record.metrics))
    trial.set_user_attr(
        "holdout", {t: _compact(m) for t, m in (record.holdout or {}).items()}
    )
    value = holdout_value(record.holdout or {})
    trial.set_user_attr("outcome", "completed")
    trial.set_user_attr("reason", "")
    return value


def train_sps(log_path: str | None = None) -> float | None:
    """Median rsl-rl "Steps per second" in this job's log (training only, no evals).

    Args:
        log_path: The log (default: ``$DR_HPO_LOG``, this child's own output).

    Returns:
        The median, or None without a log or iteration lines.
    """
    log_path = log_path or os.environ.get("DR_HPO_LOG")
    if not log_path or not Path(log_path).exists():
        return None
    sys.stdout.flush()
    values = [
        float(m.group(1))
        for m in re.finditer(
            r"Steps per second:\s*([0-9.]+)", Path(log_path).read_text()
        )
    ]
    return float(statistics.median(values)) if values else None


def _torch_peak_mib() -> int:
    try:
        import torch

        if torch.cuda.is_available():
            return int(torch.cuda.max_memory_allocated() // 2**20)
    except Exception:  # noqa: BLE001, S110 - bookkeeping only
        pass
    return 0


def _compact(metrics: dict) -> dict:
    keep = (
        "episodes",
        "completion_rate",
        "mean_progress_m",
        "mean_return",
        "offtrack_rate",
        "lap_time_s",
        "mean_speed_mps",
        "mean_laps",
        "halts",
        "flips",
    )
    return {k: metrics.get(k) for k in keep if k in metrics}


def run_one_trial(kind: str) -> int:
    """Child entry point: run exactly one trial of ``kind``'s study."""
    study = load_study(kind, heartbeat=True)
    study.optimize(lambda t: objective(t, kind), n_trials=1, catch=(RuntimeError,))
    return 0


# ---------------------------------------------------------------------------
# Ranking and retrains


def trial_counts(study: optuna.Study) -> dict:
    """Trials by outcome: trained (complete + pruned in training), vram, failed."""
    counts = {"complete": 0, "pruned_training": 0, "vram_predicted": 0, "failed": 0}
    states = optuna.trial.TrialState
    for t in study.trials:
        if t.state == states.COMPLETE:
            counts["complete"] += 1
        elif t.state == states.PRUNED:
            if t.user_attrs.get("outcome") == "vram_predicted":
                counts["vram_predicted"] += 1
            else:
                counts["pruned_training"] += 1
        elif t.state == states.FAIL:
            counts["failed"] += 1
    counts["trained"] = counts["complete"] + counts["pruned_training"]
    return counts


def ranked_trials(study: optuna.Study) -> list[dict]:
    """Every trial worth retraining, best first: complete by value, then pruned.

    Pruned trials (no held-out value) rank behind every complete one, by how far
    they got and then their last periodic score.

    Args:
        study: A study.

    Returns:
        ``[{"number", "params", "value", "source", "steps_per_s", "run_dir"}]``.
    """
    states = optuna.trial.TrialState
    done = [t for t in study.trials if t.state == states.COMPLETE]
    done.sort(key=lambda t: (-t.value, t.number))
    pruned = [
        t for t in study.trials if t.state == states.PRUNED and t.intermediate_values
    ]
    pruned.sort(
        key=lambda t: (
            -max(t.intermediate_values),
            -t.intermediate_values[max(t.intermediate_values)],
            t.number,
        )
    )
    out = []
    for source, trials in (("complete", done), ("pruned", pruned)):
        for t in trials:
            last = t.intermediate_values.get(max(t.intermediate_values or {0: 0}))
            out.append(
                {
                    "number": t.number,
                    "params": t.user_attrs["params"],
                    "value": t.value if source == "complete" else last,
                    "source": source,
                    "steps_per_s": _sps(t),
                    "train_sps": t.user_attrs.get("train_sps"),
                    "run_dir": t.user_attrs.get("run_dir"),
                }
            )
    return out


def _sps(trial) -> float | None:
    sps = trial.user_attrs.get("steps_per_s")
    if sps:
        return float(sps)
    frames, wall = (
        trial.user_attrs.get("trained_frames"),
        trial.user_attrs.get("wall_s"),
    )
    if frames and wall:
        return float(frames) / float(wall)
    return None


def picks_path(kind: str) -> Path:
    return Path(ROOT) / f"{kind}_final_configs.json"


def freeze_picks(kind: str) -> list[dict]:
    """The retrained configurations, chosen once and kept (a resume reuses them)."""
    path = picks_path(kind)
    if path.exists():
        return json.loads(path.read_text())
    cfg = STUDIES[kind]
    picks = ranked_trials(load_study(kind))[: cfg.final_configs]
    path.write_text(json.dumps(picks, indent=2))
    return picks


def retrain_name(kind: str, rank: int, number: int, seed: int) -> str:
    return f"{kind}_r{rank}_t{number:03d}_s{seed}"


def record_path(name: str) -> Path:
    return Path(ROOT) / "logs" / f"{name}.result.json"


def retrain_queue(kind: str, picks: list[dict]) -> list[tuple[int, int]]:
    """(rank, seed) in launch order: every config's first seed, then the second."""
    seeds = STUDIES[kind].final_seeds
    return [(rank, seed) for seed in seeds for rank in range(1, len(picks) + 1)]


def projected_retrain_h(kind: str, pick: dict) -> float:
    """Projected GPU hours of one retrain of ``pick``."""
    cfg = STUDIES[kind]
    if kind == "feature":
        return cfg.trial_h * cfg.final_steps / cfg.trial_steps
    sps = pick.get("train_sps")
    if not sps:
        envs = (pick.get("params") or {}).get("num_envs")
        sps = CAMERA_SPS_BY_ENVS.get(envs, CAMERA_SPS_FALLBACK)
    hours = cfg.final_steps / sps / 3600.0
    return hours * CAMERA_RETRAIN_OVERHEAD + CAMERA_RETRAIN_FIXED_H


def _snapshot(run_dir: str) -> None:
    """Copy this module, the two it imports and the provenance into the run dir."""
    out = Path(run_dir) / "_launch"
    out.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    for name in ("hpo_prelim.py", "car_timing_retrain.py", "live_std.py"):
        shutil.copy2(here / name, out / name)
    (out / "provenance.json").write_text(json.dumps(provenance(), indent=2))
    (out / "argv.json").write_text(json.dumps(sys.argv))


def run_retrain(kind: str, rank: int, seed: int) -> dict:
    """Child entry point: retrain the rank-th frozen pick at full length.

    Args:
        kind: ``"feature"`` or ``"camera"``.
        rank: 1-based rank in :func:`freeze_picks`.
        seed: Spec seed.

    Returns:
        The retrain record (also at ``logs/<name>.result.json``).
    """
    cfg = STUDIES[kind]
    pick = freeze_picks(kind)[rank - 1]
    name = retrain_name(kind, rank, pick["number"], seed)
    path = record_path(name)
    if path.exists():
        return json.loads(path.read_text())
    eval_every = cfg.final_steps // cfg.final_evals
    spec = hpo_spec(
        kind,
        pick["params"],
        steps=cfg.final_steps,
        eval_every=eval_every,
        variant=name,
        group=f"hpo_prelim_{kind}_final",
        seed=seed,
        charts=True,
        telemetry_envs=64,
    )
    run_dir = spec.run_dir(ROOT)
    if Path(run_dir).exists():  # a crashed earlier attempt
        Path(run_dir).rename(f"{run_dir}.crashed-{int(time.time())}")
    _snapshot(run_dir)
    peak = (
        predicted_peak_gib(
            pick["params"]["num_envs"],
            pick["params"]["horizon"],
            pick["params"]["minibatches"],
        )
        if kind == "camera"
        else FEATURE_PEAK_GIB
    )
    free, waited = wait_for_vram(int((peak + VRAM_MARGIN_GIB) * 1024))
    history: list[dict] = []

    def guard(frames: int, metrics: dict) -> None:
        history.append({"frames": frames, **_compact(metrics)})
        progress = metrics.get("mean_progress_m", 0.0) or 0.0
        if cfg.takeoff_guard and frames <= eval_every and progress < FINAL_TAKEOFF_MIN:
            raise TakeoffFailed(
                f"{name}: {progress:.2f} m at {frames:,} steps (< {FINAL_TAKEOFF_MIN} m)",
                frames,
                metrics,
            )

    base = {
        "name": name,
        "kind": kind,
        "rank": rank,
        "source_trial": pick["number"],
        "source_value": pick["value"],
        "source": pick["source"],
        "params": pick["params"],
        "seed": seed,
        "spec_id": spec.id(),
        "run_dir": run_dir,
        "free_vram_mib_at_start": free,
        "vram_wait_s": round(waited, 1),
        "pred_peak_gib": round(peak, 3),
        "provenance": provenance(),
    }
    print(f"[hpo] retrain {name}: {spec.id()} ({free} MiB free)", flush=True)
    t0 = time.time()
    sampler = _peak_sampler()
    try:
        with sampler:
            rec = run(spec, root=ROOT, on_eval=guard)
    except TakeoffFailed as err:
        record = {**base, "takeoff": False, "reason": str(err), "history": history}
    else:
        record = {
            **base,
            "takeoff": True,
            "metrics": _compact(rec.metrics),
            "history": rec.eval_history,
            "holdout": {t: _compact(m) for t, m in (rec.holdout or {}).items()},
            "holdout_value": holdout_value(rec.holdout or {}),
            "train": rec.train,
        }
    finally:
        wall = time.time() - t0
        _ledger_write(
            {
                "job": os.environ.get("DR_HPO_JOB", ""),
                "what": f"retrain {name}",
                "gpu_s": round(wall, 1),
                "end": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
    record["wall_h"] = round(wall / 3600.0, 3)
    record["proc_peak_mib"] = sampler.peak_bytes // 2**20
    record["train_sps"] = train_sps()
    record["torch_peak_mib"] = _torch_peak_mib()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1))
    return record


# ---------------------------------------------------------------------------
# The detached driver


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def notify(msg: str) -> None:
    """Phone notification; never fails the pipeline."""
    log(f"notify: {msg}")
    if not NOTIFY.exists():
        return
    try:
        subprocess.run(
            [str(NOTIFY), msg, "DeepRacer HPO", "racing_car"],
            capture_output=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        pass


def child(args: Sequence[str], what: str) -> int:
    """Run one GPU job as a fresh process, output to ``jobs/<when>_<job>.log``."""
    job = uuid.uuid4().hex[:8]
    jobs = Path(ROOT) / "jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    out = jobs / f"{time.strftime('%m%d-%H%M%S')}_{args[0]}_{args[1]}_{job}.log"
    env = {
        **os.environ,
        "DR_HPO_JOB": job,
        "DR_HPO_LOG": str(out.resolve()),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    env.setdefault("MADRONA_MWGPU_DEVICE_HEAP_SIZE", str(1 << 30))
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    log(f"start {what} (job {job}, log {out})")
    t0 = time.time()
    with out.open("w") as f:
        code = subprocess.run(
            [sys.executable, "-m", "experiments.scripts.hpo_prelim", *args],
            cwd=STUDIES_ROOT,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode
    wall = time.time() - t0
    ledger = Path(ROOT) / "ledger.jsonl"
    logged = ledger.exists() and f'"job": "{job}"' in ledger.read_text()
    if not logged:
        _ledger_write(
            {
                "job": job,
                "what": what,
                "gpu_s": round(wall, 1),
                "note": "no child entry",
            }
        )
    log(f"end {what} (job {job}): exit {code}, {wall / 60:.1f} min")
    return code


def camera_reserve_h(picks: list[dict] | None = None) -> float:
    """GPU hours the required camera retrains need (2 configs x 2 seeds)."""
    if picks:
        hours = [projected_retrain_h("camera", p) for p in picks[:2]]
        per = sum(hours) / len(hours)
    else:
        per = projected_retrain_h("camera", {})
    return per * REQUIRED_RETRAINS


def study_phase(kind: str, reserve_h: float) -> dict:
    """Run trials of one study until its target, the budget or repeated failures."""
    cfg = STUDIES[kind]
    fails_in_a_row = 0
    attempts = 0
    while True:
        study = load_study(kind)
        counts = trial_counts(study)
        if counts["trained"] >= cfg.trials:
            log(f"{kind} study: target reached {counts}")
            return counts
        if kind == "camera":
            reserve_h = camera_reserve_h(ranked_trials(study)) or reserve_h
        spent = ledger_hours()
        limit = BUDGET_H + (SOFT_OVERRUN_H if counts["trained"] < cfg.min_trials else 0)
        if spent + cfg.trial_h + reserve_h > limit:
            log(
                f"{kind} study: budget stop at {counts} "
                f"(spent {spent:.2f} h + trial {cfg.trial_h} h + reserve "
                f"{reserve_h:.1f} h > {limit} h)"
            )
            return {**counts, "budget_stop": True}
        if attempts >= 3 * cfg.trials:
            log(f"{kind} study: attempt cap {attempts} reached {counts}")
            return {**counts, "attempt_cap": True}
        attempts += 1
        code = child(
            ["trial", kind], f"{kind} trial (#{counts['trained'] + 1} to train)"
        )
        after = trial_counts(load_study(kind))
        # judged by the study, not the exit code (a teardown crash after a
        # recorded trial is harmless, and a resumed run fails its stale trial
        # before retrying it): a failure is a child that finished no trial
        finished = ("trained", "vram_predicted")
        progressed = sum(after[k] for k in finished) > sum(counts[k] for k in finished)
        failed = not progressed
        if code != 0:
            log(f"{kind} trial child exit {code} (progressed={progressed})")
        fails_in_a_row = fails_in_a_row + 1 if failed else 0
        if fails_in_a_row >= 3:
            notify(f"{kind} study STOPPED: 3 failed trials in a row ({after})")
            raise SystemExit(2)
        if kind == "camera" and after["trained"] in (1, 4, 8, 12):
            best = _best_line(load_study(kind))
            notify(f"camera study: {after['trained']} trials trained. {best}")


def _best_line(study: optuna.Study) -> str:
    ranked = ranked_trials(study)
    if not ranked:
        return "no scored trial yet"
    top = ranked[0]
    return f"best t{top['number']} ({top['source']}) {top['value']:.3f}"


def retrain_phase(kind: str) -> list[dict]:
    """Retrain the frozen picks, required ones first, each under the budget gate."""
    picks = freeze_picks(kind)
    done = []
    for i, (rank, seed) in enumerate(retrain_queue(kind, picks)):
        pick = picks[rank - 1]
        name = retrain_name(kind, rank, pick["number"], seed)
        if record_path(name).exists():
            done.append(json.loads(record_path(name).read_text()))
            continue
        need = projected_retrain_h(kind, pick)
        spent = ledger_hours()
        required = i < REQUIRED_RETRAINS
        limit = BUDGET_H + (SOFT_OVERRUN_H if required else 0)
        if spent + need > limit:
            log(f"skip {name}: spent {spent:.2f} h + {need:.2f} h > {limit} h")
            continue
        child(["retrain", kind, "--rank", str(rank), "--seed", str(seed)], name)
        if record_path(name).exists():
            rec = json.loads(record_path(name).read_text())
            done.append(rec)
            if kind == "camera":
                hv = rec.get("holdout_value")
                notify(
                    f"camera retrain {name} done: takeoff={rec.get('takeoff')}, "
                    f"holdout {hv if hv is None else round(hv, 3)}, "
                    f"{rec.get('wall_h')} h"
                )
    return done


def feature_eval_policies() -> dict:
    """The best 2 feature retrains (by held-out value, one per config) and t026."""
    recs = []
    for path in sorted((Path(ROOT) / "logs").glob("feature_r*_s*.result.json")):
        rec = json.loads(path.read_text())
        if rec.get("holdout_value") is not None:
            recs.append(rec)
    recs.sort(key=lambda r: -r["holdout_value"])
    chosen, ranks = [], set()
    for rec in recs:
        if rec["rank"] in ranks:
            continue
        ranks.add(rec["rank"])
        chosen.append(rec)
        if len(chosen) == 2:
            break
    policies = {
        f"feat_r{rec['rank']}_s{rec['seed']}": {
            "run_dir": str(STUDIES_ROOT / rec["run_dir"]),
            "ckpt": "model_best.pt",
        }
        for rec in chosen
    }
    policies["t026"] = {"run_dir": T026_RUN_DIR, "ckpt": "model.pt"}
    return policies


def feature_eval_phase() -> int:
    """Run the car-timing eval battery (scratch copy) on the best feature models."""
    done_flag = FEATURE_EVAL_DIR / "results" / "_done.json"
    if done_flag.exists():
        return 0
    runner = FEATURE_EVAL_DIR / "run_all.py"
    if not runner.exists():
        log(f"feature eval skipped: {runner} missing")
        return 1
    policies = feature_eval_policies()
    pol_file = FEATURE_EVAL_DIR / "policies.json"
    pol_file.write_text(json.dumps(policies, indent=2))
    job = uuid.uuid4().hex[:8]
    log(f"start feature eval (job {job}): {list(policies)}")
    t0 = time.time()
    code = subprocess.run(
        [
            sys.executable,
            str(runner),
            "--policy-file",
            str(pol_file),
            "--policies",
            ",".join(policies),
            "--conds",
            ",".join(FEATURE_EVAL_CONDS),
            "--tracks",
            ",".join(FEATURE_EVAL_TRACKS),
            "--slots",
            "1",
        ],
        cwd=FEATURE_EVAL_DIR,
        check=False,
    ).returncode
    wall = time.time() - t0
    _ledger_write({"job": job, "what": "feature eval", "gpu_s": round(wall, 1)})
    if code == 0:
        done_flag.write_text(json.dumps({"policies": policies, "wall_s": wall}))
    log(f"end feature eval: exit {code}, {wall / 60:.1f} min")
    return code


def pipeline() -> int:
    """Feature study, feature retrains and eval, camera study, camera retrains."""
    Path(ROOT).mkdir(parents=True, exist_ok=True)
    log(f"pipeline start, pid {os.getpid()}, spent {ledger_hours():.2f} h")
    notify(f"HPO prelim started on fantasy (stop: systemctl --user stop {UNIT})")
    reserve = camera_reserve_h()
    counts = study_phase("feature", reserve_h=reserve)
    notify(f"feature study done: {counts}. {_best_line(load_study('feature'))}")
    recs = retrain_phase("feature")
    best = max((r.get("holdout_value") or 0.0 for r in recs), default=0.0)
    notify(f"feature retrains done: {len(recs)} runs, best held-out {best:.3f}")
    code = feature_eval_phase()
    notify(f"feature eval {'done' if code == 0 else f'FAILED (exit {code})'}")
    counts = study_phase("camera", reserve_h=reserve)
    notify(f"camera study done: {counts}. {_best_line(load_study('camera'))}")
    recs = retrain_phase("camera")
    notify(
        f"HPO prelim finished: {len(recs)} camera retrains, "
        f"{ledger_hours():.1f} GPU h spent"
    )
    log("pipeline done")
    return 0


# ---------------------------------------------------------------------------
# Status, plots, CLI


def status() -> dict:
    """Trial counts, best trials and budget, as printed by ``status``."""
    out = {"spent_h": round(ledger_hours(), 2), "budget_h": BUDGET_H}
    for kind, cfg in STUDIES.items():
        try:
            study = optuna.load_study(study_name=cfg.study_name, storage=STORAGE)
        except KeyError:
            continue
        out[kind] = {
            "counts": trial_counts(study),
            "running": [
                t.number
                for t in study.trials
                if t.state == optuna.trial.TrialState.RUNNING
            ],
            "top": ranked_trials(study)[:5],
        }
    return out


def vram_table() -> list[dict]:
    """Every camera (N, T, mb) combination with its predicted peak."""
    rows = []
    for n in MODALITY_SPACE["camera"]["num_envs"].values:
        for t in PPO_SPACE["horizon"].values:
            for mb in PPO_SPACE["minibatches"].values:
                peak = predicted_peak_gib(n, t, mb)
                rows.append(
                    {
                        "num_envs": n,
                        "horizon": t,
                        "minibatches": mb,
                        "rollout_gib": round(rollout_gib(n, t, CAMERA_OBS_FLOATS), 2),
                        "pred_peak_gib": round(peak, 2),
                        "launch": peak <= VRAM_LIMIT_GIB,
                    }
                )
    return rows


def _exit_now(code: int) -> None:
    """Exit a GPU child without genesis/Madrona teardown (slow, can crash)."""
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv[1:]``).

    Returns:
        The process exit code.
    """
    parser = argparse.ArgumentParser(prog="python -m experiments.scripts.hpo_prelim")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("dry-run", help="build both baseline specs, print the VRAM table")
    p_trial = sub.add_parser("trial", help="run one trial (a pipeline child)")
    p_trial.add_argument("kind", choices=list(STUDIES))
    p_re = sub.add_parser("retrain", help="one full-length retrain (a pipeline child)")
    p_re.add_argument("kind", choices=list(STUDIES))
    p_re.add_argument("--rank", type=int, required=True)
    p_re.add_argument("--seed", type=int, required=True)
    sub.add_parser("pipeline", help="the detached driver (launch via systemd-run)")
    sub.add_parser("status", help="counts, best trials, GPU hours")
    args = parser.parse_args(argv)

    if args.cmd == "dry-run":
        for kind, cfg in STUDIES.items():
            spec = hpo_spec(
                kind,
                BASELINE[kind],
                steps=cfg.trial_steps,
                eval_every=cfg.eval_every,
                variant="t000",
                group=f"hpo_prelim_{kind}",
            )
            print(json.dumps({"kind": kind, "spec_id": spec.id()}))
        for row in vram_table():
            print(json.dumps(row))
        return 0
    if args.cmd == "trial":
        _exit_now(run_one_trial(args.kind))
    if args.cmd == "retrain":
        rec = run_retrain(args.kind, args.rank, args.seed)
        print(json.dumps({k: rec.get(k) for k in ("name", "takeoff", "wall_h")}))
        _exit_now(0)
    if args.cmd == "pipeline":
        return pipeline()
    if args.cmd == "status":
        print(json.dumps(status(), indent=1, default=str))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
