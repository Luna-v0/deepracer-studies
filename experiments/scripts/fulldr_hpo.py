"""Camera HPO under maxed-out domain randomization: can any PPO configuration learn?

Same search space, per-trial budget, pruning and held-out eval as hpo_prelim's camera study.
"""

# What is the same as the prelim camera study (experiments/scripts/hpo_prelim.py, 2026-10-16):
# the env (car_timing_fs2_livestd: 160x120, 90 deg render, 15 deg tilt, 2 frames 70 ms
# apart, 70 ms decisions, the 7 training tracks with random direction), the policy
# (AsymmetricCameraPolicy with genesis' default CNN 16/32/64, k 8/4/3, s 4/2/1, the
# live std), the reward (final_d1 + steering_sq), PPOLiveStd, PPO_SPACE + num_envs, the
# 14 GiB VRAM refusal, 4 evals x 1.1 M = 4.4 M steps per trial, Hyperband (eta 3 over
# the eval index) + the 2 m parked floor, TPE with 6 start-up trials, the live-std PPO
# enqueued as trial 0, seed 0, and the objective: mean over the 4 held-out tracks of
# completion + 5e-4 progress from genesis' nominal holdout eval (every DR slice stripped).
# What differs: the DR stages (ARMS below), constant_liar (trials run concurrently),
# a per-slot sampler seed, and the code: genesis HEAD a2c1d12, which has the 8 knobs
# the prelim's genesis lacked. Arm "control" reruns two prelim configs with the prelim
# DR on this code and hardware (all 16 prelim spec ids are unchanged under a2c1d12).
#
# CLI (python -m experiments.scripts.fulldr_hpo -h): spec | dry-run | trial ARM | bench ARM |
# pipeline | status | report. The Colab lane that runs it lives in
# runs/fulldr_hpo/colab_20261109/ (supervisor.py has the launch/stop/resume lines).

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import optuna
from deepracer_genesis.experiment import (
    AsymmetricCameraPolicy,
    CameraEnvironment,
    DomainRandomizationActions,
    DomainRandomizationCamera,
    DomainRandomizationPhysics,
    DomainRandomizationTrackAppearance,
    Evaluation,
    ExperimentSpec,
    run,
)
from deepracer_genesis.randomization.catalog import CATALOG

from experiments.scripts.car_timing_retrain import (
    CAMERA_TILT_DEG,
    CONTROL_DT_S,
    FINAL_TAKEOFF_MIN,
    FOV_DEG,
    HOLDOUT_TRACKS,
    RESOLUTION,
    TRAIN_TRACKS,
)
from experiments.scripts.hpo_prelim import (
    BASELINE,
    CAMERA_OBS_FLOATS,
    FRAME_STACK,
    LIVE_STD_DISTRIBUTION,
    STUDIES,
    VRAM_LIMIT_GIB,
    VRAM_MARGIN_GIB,
    _compact,
    _peak_sampler,
    _torch_peak_mib,
    holdout_value,
    hpo_spec,
    make_pruner,
    ppo_stage,
    predicted_peak_gib,
    reward_stage,
    rollout_gib,
    score,
    stop,
    suggest,
    train_sps,
    wait_for_vram,
)

STUDIES_ROOT = Path(__file__).resolve().parents[2]
ROOT = "runs/fulldr_hpo"
STORAGE = f"sqlite:///{ROOT}/study.db"
#: the prelim camera study's settings, unchanged (16 trials, 4 x 1.1 M steps, ...)
CAMERA = STUDIES["camera"]
#: prelim camera configs rerun by the control arm (seed 0, the prelim DR, same specs)
PRELIM_T007 = {
    "lr": 0.00010136372903995223,
    "desired_kl": 0.007886040108132325,
    "entropy_coef": 0.0037043988141726974,
    "epochs": 4,
    "clip": 0.18613320513186274,
    "minibatches": 8,
    "horizon": 24,
    "horizon_s": 7.347253845976498,
    "lam_horizon_s": 2.7405694401770733,
    "num_envs": 256,
}
PRELIM_T004 = {
    "lr": 9.206405920907794e-05,
    "desired_kl": 0.005167209822711592,
    "entropy_coef": 0.0029300457038386957,
    "epochs": 3,
    "clip": 0.1872855139202758,
    "minibatches": 8,
    "horizon": 24,
    "horizon_s": 2.562576380999476,
    "lam_horizon_s": 2.3309723397949216,
    "num_envs": 256,
}

# ---------------------------------------------------------------------------
# The DR of each arm, as the kwargs of the four genesis DR stages.
#
# maxdr: every catalog knob that acts on a camera env under Madrona, at the widest
# value the catalog suggests (the upper end of a magnitude, the full range of a
# range), and never narrower than the prelim arm's own value (pitch jitter +/-10 deg
# and mass +/-0.2 kg are wider than the catalog's +/-2 / +/-0.05). maxdr2x: every
# deviation from the neutral (no-DR) value doubled, capped where the knob or the
# nominal view has a hard limit (noted inline). Excluded knobs: EXCLUDED.
# Catalog: deepracer-genesis randomization/catalog.py at a2c1d12 (35 + 8 knobs).
MAXDR = {
    "appearance": {"strength": 0.6},  # world_color 0-0.6 (prelim 0.6)
    "camera": {
        "brightness": (0.7, 1.3),
        "contrast": (0.7, 1.3),
        "saturation": (0.7, 1.3),
        "hue": 0.1,
        "blur": 0.5,
        "cutout": 0.5,
        "noise": 0.05,
        "gamma": (0.7, 1.5),
        "white_balance": 0.1,
        "vignette": 0.4,
        "distortion": 0.15,
        "crop": 0.2,
        "shot_noise": 0.05,
        "latency_steps": 2,  # a FIXED 2-step (140 ms) camera delay, every env
        "frame_drop": 0.1,
        "camera_stall_p": 0.3,
        "camera_stall_dur": (1.0, 1.5),
        "pixel_noise": 0.05,
        # pitch: the prelim's +/-10 (5-25 deg down) > catalog +/-2; fov = catalog
        # 50-90 = prelim; pos: catalog 0.01 > prelim 0.005
        "camera_jitter": {"pitch_deg": 10.0, "pos_m": 0.01, "fov_deg": (50.0, 90.0)},
        "camera_mount_height_m": (-0.05, 0.05),  # per env, around the sim's ~16 cm
    },
    "physics": {
        "friction": (0.6, 1.4),
        "mass": 0.2,  # prelim stage default, > catalog 0.05 (clamped at 90 % rest)
        "com": 0.01,
        "gains": (0.8, 1.2),  # steer_kp_scale and wheel_kv_scale (one stage field)
        "armature": (0.0, 0.01),
    },
    "actions": {
        "steer_noise": 0.05,
        "speed_noise": 0.05,
        "latency_ms": (30.0, 90.0),
        "latency_jitter_ms": 10.0,
        "decision_drop": 0.1,
        "steer_asym_ratio_range": (1.0 / 1.7, 1.7),
        "steer_asym_trim": 0.12,
        "steer_asym_symmetric_frac": 0.0,  # 0 = every episode asymmetric (widest)
    },
}
MAXDR_2X = {
    "appearance": {"strength": 1.0},  # 1.2 capped: the stage's strength is in [0, 1]
    "camera": {
        "brightness": (0.4, 1.6),
        "contrast": (0.4, 1.6),
        "saturation": (0.4, 1.6),
        "hue": 0.2,
        "blur": 1.0,
        "cutout": 1.0,  # a probability: every frame gets a patch
        "noise": 0.1,
        "gamma": (0.4, 2.0),
        "white_balance": 0.2,
        "vignette": 0.8,
        "distortion": 0.3,
        "crop": 0.4,
        "shot_noise": 0.1,
        "latency_steps": 4,  # fixed 280 ms
        "frame_drop": 0.2,
        "camera_stall_p": 0.6,
        "camera_stall_dur": (1.0, 2.0),  # spread above the measured >= 1 s doubled
        "pixel_noise": 0.1,
        # fov: hi is capped at the 90 deg render (validate: hi <= fov; a wider render
        # would change the nominal holdout view), lo 10 capped at 30 (a 3x zoom)
        "camera_jitter": {"pitch_deg": 20.0, "pos_m": 0.02, "fov_deg": (30.0, 90.0)},
        "camera_mount_height_m": (-0.10, 0.10),
    },
    "physics": {
        "friction": (0.2, 1.8),
        "mass": 0.4,
        "com": 0.02,
        "gains": (0.6, 1.4),
        "armature": (0.0, 0.02),
    },
    "actions": {
        "steer_noise": 0.1,
        "speed_noise": 0.1,
        "latency_ms": (0.0, 120.0),
        "latency_jitter_ms": 20.0,
        "decision_drop": 0.2,
        "steer_asym_ratio_range": (1.0 / 2.89, 2.89),  # log half-width doubled
        "steer_asym_trim": 0.24,
        "steer_asym_symmetric_frac": 0.0,
    },
}
#: catalog knobs left out of both maxed arms, and why
EXCLUDED = {
    "track_width_scale": "feature mode only (validate() refuses it on a camera env)",
    "env_map_tint": "Nyx only (inert under Madrona; validate() refuses it)",
    "env_map_multiplier": "Nyx only (inert under Madrona; validate() refuses it)",
    "delay_steps": "legacy; validate() refuses it next to latency_ms/jitter/drop, "
    "which are on and replace it",
    "throttle_scale": "a fixed actuator law for the whole run, not a distribution; "
    "changes the action->speed map (the arm keeps the prelim's action space); the "
    "holdout eval strips it (actuator-law policies score ~0 on the ideal-actuator "
    "eval, facts 2026-10-19); at the catalog corner (0.3 with deadband 0.5) the car "
    "cannot move at all",
    "throttle_deadband": "needs throttle_scale (see there)",
}
ARMS = {"control": None, "maxdr": MAXDR, "maxdr2x": MAXDR_2X}
#: arms in launch priority; maxdr2x opens only per gate_2x()
ARM_ORDER = ("control", "maxdr", "maxdr2x")
#: control = two enqueued prelim configs; the maxed arms = the prelim's 16 (+ extra)
TARGET = {"control": 2, "maxdr": CAMERA.trials, "maxdr2x": CAMERA.trials}
#: maxdr trials beyond the prelim's 16 when the 2x arm stays closed (no maxdr takeoff)
MAXDR_EXTRA = int(os.environ.get("FULLDR_MAXDR_EXTRA", "8"))
#: "takeoff" (default): run maxdr2x only once a maxdr trial took off; "off": always
GATE_2X = os.environ.get("FULLDR_GATE_2X", "takeoff")
#: "1": the first child runs alone until it trains (shared kernel caches); per-slot
#: caches (FULLDR_CACHE_ROOT) make that unnecessary, so it is off by default
WARM_FIRST = os.environ.get("FULLDR_WARM_FIRST", "0") == "1"
#: the prelim retrain guard as a trial flag: mean progress at the 4.4 M eval >= 4 m
TAKEOFF_MIN_M = FINAL_TAKEOFF_MIN


def camera_env(
    params: Mapping, backend: str, tracks: Sequence[str]
) -> CameraEnvironment:
    """The prelim camera env (variant car_timing_fs2_livestd), field for field."""
    return CameraEnvironment(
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


def arm_spec(
    arm: str,
    params: Mapping,
    *,
    steps: int,
    eval_every: int,
    variant: str,
    group: str,
    seed: int = 0,
    backend: str = "gpu",
    tracks: Sequence[str] = TRAIN_TRACKS,
    holdout: Sequence[str] = HOLDOUT_TRACKS,
    telemetry_envs: int = 16,
) -> ExperimentSpec:
    """Build one validated camera spec of ``arm`` (control = hpo_prelim.hpo_spec).

    Raises:
        ValueError: Unknown arm.
    """
    if arm == "control":
        return hpo_spec(
            "camera",
            dict(params),
            steps=steps,
            eval_every=eval_every,
            variant=variant,
            group=group,
            seed=seed,
            backend=backend,
            tracks=tracks,
            holdout=holdout,
            telemetry_envs=telemetry_envs,
        )
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    dr = ARMS[arm]
    pipe = (
        camera_env(params, backend, tracks)
        >> DomainRandomizationTrackAppearance(**dr["appearance"])
        >> DomainRandomizationCamera(**dr["camera"])
        >> DomainRandomizationPhysics(**dr["physics"])
        >> AsymmetricCameraPolicy(
            actor_keys=("camera",),
            critic_keys=("camera", "state"),
            distribution=LIVE_STD_DISTRIBUTION,
        )
        >> DomainRandomizationActions(**dr["actions"])
        >> reward_stage()
        >> ppo_stage(dict(params))
        >> Evaluation(
            real_tracks=tuple(holdout), charts=False, telemetry_envs=telemetry_envs
        )
    )
    return pipe.build(
        seed=seed,
        total_env_steps=steps,
        eval_every_steps=eval_every,
        group=group,
        variant=variant,
    )


def _space_str(space) -> str:
    if hasattr(space, "m"):
        return f"+/-{space.m:g}"
    if hasattr(space, "lo"):
        log = " (log)" if getattr(space, "log", False) else ""
        return f"{space.lo:g} - {space.hi:g}{log}"
    return repr(space)


def _knob_values(dr: Mapping | None) -> dict:
    """Catalog knob name -> the value an arm's DR stages set (None = off)."""
    if dr is None:
        return {}
    cam, phys, act = dr["camera"], dr["physics"], dr["actions"]
    jit = cam.get("camera_jitter") or {}
    out = {
        "world_color": dr["appearance"]["strength"],
        "camera_pitch_jitter": jit.get("pitch_deg"),
        "camera_pos_jitter": jit.get("pos_m"),
        "camera_fov_range": jit.get("fov_deg"),
        "camera_mount_height": cam.get("camera_mount_height_m"),
        "pixel_noise": cam.get("pixel_noise"),
        "friction": phys["friction"],
        "mass_shift": phys["mass"],
        "com_shift": phys["com"],
        "steer_kp_scale": phys["gains"],
        "wheel_kv_scale": phys["gains"],
        "armature": phys["armature"],
        "steer_asym_ratio": act.get("steer_asym_ratio_range"),
    }
    for name in (
        "steer_noise",
        "speed_noise",
        "latency_ms",
        "latency_jitter_ms",
        "decision_drop",
        "steer_asym_trim",
        "steer_asym_symmetric_frac",
    ):
        out[name] = act.get(name)
    for name in (
        "brightness",
        "contrast",
        "saturation",
        "hue",
        "blur",
        "cutout",
        "noise",
        "gamma",
        "white_balance",
        "vignette",
        "distortion",
        "crop",
        "shot_noise",
        "latency_steps",
        "frame_drop",
        "camera_stall_p",
        "camera_stall_dur",
    ):
        out[name] = cam.get(name)
    return out


#: the prelim arm's DR (hpo_prelim.hpo_spec camera + action_dr), for the spec table
PRELIM_VALUES = {
    "world_color": 0.6,
    "brightness": (0.7, 1.3),
    "hue": 0.05,
    "blur": 0.3,
    "camera_pitch_jitter": 10.0,
    "camera_pos_jitter": 0.005,
    "camera_fov_range": (50.0, 90.0),
    "friction": (0.6, 1.4),
    "mass_shift": 0.2,
    "com_shift": 0.01,
    "steer_kp_scale": (0.8, 1.2),
    "wheel_kv_scale": (0.8, 1.2),
    "armature": (0.0, 0.01),
    "steer_noise": 0.02,
    "speed_noise": 0.05,
    "latency_ms": (30.0, 90.0),
    "latency_jitter_ms": 10.0,
    "decision_drop": 0.05,
}


def dr_table() -> list[dict]:
    """Every catalog knob with its catalog range and the value in each arm."""
    maxv, max2v = _knob_values(MAXDR), _knob_values(MAXDR_2X)
    rows = []
    for knob in CATALOG:
        rows.append(
            {
                "knob": knob.name,
                "layer": knob.layer,
                "group": knob.group,
                "catalog": _space_str(knob.space),
                "modalities": sorted(knob.modalities),
                "renderers": sorted(knob.renderers),
                "prelim": PRELIM_VALUES.get(knob.name),
                "maxdr": maxv.get(knob.name),
                "maxdr2x": max2v.get(knob.name),
                "excluded": EXCLUDED.get(knob.name),
            }
        )
    return rows


def check_dr_table() -> None:
    """Every catalog knob is either on in both maxed arms or excluded with a reason.

    Raises:
        RuntimeError: A knob is neither, or an excluded knob is set.
    """
    bad = []
    for row in dr_table():
        on = row["maxdr"] is not None and row["maxdr2x"] is not None
        if bool(row["excluded"]) == on:
            bad.append(row["knob"])
    if bad:
        raise RuntimeError(f"catalog knobs neither on nor excluded: {bad}")


# ---------------------------------------------------------------------------
# Optuna


def load_study(arm: str, *, heartbeat: bool = False, slot: int = 0) -> optuna.Study:
    """Create or load ``arm``'s study; enqueue its fixed configs on creation.

    The sampler seed adds the slot, so concurrent children never share a draw.
    """
    Path(ROOT).mkdir(parents=True, exist_ok=True)
    storage = (
        optuna.storages.RDBStorage(
            STORAGE,
            heartbeat_interval=60,
            grace_period=300,
            failed_trial_callback=optuna.storages.RetryFailedTrialCallback(max_retry=1),
        )
        if heartbeat
        else optuna.storages.RDBStorage(STORAGE)
    )
    study = optuna.create_study(
        study_name=f"fulldr_{arm}",
        storage=storage,
        direction="maximize",
        # the control replicates two fixed prelim configs: both run to the end, never pruned
        pruner=optuna.pruners.NopPruner() if arm == "control" else make_pruner(CAMERA),
        load_if_exists=True,
    )
    if not study.trials and not study.user_attrs.get("enqueued"):
        study.set_user_attr("enqueued", True)
        if arm == "control":
            fixed = [("prelim_t007", PRELIM_T007), ("prelim_t004", PRELIM_T004)]
        else:  # the prelim's trial 0, then the prelim winner for a paired comparison
            fixed = [("baseline", BASELINE["camera"]), ("prelim_t007", PRELIM_T007)]
        study.set_user_attr("fixed", [name for name, _ in fixed])
        for name, params in fixed:
            study.enqueue_trial(params, user_attrs={"fixed": name})
    seed = 20_000 + 1_000 * ARM_ORDER.index(arm) + 100 * slot + len(study.trials)
    study.sampler = optuna.samplers.TPESampler(
        seed=seed,
        n_startup_trials=CAMERA.startup_trials,
        multivariate=True,
        constant_liar=True,
    )
    return study


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def provenance() -> dict:
    """Hashes of the code a job ran, plus the export it came from (if frozen)."""
    here = Path(__file__).resolve().parent
    names = ("fulldr_hpo", "hpo_prelim", "car_timing_retrain", "live_std")
    out = {name: _file_sha(here / f"{name}.py") for name in names}
    out["export_manifest"] = os.environ.get("FULLDR_EXPORT_MANIFEST", "")
    out["host_gpu"] = os.environ.get("FULLDR_HOST_GPU", "")
    return out


def _ledger_write(entry: dict) -> None:
    path = Path(ROOT) / "ledger.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(entry) + "\n")


def objective(trial: optuna.Trial, arm: str) -> float:
    """Train one configuration of ``arm`` and score it on the held-out tracks.

    Raises:
        optuna.TrialPruned: A predicted OOM, a parked draw or a Hyperband cut.
    """
    params = suggest(trial, "camera")
    trial.set_user_attr("arm", arm)
    trial.set_user_attr("params", params)
    trial.set_user_attr("provenance", provenance())
    trial.set_user_attr("job", os.environ.get("DR_HPO_JOB", ""))
    trial.set_user_attr("job_log", os.environ.get("DR_HPO_LOG", ""))
    trial.set_user_attr("slot", os.environ.get("FULLDR_SLOT", ""))
    x = rollout_gib(params["num_envs"], params["horizon"], CAMERA_OBS_FLOATS)
    peak = predicted_peak_gib(
        params["num_envs"], params["horizon"], params["minibatches"]
    )
    trial.set_user_attr("rollout_gib", round(x, 3))
    trial.set_user_attr("pred_peak_gib", round(peak, 3))
    if peak > VRAM_LIMIT_GIB:  # the prelim's search space: same refusal on any GPU
        stop(
            trial,
            "vram_predicted",
            f"predicted peak {peak:.1f} GiB > {VRAM_LIMIT_GIB} GiB "
            f"(N={params['num_envs']}, T={params['horizon']}, "
            f"mb={params['minibatches']}); never launched",
        )
    free, waited = wait_for_vram(int((peak + VRAM_MARGIN_GIB) * 1024), poll_s=20)
    trial.set_user_attr("free_vram_mib_at_start", free)
    trial.set_user_attr("vram_wait_s", round(waited, 1))
    spec = arm_spec(
        arm,
        params,
        steps=CAMERA.trial_steps,
        eval_every=CAMERA.eval_every,
        variant=f"t{trial.number:03d}",
        group=f"fulldr_{arm}",
    )
    run_dir = spec.run_dir(ROOT)
    trial.set_user_attr("spec_id", spec.id())
    trial.set_user_attr("run_dir", run_dir)
    evals: list[dict] = []

    def on_eval(frames: int, metrics: dict) -> None:
        step = len(evals) + 1
        value = score(metrics)
        keys = (
            "completion_rate",
            "mean_progress_m",
            "mean_return",
            "offtrack_rate",
            "lap_time_s",
            "mean_speed_mps",
            "episodes",
        )
        evals.append(
            {
                "step": step,
                "frames": frames,
                "wall_s": round(time.time() - t0, 1),
                "score": value,
                **{k: metrics.get(k) for k in keys},
            }
        )
        trial.set_user_attr("evals", evals)
        progress = metrics.get("mean_progress_m", 0.0) or 0.0
        if step == CAMERA.evals:
            trial.set_user_attr("takeoff", progress >= TAKEOFF_MIN_M)
        trial.report(value, step)
        if arm == "control":
            return
        if step >= CAMERA.parked_from_eval and progress < CAMERA.parked_floor_m:
            stop(
                trial,
                "parked",
                f"{progress:.2f} m at eval {step} ({frames:,} steps), "
                f"floor {CAMERA.parked_floor_m} m",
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
        trial.set_user_attr("wall_s", round(wall, 1))
        trial.set_user_attr("trained_frames", evals[-1]["frames"] if evals else 0)
        trial.set_user_attr("proc_peak_mib", sampler.peak_bytes // 2**20)
        trial.set_user_attr("torch_peak_mib", _torch_peak_mib())
        trial.set_user_attr("train_sps", train_sps())
        _ledger_write(
            {
                "job": os.environ.get("DR_HPO_JOB", ""),
                "what": f"{arm} trial {trial.number}",
                "wall_s": round(wall, 1),
                "slot": os.environ.get("FULLDR_SLOT", ""),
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


def run_one_trial(arm: str) -> int:
    """Child entry point: run exactly one trial of ``arm``'s study."""
    slot = int(os.environ.get("FULLDR_SLOT", "0") or 0)
    study = load_study(arm, heartbeat=True, slot=slot)
    study.optimize(lambda t: objective(t, arm), n_trials=1, catch=(RuntimeError,))
    return 0


def run_bench(arm: str, steps: int, params: Mapping) -> int:
    """Child entry point: train ``params`` under ``arm``'s DR, no evals (throughput)."""
    spec = arm_spec(
        arm,
        params,
        steps=steps,
        eval_every=0,
        variant=f"bench_{os.environ.get('FULLDR_SLOT', '0')}_{uuid.uuid4().hex[:6]}",
        group=f"fulldr_bench_{arm}",
        holdout=(),
    )
    print(f"[bench] {arm} {spec.id()} N={params['num_envs']} steps={steps}", flush=True)
    run(spec, root=ROOT)
    return 0


# ---------------------------------------------------------------------------
# Counting and the 2x gate

TRAINED_STATES = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)


def counts(study: optuna.Study) -> dict:
    """Trials by outcome: trained (complete + pruned in training), vram, running."""
    c = {"complete": 0, "pruned_training": 0, "vram_predicted": 0, "failed": 0}
    c["running"] = 0
    c["waiting"] = 0
    s = optuna.trial.TrialState
    for t in study.trials:
        if t.state == s.COMPLETE:
            c["complete"] += 1
        elif t.state == s.PRUNED:
            if t.user_attrs.get("outcome") == "vram_predicted":
                c["vram_predicted"] += 1
            else:
                c["pruned_training"] += 1
        elif t.state == s.FAIL:
            c["failed"] += 1
        elif t.state == s.RUNNING:
            c["running"] += 1
        elif t.state == s.WAITING:
            c["waiting"] += 1
    c["trained"] = c["complete"] + c["pruned_training"]
    takeoff = [t.number for t in study.trials if t.user_attrs.get("takeoff")]
    c["takeoff_trials"] = takeoff
    return c


def gate_2x(maxdr: dict) -> bool:
    """Whether the doubled arm may run: gate off, or a maxdr trial took off."""
    return GATE_2X == "off" or bool(maxdr["takeoff_trials"])


# ---------------------------------------------------------------------------
# The concurrent driver


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


@dataclass
class Child:
    """One running child process."""

    proc: subprocess.Popen
    arm: str
    slot: int
    job: str
    log_path: Path
    started: float


def _child_env(job: str, log_path: Path, slot: int) -> dict:
    env = {
        **os.environ,
        "DR_HPO_JOB": job,
        "DR_HPO_LOG": str(log_path.resolve()),
        "FULLDR_SLOT": str(slot),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    env.setdefault("MADRONA_MWGPU_DEVICE_HEAP_SIZE", str(1 << 30))
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    threads = os.environ.get("FULLDR_CHILD_THREADS", "6")
    env.setdefault("OMP_NUM_THREADS", threads)
    env.setdefault("MKL_NUM_THREADS", threads)
    # one Madrona + genesis kernel cache per slot: concurrent children never write one cache
    cache = os.environ.get("FULLDR_CACHE_ROOT")
    if cache:
        env["MADRONA_ROOT_CACHE_DIR"] = f"{cache}/madrona_s{slot}"
        env["GS_CACHE_FILE_PATH"] = f"{cache}/genesis_s{slot}"
    return env


def spawn(args: Sequence[str], slot: int, entry: Sequence[str]) -> Child:
    """Start one child (``entry`` = the interpreter + module/entry script)."""
    job = uuid.uuid4().hex[:8]
    jobs = Path(ROOT) / "jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    out = (
        jobs / f"{time.strftime('%m%d-%H%M%S')}_{'_'.join(args[:2])}_s{slot}_{job}.log"
    )
    f = out.open("w")
    proc = subprocess.Popen(
        [*entry, *args],
        cwd=os.getcwd(),
        env=_child_env(job, out, slot),
        stdout=f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    f.close()
    log(f"start {' '.join(args)} slot {slot} job {job} pid {proc.pid} log {out}")
    return Child(proc, args[1] if len(args) > 1 else "", slot, job, out, time.time())


def first_iteration_seen(path: Path) -> bool:
    try:
        return "Learning iteration" in path.read_text(errors="replace")
    except OSError:
        return False


def trial_wall_estimate_s() -> float:
    """Wall seconds a full trial takes here: the max over finished full trials, else 45 min."""
    walls = []
    for arm in ARM_ORDER:
        try:
            study = optuna.load_study(study_name=f"fulldr_{arm}", storage=STORAGE)
        except KeyError:
            continue
        for t in study.trials:
            if t.state == optuna.trial.TrialState.COMPLETE and t.user_attrs.get(
                "wall_s"
            ):
                walls.append(float(t.user_attrs["wall_s"]))
    return max(walls) * 1.1 if walls else 45 * 60.0


def next_arm(running: Sequence[Child], closed: set[str]) -> str | None:
    """The arm a free slot should run, or None (nothing to launch now).

    Order: the control's enqueued configs, maxdr to 16 trained, maxdr2x to 16 if the
    gate is open, then maxdr up to 16 + MAXDR_EXTRA.
    """
    run_by = {a: sum(1 for c in running if c.arm == a) for a in ARM_ORDER}
    st = {a: counts(load_study(a)) for a in ARM_ORDER}
    ctl = st["control"]
    # control runs only its WAITING (enqueued or retried) trials; a child counts as
    # pending until its trial shows RUNNING in the DB
    pending = max(0, run_by["control"] - ctl["running"])
    if "control" not in closed and ctl["waiting"] - pending > 0:
        return "control"
    m = st["maxdr"]
    if "maxdr" not in closed and m["trained"] + run_by["maxdr"] < TARGET["maxdr"]:
        return "maxdr"
    d = st["maxdr2x"]
    if (
        "maxdr2x" not in closed
        and gate_2x(m)
        and d["trained"] + run_by["maxdr2x"] < TARGET["maxdr2x"]
    ):
        return "maxdr2x"
    if (
        "maxdr" not in closed
        and m["trained"] + run_by["maxdr"] < TARGET["maxdr"] + MAXDR_EXTRA
    ):
        return "maxdr"
    return None


def pipeline(slots: int, deadline: float, entry: Sequence[str]) -> int:
    """Keep ``slots`` trial children busy until every arm is done or the deadline nears."""
    Path(ROOT).mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    log(
        f"pipeline start pid {os.getpid()} slots {slots} deadline {time.ctime(deadline)}"
    )
    for arm in ARM_ORDER:
        study = load_study(arm, heartbeat=True)  # create + enqueue once
        # a resume: trials left RUNNING by a lost VM are failed and re-enqueued once
        optuna.storages.fail_stale_trials(study)
    log(status_line())
    running: list[Child] = []
    closed: set[str] = set()
    stopping = {"flag": False}

    def on_term(signum, _frame):
        stopping["flag"] = True
        log(f"signal {signum}: stopping children")
        for c in running:
            try:
                os.killpg(c.proc.pid, signal.SIGTERM)
            except OSError:
                pass

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    fails: dict[str, int] = {a: 0 for a in ARM_ORDER}
    warm = Path(ROOT) / ".warm"
    while not stopping["flag"]:
        for c in list(running):
            code = c.proc.poll()
            if code is None:
                continue
            running.remove(c)
            ok = code == 0
            log(
                f"end {c.arm} slot {c.slot} job {c.job}: exit {code}, "
                f"{(time.time() - c.started) / 60:.1f} min"
            )
            fails[c.arm] = 0 if ok else fails[c.arm] + 1
            if fails[c.arm] >= 3 and c.arm not in closed:
                closed.add(c.arm)
                log(f"{c.arm}: 3 failed children in a row; arm closed")
        # the first child compiles the kernel caches alone (no concurrent cache writes)
        if WARM_FIRST and running and not warm.exists():
            if first_iteration_seen(running[0].log_path):
                warm.write_text(time.strftime("%F %T"))
                log("caches warm: filling the other slots")
            else:
                time.sleep(10)
                continue
        left = deadline - time.time()
        need = trial_wall_estimate_s()
        free_slots = sorted(set(range(slots)) - {c.slot for c in running})
        launched = False
        if free_slots and left > need:
            arm = next_arm(running, closed)
            if arm is not None:
                running.append(spawn(["trial", arm], free_slots[0], entry))
                launched = True
        if not running and not launched:
            why = "deadline" if left <= need else "every arm done"
            log(f"pipeline done ({why}); {status_line()}")
            return 0
        time.sleep(5 if launched else 15)
    for c in running:
        try:
            c.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(c.proc.pid, signal.SIGKILL)
    log("pipeline stopped by signal")
    return 3


def status_line() -> str:
    parts = []
    for arm in ARM_ORDER:
        try:
            c = counts(load_study(arm))
        except Exception as e:  # noqa: BLE001 - status only
            parts.append(f"{arm}: ? ({type(e).__name__})")
            continue
        parts.append(
            f"{arm}: trained {c['trained']} (complete {c['complete']}), "
            f"running {c['running']}, takeoff {c['takeoff_trials']}"
        )
    return "; ".join(parts)


def status() -> dict:
    """Per arm: counts and every trial's short record."""
    out = {}
    for arm in ARM_ORDER:
        try:
            study = optuna.load_study(study_name=f"fulldr_{arm}", storage=STORAGE)
        except KeyError:
            continue
        trials = []
        for t in study.trials:
            ev = t.user_attrs.get("evals") or []
            trials.append(
                {
                    "n": t.number,
                    "state": t.state.name,
                    "outcome": t.user_attrs.get("outcome"),
                    "fixed": t.user_attrs.get("fixed"),
                    "value": t.value,
                    "takeoff": t.user_attrs.get("takeoff"),
                    "last_eval": {
                        k: ev[-1].get(k)
                        for k in ("step", "completion_rate", "mean_progress_m")
                    }
                    if ev
                    else None,
                    "N": (t.user_attrs.get("params") or {}).get("num_envs"),
                    "wall_s": t.user_attrs.get("wall_s"),
                    "train_sps": t.user_attrs.get("train_sps"),
                }
            )
        out[arm] = {"counts": counts(study), "trials": trials}
    return out


# ---------------------------------------------------------------------------
# Learning curves from the child logs (rsl-rl prints one block per iteration)

_ITER_KEYS = {
    "Total steps": "steps",
    "Steps per second": "sps",
    "Mean reward": "reward",
    "Mean episode length": "ep_len",
    "Mean action std": "std",
    "Mean entropy loss": "entropy",
    "Mean value loss": "value_loss",
    "Episode/laps": "laps",
    "Episode/rew_progress": "rew_progress",
}
_ITER_RE = re.compile(
    r"^\s*(" + "|".join(re.escape(k) for k in _ITER_KEYS) + r"):\s*(-?[0-9.]+)"
)


def parse_curve(log_path: str | Path, every: int = 1) -> list[dict]:
    """One dict per rsl-rl iteration block of a child log (steps, reward, std, ...)."""
    rows: list[dict] = []
    cur: dict = {}
    with open(log_path, errors="replace") as f:
        for line in f:
            if "Learning iteration" in line:
                if cur:
                    rows.append(cur)
                cur = {}
                continue
            m = _ITER_RE.match(line)
            if m:
                cur[_ITER_KEYS[m.group(1)]] = float(m.group(2))
    if cur:
        rows.append(cur)
    return rows[::every]


# ---------------------------------------------------------------------------
# CLI


def _exit_now(code: int) -> None:
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI."""
    parser = argparse.ArgumentParser(prog="python -m experiments.scripts.fulldr_hpo")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("spec", help="print the DR table of every arm (JSON lines)")
    sub.add_parser("dry-run", help="build + validate one spec per arm (no sim)")
    p_trial = sub.add_parser("trial", help="one trial (a pipeline child)")
    p_trial.add_argument("arm", choices=list(ARMS))
    p_bench = sub.add_parser("bench", help="throughput child: no evals, no Optuna")
    p_bench.add_argument("arm", choices=list(ARMS))
    p_bench.add_argument("--steps", type=int, default=2_000_000)
    p_bench.add_argument("--config", choices=["t007", "baseline"], default="t007")
    p_pipe = sub.add_parser("pipeline", help="the concurrent driver")
    p_pipe.add_argument(
        "--slots", type=int, default=int(os.environ.get("FULLDR_SLOTS", "4"))
    )
    p_pipe.add_argument("--deadline-epoch", type=float, default=None)
    p_pipe.add_argument("--hours", type=float, default=None)
    sub.add_parser("status", help="counts and trials per arm (JSON)")
    args = parser.parse_args(argv)

    if args.cmd == "spec":
        check_dr_table()
        for row in dr_table():
            print(json.dumps(row))
        return 0
    if args.cmd == "dry-run":
        check_dr_table()
        for arm in ARMS:
            for name, params in (
                ("baseline", BASELINE["camera"]),
                ("t007", PRELIM_T007),
            ):
                spec = arm_spec(
                    arm,
                    params,
                    steps=CAMERA.trial_steps,
                    eval_every=CAMERA.eval_every,
                    variant="t000",
                    group=f"fulldr_{arm}",
                )
                print(
                    json.dumps(
                        {
                            "arm": arm,
                            "config": name,
                            "spec_id": spec.id(),
                            "image_aug": spec.obs_dr.image_aug,
                            "camera_jitter": spec.obs_dr.camera_jitter,
                        },
                        default=str,
                    )
                )
        return 0
    if args.cmd == "trial":
        _exit_now(run_one_trial(args.arm))
    if args.cmd == "bench":
        params = PRELIM_T007 if args.config == "t007" else BASELINE["camera"]
        _exit_now(run_bench(args.arm, args.steps, params))
    if args.cmd == "pipeline":
        if args.deadline_epoch:
            deadline = args.deadline_epoch
        elif args.hours:
            deadline = time.time() + args.hours * 3600
        else:
            parser.error("pipeline needs --deadline-epoch or --hours")
        entry = os.environ.get("FULLDR_CHILD_ENTRY")
        entry_argv = (
            entry.split() if entry else [sys.executable, "-m", "experiments.scripts.fulldr_hpo"]
        )
        return pipeline(args.slots, deadline, entry_argv)
    if args.cmd == "status":
        print(json.dumps({"status": status_line(), **status()}, indent=1, default=str))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
