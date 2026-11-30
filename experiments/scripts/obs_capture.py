"""Re-roll the stored distilled-camera students and capture schema-v2 telemetry.

Why: the audit (`reports/2026-11-18-distill-artifact-audit.md`) proved the
per-track teacher-forced MSE was NOT computable from the v1 artifacts, because
the DAgger labels (teacher mean action) and the physics terms
(`v_lateral`/`yaw_rate`/`dir_sign`/`heading_err`) the 28-channel teacher state
needs were never persisted. This re-rolls the EXISTING no-DR holdout eval
(both stored student checkpoints, 4 tracks x 64 envs x 729 steps) on a GPU,
but threads the teacher MLP through :func:`evaluate_policy` so every step also
records the teacher's mean action and the full ``state`` vector into the new
v2 columns. It writes to a NEW run dir only — the stored
``distill_s0``/``distill_s1`` dirs are read-only here.

Teacher-forced meaning: the student drives (its deterministic mean action), and
the teacher labels the SAME state the student visits (``self.teacher(obs)``),
exactly as the rsl-rl DAgger loop did at training time
(`rsl_rl/algorithms/distillation.py:99`). No training happens.

Usage (from the studies root, genesis venv, under a GPU lease):
    gpu run fantasy --need 8000 --purpose "distill obs capture" --seconds 1800 -- \
        python -m experiments.scripts.obs_capture --seeds 0 1
    # cheap validation first (builds + strict-loads the runner, no rollout):
    gpu run fantasy -- ... python -m experiments.scripts.obs_capture --seeds 0 --check
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from collections.abc import Sequence

import torch

from deepracer_genesis.experiment.builder import Builder
from deepracer_genesis.experiment.evaluator import (
    build_single_track_sim,
    evaluate_on_tracks,
)
from deepracer_genesis.experiment.rsl_backend import _RslActor, distill_train_cfg
from experiments.scripts.distill_camera import (
    DISTILL_LR,
    GRADIENT_LENGTH,
    INIT_STD,
    ROOT,
    TEACHER_CKPT,
    spec_for,
)

#: new run root — never inside/over the stored distill_s0 / distill_s1 dirs
OUT_ROOT = os.path.join(ROOT, "obs_capture_20261119")
#: the stored student checkpoint per seed (the final 8,997,888-step weights)
STUDENT_CKPT = {
    0: os.path.join(ROOT, "distill_camera", "distill_s0-0-c5cda5fcb919", "model.pt"),
    1: os.path.join(ROOT, "distill_camera", "distill_s1-1-27ad7114c941", "model.pt"),
}


def _build_runner_with_weights(spec: object, seed: int):
    """Construct the DistillationRunner and strict-load the stored student+teacher.

    Mirrors :func:`run_distill`'s construction (same spec, same train_cfg,
    same warm load) but calls NO ``learn()``: it exists only to hand back the
    loaded student inference policy and the teacher MLP module.

    Args:
        spec: The camera experiment spec for this seed.
        seed: Student seed (picks :data:`STUDENT_CKPT`).

    Returns:
        ``(sim, runner, policy, teacher_fn)`` — the built sim (caller frees it),
        the runner, the student inference policy, and a ``td -> (N, 2)`` teacher
        mean-action callable that reads the ``state`` obs group.
    """
    from rsl_rl.runners import DistillationRunner

    ckpt = STUDENT_CKPT[seed]
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(f"stored student checkpoint missing: {ckpt}")

    sim = Builder(spec).sim()
    device = str(sim.device)
    train_cfg = distill_train_cfg(
        spec, init_std=INIT_STD, lr=DISTILL_LR, gradient_length=GRADIENT_LENGTH)
    # scratch log dir so the runner's SummaryWriter never touches the stored run
    log_dir = os.path.join(OUT_ROOT, f"_scratch_s{seed}")
    os.makedirs(log_dir, exist_ok=True)
    runner = DistillationRunner(sim, train_cfg, log_dir, device=device)
    # warm load: student + teacher weights, drop optimizer/iteration (the run
    # is done; we only need the deterministic policies).
    runner.load(ckpt, load_cfg={"student": True, "teacher": True,
                                "optimizer": False, "iteration": False})
    if not runner.alg.teacher_loaded:
        raise RuntimeError(f"teacher not loaded from {ckpt}")
    runner.alg.eval_mode()

    policy = runner.get_inference_policy(device=device)
    teacher = runner.alg.teacher

    def teacher_fn(td):
        """Teacher mean action on the student's visited ``state`` (DAgger label)."""
        return teacher(td)

    return sim, runner, policy, teacher_fn


def capture_seed(seed: int, *, check_only: bool = False) -> dict:
    """Re-roll one seed's no-DR holdout eval into the v2 capture dir.

    Args:
        seed: The student seed (0 or 1).
        check_only: Build + strict-load the runner and report shapes/widths
            WITHOUT rolling out (cheap GPU validation before the full pass).

    Returns:
        A JSON-able summary (per-track metrics, parquet paths, geometry probe).
    """
    spec = spec_for(seed)
    sim, runner, policy, teacher_fn = _build_runner_with_weights(spec, seed)
    out = {"seed": seed, "student_checkpoint": STUDENT_CKPT[seed],
           "spec_id": spec.id(), "teacher": TEACHER_CKPT}

    # geometry probe: the state width the teacher reads must match the sim
    sample = sim.get_observations()
    state_w = int(sample["state"].shape[-1])
    out["state_width"] = state_w
    out["obs_keys"] = sorted(sample.keys())
    with torch.inference_mode():
        ta_probe = teacher_fn(sample)
    out["teacher_action_probe"] = list(ta_probe.shape)

    # free the construction sim before the holdout builds its own per track
    del sim, sample, ta_probe
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    if check_only:
        out["status"] = "check_ok"
        return out

    tel_dir = os.path.join(OUT_ROOT, f"seed{seed}", "telemetry")
    tracks = tuple(spec.eval.real_tracks)
    with torch.inference_mode():
        holdout = evaluate_on_tracks(
            _RslActor(policy), tracks,
            sim_factory=lambda t: build_single_track_sim(
                spec, t, spec.eval.eval_num_envs, view="none"),
            telemetry_dir=tel_dir,
            teacher_fn=teacher_fn, state_key="state",
            telemetry_envs=spec.eval.telemetry_envs)
    out["status"] = "done"
    out["telemetry_dir"] = tel_dir
    out["holdout"] = holdout
    out["parquets"] = {t: os.path.join(tel_dir, f"holdout_{t}.parquet")
                       for t in tracks}

    # persist the per-track eval metrics next to the parquets (NEW file)
    os.makedirs(os.path.join(OUT_ROOT, f"seed{seed}"), exist_ok=True)
    with open(os.path.join(OUT_ROOT, f"seed{seed}", "capture_metrics.json"),
              "w") as fh:
        json.dump(out, fh, indent=2, default=str)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point: ``--seeds 0 1 [--check]``.

    Args:
        argv: CLI args (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code (0 on success).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--check", action="store_true",
                        help="build+load the runner only, no rollout")
    args = parser.parse_args(argv)

    results = []
    for seed in args.seeds:
        print(f"[obs_capture] seed {seed} ...", flush=True)
        res = capture_seed(seed, check_only=args.check)
        results.append(res)
        print(json.dumps(res, indent=2, default=str), flush=True)
    os.makedirs(OUT_ROOT, exist_ok=True)
    with open(os.path.join(OUT_ROOT, "capture_summary.json"), "w") as fh:
        json.dump(results, fh, indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
