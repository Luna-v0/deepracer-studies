"""Train/resume one seed, the study ledger, and the CPU/GPU smoke pass.

``run_seed`` drives genesis' ``run_distill`` (skipping finished runs, resuming
from the newest checkpoint) and appends every outcome to the ledger;
``smoke`` is the tiny end-to-end distillation with the loss read-back.
"""

from __future__ import annotations

import glob
import json
import os
import time
from pathlib import Path

from deepracer_genesis.experiment.rsl_backend import run_distill

from .config import (
    DISTILL_LR,
    GRADIENT_LENGTH,
    INIT_STD,
    ROOT,
    TEACHER_CKPT,
    TOTAL_STEPS,
    _facade,
)


def resume_path(run_dir: str) -> str | None:
    """The checkpoint to continue from: ``model_last.pt``, else newest iter save.

    Args:
        run_dir: This seed's run directory.

    Returns:
        The resume path, or None on a fresh start. A finished run (``model.pt``
        present, no resumable checkpoint) also returns None so the caller skips it.
    """
    last = os.path.join(run_dir, "model_last.pt")
    if os.path.isfile(last):
        return last
    # A crash inside the first eval chunk leaves only rsl-rl's interval saves
    # (model_<iter>.pt, full state): resume from the newest instead of zero.
    iters = []
    for path in glob.glob(os.path.join(run_dir, "model_*.pt")):
        stem = os.path.basename(path)[len("model_"):-len(".pt")]
        if stem.isdigit():
            iters.append((int(stem), path))
    return max(iters)[1] if iters else None


def finished(run_dir: str) -> bool:
    """Whether this seed already completed (``model.pt`` + eval record).

    Args:
        run_dir: This seed's run directory.

    Returns:
        True when the run is done and must not be restarted.
    """
    return (os.path.isfile(os.path.join(run_dir, "model.pt"))
            and os.path.isfile(os.path.join(run_dir, "eval_record.json")))


def run_seed(seed: int, *, root: str = ROOT, steps: int = TOTAL_STEPS) -> dict:
    """Train (or resume) one seed and append its outcome to the ledger.

    Args:
        seed: The spec seed.
        root: Runs root.
        steps: Total env-steps for the seed.

    Returns:
        A JSON-able outcome dict; ``status`` is ``"done"``, ``"skipped"`` or
        the raised exception's name.
    """
    # resolve through the facade: the patchable seams keep working on the
    # front module itself, as they did pre-split (single-module semantics).
    spec = _facade().spec_for(seed, steps=steps)
    run_dir = spec.run_dir(root)
    if _facade().finished(run_dir):
        return {"seed": seed, "status": "skipped", "run_dir": run_dir}
    resume = _facade().resume_path(run_dir)
    t0 = time.perf_counter()
    try:
        record = _facade().run_distill(
            spec, TEACHER_CKPT, root=root, resume=resume,
            init_std=INIT_STD, lr=DISTILL_LR, gradient_length=GRADIENT_LENGTH,
        )
    except Exception as e:                    # noqa: BLE001 - recorded, re-raised
        _facade()._append_ledger({"seed": seed, "status": type(e).__name__,
                                  "run_dir": run_dir, "resume": resume,
                                  "error": str(e)[:2000],
                                  "wall_s": round(time.perf_counter() - t0, 1)})
        raise
    out = {
        "seed": seed,
        "status": "done",
        "run_dir": run_dir,
        "resume": resume,
        "completion": record.metrics.get("completion_rate"),
        "holdout": {k: v.get("completion_rate") for k, v in
                    (record.holdout or {}).items()},
        "steps": record.train.get("total_env_steps"),
        "steps_per_s": record.train.get("steps_per_s"),
        "wall_s": round(time.perf_counter() - t0, 1),
        "teacher": record.train.get("teacher_checkpoint"),
    }
    _facade()._append_ledger(out)
    return out


def _append_ledger(row: dict) -> None:
    """Append one JSON line to the study ledger (never rewrites it).

    Args:
        row: The outcome to record.
    """
    ledger = _facade().LEDGER
    Path(ledger).parent.mkdir(parents=True, exist_ok=True)
    with open(ledger, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                             **row}) + "\n")


def smoke(*, num_envs: int = 8, iters: int = 4, backend: str = "cpu",
          root: str = "runs/distill_camera/smoke") -> dict:
    """Run a tiny distillation on the chosen backend and read back its losses.

    Args:
        num_envs: Parallel envs (small: the CPU rasterizer walks every tile).
        iters: Learning iterations.
        backend: ``"cpu"`` or ``"gpu"``.
        root: Scratch runs root for the smoke run.

    Returns:
        A JSON-able dict: obs shapes, teacher width, per-iteration
        ``Loss/behavior``, action std and the env-step throughput.
    """
    steps = iters * 24 * num_envs
    spec = _facade().spec_for(0, num_envs=num_envs, steps=steps, eval_every=0,
                              backend=backend, holdout=())
    t0 = time.perf_counter()
    record = _facade().run_distill(spec, TEACHER_CKPT, root=root,
                                   init_std=INIT_STD,
                                   lr=DISTILL_LR,
                                   gradient_length=GRADIENT_LENGTH)
    wall = time.perf_counter() - t0
    run_dir = record.train.get("checkpoint") and os.path.dirname(
        record.train["checkpoint"]) or spec.run_dir(root)
    losses = _facade()._read_scalars(run_dir, "Loss/behavior")
    return {
        "run_dir": run_dir,
        "backend": backend,
        "num_envs": num_envs,
        "steps": steps,
        "iters": iters,
        "wall_s": round(wall, 1),
        "steps_per_s": round(steps / max(wall, 1e-9), 1),
        "teacher_checkpoint": TEACHER_CKPT,
        "teacher_width": record.train.get("teacher_width"),
        "behavior_loss": losses,
        "loss_decreased": bool(len(losses) >= 2 and losses[-1] < losses[0]),
        "completion": record.metrics.get("completion_rate"),
        "det": record.determinism,
    }


def _read_scalars(run_dir: str, tag: str) -> list[float]:
    """Read one scalar tag's values from a run's TensorBoard event files.

    Args:
        run_dir: The run directory holding ``events.out.tfevents.*``.
        tag: The scalar tag (e.g. ``Loss/behavior``).

    Returns:
        The values in step order (empty when the tag never logged).
    """
    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )
    except ImportError:
        return []
    values: list[float] = []
    for path in sorted(glob.glob(os.path.join(run_dir, "events.out.tfevents.*"))):
        acc = EventAccumulator(path, size_guidance={"scalars": 0})
        acc.Reload()
        if tag in acc.Tags().get("scalars", []):
            values += [e.value for e in acc.Scalars(tag)]
    return values
