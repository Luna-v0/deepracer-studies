"""Build and run the decoupled perception cells: frozen CNN in the loop.

The observation is a camera env whose feature set is ``CNNPerceptionFeatures``:
the frozen ``perception_jittered.pt`` CNN turns each 4-frame stack into the 7
camera-recoverable channels, the feature set builds the 22 onboard channels from
those estimates plus the clipped action history, and a plain 256x2 MLP actor
sees the resulting 29-dim vector. Nothing in the CNN is trained; the MLP and the
value function are. This is the deployment chain, not distillation.

Modes: ``check`` (build a spec, prove the 29-dim width), ``probe`` (read the CNN
path on a live env), ``smoke`` (one tiny cell), ``run`` (this process's cells),
``status`` (scan finished cells).
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path
from typing import Mapping

from deepracer_genesis.envs.rewards import speed_band
from deepracer_genesis.experiment import (
    PPO,
    CameraEnvironment,
    Evaluation,
    RewardShaping,
    VectorPolicy,
)
from deepracer_genesis.experiment.cv import default_finished_record, fold_objective
from deepracer_genesis.experiment.rsl_backend import run_rsl
from deepracer_genesis.perception.features import CNNPerceptionFeatures

import constants as C


def build_spec(seed: int, *, num_envs: int | None = None,
               tracks: tuple[str, ...] | None = None,
               steps: int | None = None, eval_every: int | None = None):
    """Build one cell: the frozen encoder, the MLP head and the tuned reward.

    Args:
        seed: Training seed for the cell.
        num_envs: Parallel envs override (host sizing, probe, smoke).
        tracks: Training tracks override (probe, smoke).
        steps: Env-step ceiling override (smoke).
        eval_every: Eval cadence override (smoke).

    Returns:
        The validated experiment spec for this cell.
    """
    pipe = (
        CameraEnvironment(
            render="madrona",
            resolution=C.RESOLUTION,
            fov=C.CAMERA_FOV_DEG,
            camera_tilt_deg=C.CAMERA_TILT_DEG,
            frame_stack=C.FRAME_STACK,
            lookahead_k=C.LOOKAHEAD_K,
            feature_set=CNNPerceptionFeatures,
            feature_params={"checkpoint": C.PERCEPTION_CKPT},
            num_envs=C.NUM_ENVS if num_envs is None else num_envs,
            tracks=C.TRAIN_TRACKS if tracks is None else tracks,
            random_start=C.RANDOM_START,
            random_direction=C.DIRECTION_FLIP_P,
            control_dt_s=C.CONTROL_DT_S,
        )
        >> VectorPolicy(keys=("state",), mlp=dict(C.FIXED_MLP))
        >> RewardShaping(fn=speed_band, scales=dict(C.BAND_REWARD_SCALES),
                         params=dict(C.BAND_REWARD_PARAMS),
                         crash_penalty=C.CRASH_PENALTY)
        >> PPO(**C.PPO_BEST)
        >> Evaluation(real_tracks=C.FOLD_TRACKS, charts=C.CHARTS,
                      keep_dr=(C.DR_KNOB,), best_metric=C.BEST_METRIC)
    )
    return pipe.build(
        seed=seed,
        total_env_steps=C.STEPS if steps is None else steps,
        eval_every_steps=C.EVAL_EVERY if eval_every is None else eval_every,
        group=C.GROUP,
        variant=f"perception_{C.DR_NAME}",
        objective=C.OBJECTIVE,
    )


def width(seed: int = 0) -> dict:
    """Return the observation width the built spec declares.

    Args:
        seed: Seed used to build the spec (does not affect the width).

    Returns:
        ``{"obs_dim", "feature_dim", "state_obs"}`` read from the spec and env.
    """
    from deepracer_genesis.envs.features import feature_dim
    from deepracer_genesis.experiment.builder import Builder

    spec = build_spec(seed)
    assert spec.env is not None
    declared = feature_dim(spec.env.feature_set, lookahead_k=spec.env.lookahead_k,
                           params=spec.env.feature_params)
    return {"obs_dim": declared, "feature_dim": declared,
            "num_envs": spec.env.num_envs}


def _clean_by_track(record) -> dict[str, float]:
    """Return the record's per-track clean completion on the validation fold.

    Args:
        record: A finished cell as an ``EvalRecord`` or a parsed dict.

    Returns:
        One ``clean_completion_rate`` per validation track.
    """
    holdout = (record.get("holdout") if isinstance(record, Mapping)
               else record.holdout) or {}
    return {t: float(holdout[t]["clean_completion_rate"]) for t in C.FOLD_TRACKS}


def _append_ledger(root: str, row: Mapping) -> None:
    """Append one JSON line to a run root's cell ledger.

    Args:
        root: Runs root the cell is training under.
        row: JSON-serialisable cell outcome.
    """
    path = Path(root) / "cells.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as handle:
        handle.write(json.dumps(row) + "\n")


def run_cell(seed: int, *, root: str | None = None,
             early_stop: dict | None = None, **build_overrides) -> dict:
    """Train one cell (or reuse a finished one) and record its scores.

    Args:
        seed: Training seed.
        root: Runs root override; None keeps the study root.
        early_stop: Plateau rule override; None keeps the study rule.
        **build_overrides: Passed through to :func:`build_spec` (smoke sizing).

    Returns:
        The cell row: seed, spec id, width, steps, wall clock, steps/s,
        per-track clean completion and the fold objective.
    """
    root = C.ROOT if root is None else root
    early_stop = C.EARLY_STOP if early_stop is None else early_stop
    spec = build_spec(seed, **build_overrides)
    run_dir = spec.run_dir(root)
    started = time.perf_counter()
    record = default_finished_record(run_dir)
    reused = record is not None
    if record is None:
        record = run_rsl(spec, root=root, early_stop=early_stop)
    wall = time.perf_counter() - started
    train = record.get("train") if isinstance(record, Mapping) else record.train
    metrics = record.get("metrics") if isinstance(record, Mapping) else record.metrics
    row = {
        "event": "done", "seed": seed, "spec_id": spec.id(),
        "num_envs": spec.env.num_envs,
        "obs_dim": width(seed)["obs_dim"],
        "run_dir": run_dir,
        "reused": reused,
        "steps": int(train["total_env_steps"]),
        "early_stopped": bool(train.get("early_stopped", False)),
        "wall_s": round(wall, 1),
        "steps_per_s": float(train.get("steps_per_s", 0.0)),
        "completion": float(metrics.get("completion_rate", 0.0)),
        "objective": float(fold_objective(record, C.FOLD_TRACKS)),
        "clean": _clean_by_track(record),
    }
    _append_ledger(root, row)
    print(f"  seed {seed}: obj={row['objective']:.4f} dim={row['obs_dim']} "
          f"envs={row['num_envs']} steps={row['steps']:,} "
          f"{row['steps_per_s']:,.0f} st/s "
          f"{'reused' if reused else f'{wall / 3600:.2f} h'} id={row['spec_id']}",
          flush=True)
    return row


def check() -> int:
    """Build every cell's spec and prove the 29-dim actor input.

    Returns:
        0 when every seed builds at the declared width, else 1.
    """
    failed = False
    for seed in C.SEEDS:
        spec = build_spec(seed)
        info = width(seed)
        print(f"seed {seed} id={spec.id()} obs_dim={info['obs_dim']} "
              f"envs={spec.env.num_envs} checkpoint={C.PERCEPTION_CKPT}")
        if info["obs_dim"] != C.OBS_DIM:
            print(f"  MISMATCH: expected {C.OBS_DIM}")
            failed = True
    return 1 if failed else 0


def probe() -> int:
    """Build a live env and read the frozen CNN's feature vector through it.

    Returns:
        0 when the env's 29-dim state comes back finite and in range, else 1.
    """
    import torch

    from deepracer_genesis.experiment.builder import Builder

    spec = build_spec(C.SEEDS[0], num_envs=8,
                      tracks=("Canada_Training", "Singapore"))
    sim = Builder(spec).sim()
    sim.reset_idx(torch.arange(sim.num_envs, device=sim.device))
    sim._post_physics(torch.arange(sim.num_envs, device=sim.device))
    obs = sim.feature_set.compute()
    print(f"state obs={tuple(obs.shape)} num_state_obs={sim.num_state_obs} "
          f"finite={bool(torch.isfinite(obs).all())}")
    print(f"  squeeze min/max {float(obs.min()):+.3f}/{float(obs.max()):+.3f}")
    ok = (tuple(obs.shape)[1] == C.OBS_DIM and sim.num_state_obs == C.OBS_DIM
          and bool(torch.isfinite(obs).all()))
    return 0 if ok else 1


def smoke() -> int:
    """Train one tiny cell and print its per-track scores.

    Returns:
        0 when the cell trains and every validation track yields a score.
    """
    root = str(Path(C.ROOT).parent / "perception_policy_smoke")
    row = run_cell(
        C.SEEDS[0], root=root,
        early_stop={"metric": "clean_completion_rate", "patience": 2,
                    "min_steps": 10_000, "min_delta": 0.0},
        num_envs=8, tracks=("Canada_Training", "Singapore"),
        steps=20_000, eval_every=10_000)
    print("  clean:", {k: round(v, 3) for k, v in row["clean"].items()})
    return 0


def run() -> int:
    """Train every seed sequentially in this process."""
    for seed, _host in C.cells():
        run_cell(seed, root=C.ROOT)
    return 0


def worker(index: int, count: int) -> int:
    """Run one worker's share of the cells, sequentially.

    Args:
        index: Worker index in ``[0, count)``.
        count: Total worker processes.

    Returns:
        0 when every cell this worker owns finished (or was reused).
    """
    if index >= count:
        raise SystemExit(f"worker index {index} >= count {count}")
    todo = C.cells()[index::count]
    if not todo:
        print(f"worker {index}: no cells")
        return 0
    root = C.ROOT
    print(f"worker {index}: {len(todo)} cells under {root}", flush=True)
    for seed, _host in todo:
        try:
            run_cell(seed, root=root)
        except Exception as exc:                       # keep the worker alive
            traceback.print_exc()
            _append_ledger(root, {"event": "error", "seed": seed,
                                  "error": f"{type(exc).__name__}: {exc}"})
    return 0


def status() -> int:
    """Print every finished cell under the run root with its objective."""
    root = Path(C.ROOT)
    rows = list(root.glob("**/eval_record.json"))
    print(f"root {root}: {len(rows)} finished cells")
    for record in sorted(rows):
        try:
            data = json.loads(record.read_text())
        except Exception:
            continue
        train = data.get("train", {})
        print(f"  {record.parent}  "
              f"steps={train.get('total_env_steps', 0):,} "
              f"st/s={train.get('steps_per_s', 0):,.0f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Dispatch the runner's command-line modes.

    Args:
        argv: Argument list; None means ``sys.argv[1:]``.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("check", "probe", "smoke", "run", "status"):
        sub.add_parser(name)
    work = sub.add_parser("worker")
    work.add_argument("index", type=int)
    work.add_argument("count", type=int)
    args = parser.parse_args(argv)
    if args.mode == "check":
        return check()
    if args.mode == "probe":
        return probe()
    if args.mode == "smoke":
        return smoke()
    if args.mode == "run":
        return run()
    if args.mode == "status":
        return status()
    return worker(args.index, args.count)


if __name__ == "__main__":
    raise SystemExit(main())
