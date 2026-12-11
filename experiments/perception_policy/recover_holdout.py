"""Recover a finished cell's holdout by re-evaluating its ``model.pt``.

The inline holdout builds a second simulator beside the training one; at 352
camera envs that extra context exhausted the 4060 Ti (a CUDA OOM aborts the
process, which no Python guard can catch) after training had already saved
``model.pt``. This script rebuilds the same spec, rebuilds the actor from the
checkpoint (deterministic forward, bit-identical to the runner's inference
policy), runs the 12-track holdout alone in a fresh process and writes the
cell's ``eval_record.json``.

Usage::

    python recover_holdout.py <run_dir> --envs 352 --steps 5947392 --wall 2399
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import time
from pathlib import Path

import torch
from tensordict import TensorDict
from torch import nn

import runner as R


def load_actor(checkpoint: str, *, obs_dim: int, hidden: tuple[int, ...],
               activation: str) -> nn.Module:
    """Rebuild the deterministic actor/normalizer graph from a runner save.

    Args:
        checkpoint: Path to the cell's ``model.pt``.
        obs_dim: Feature width the actor reads.
        hidden: Actor hidden widths.
        activation: Actor activation name.

    Returns:
        A module mapping ``(N, obs_dim)`` raw features to ``(N, 2)`` actions,
        with the observation normalizer folded in.

    Raises:
        KeyError: If the payload carries no ``actor_state_dict``.
    """
    from rsl_rl.models import MLPModel

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "actor_state_dict" not in payload:
        raise KeyError(f"{checkpoint} has no actor_state_dict")
    obs = TensorDict({"state": torch.zeros(1, obs_dim)}, batch_size=[1])
    model = MLPModel(obs, {"actor": ["state"], "critic": ["state"]}, "actor", 2,
                     hidden_dims=list(hidden), activation=activation,
                     obs_normalization=True,
                     distribution_cfg={"class_name": "GaussianDistribution",
                                       "init_std": 1.0})
    model.load_state_dict(payload["actor_state_dict"], strict=True)
    model.eval()

    class _Actor(nn.Module):
        """state (N, obs_dim) in -> deterministic action (N, 2)."""

        def __init__(self, m: MLPModel) -> None:
            super().__init__()
            self.normalizer = copy.deepcopy(m.obs_normalizer)
            self.mlp = copy.deepcopy(m.mlp)
            self.head = m.distribution.as_deterministic_output_module()

        def forward(self, state: torch.Tensor) -> torch.Tensor:
            return self.head(self.mlp(self.normalizer(state)))

    actor = _Actor(model).eval()
    with torch.no_grad():
        sample = torch.rand(1, obs_dim)
        reference = model(TensorDict({"state": sample}, batch_size=[1]))
        if not torch.equal(reference, actor(sample)):
            raise RuntimeError("recovered actor diverges from MLPModel forward")
    return actor.to("cuda")


def main(argv: list[str] | None = None) -> int:
    """Run the holdout for one cell and write its ``eval_record.json``.

    Args:
        argv: ``run_dir`` plus ``--envs/--steps/--wall/--fps`` overrides.

    Returns:
        0 when the record carries all 12 holdout tracks, else 1.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    parser.add_argument("--envs", type=int, default=352)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--wall", type=float, required=True)
    parser.add_argument("--fps", type=float, default=0.0)
    args = parser.parse_args(argv)

    from deepracer_genesis.experiment.evaluator import EvalRecord
    try:
        from deepracer_genesis.experiment.evaluator import episode_guard_block
    except ImportError:      # a host whose genesis predates the lap-target block
        def episode_guard_block(spec, holdout=None):
            """Return an empty guard block when the library has no lap target."""
            return {}
    from deepracer_genesis.experiment.rsl_backend import (
        _eval_conditions,
        _holdout_eval,
        _onboard_feature_caps,
    )

    run_dir = Path(args.run_dir)
    spec = R.build_spec(_seed_of(run_dir), num_envs=args.envs)
    checkpoint = run_dir / "model.pt"
    actor = load_actor(str(checkpoint), obs_dim=R.C.OBS_DIM,
                       hidden=tuple(R.C.FIXED_MLP["hidden"]),
                       activation=R.C.FIXED_MLP["activation"])

    def policy(td: TensorDict) -> torch.Tensor:
        """Map the env's obs TensorDict to a deterministic action."""
        return actor(td["state"].float())

    started = time.perf_counter()
    holdout = _holdout_eval(spec, policy, None, str(run_dir), args.steps)
    elapsed = time.perf_counter() - started
    print(f"holdout: {len(holdout)} tracks in {elapsed / 60:.1f} min")

    previous = {}
    record_path = run_dir / "eval_record.json"
    if record_path.exists():
        previous = json.loads(record_path.read_text())
    record = EvalRecord(
        spec_id=spec.id(), spec=spec.to_dict(), seed=spec.seed,
        group=spec.group, variant=spec.variant,
        metrics=previous.get("metrics", {}),
        eval_history=previous.get("eval_history", []),
        holdout=holdout,
        onboard_feature_caps=previous.get("onboard_feature_caps", {}),
        determinism=previous.get("determinism", {}),
        eval_conditions=_eval_conditions(spec),
        episode_guard=episode_guard_block(spec, holdout),
        train={"wall_clock_s": args.wall, "total_env_steps": args.steps,
               "steps_per_s": args.fps or round(args.steps / max(args.wall, 1e-9), 1),
               "checkpoint": str(checkpoint), "backend": "rsl_rl",
               "early_stopped": True,
               "recovered_holdout": True,
               "recovery": ("inline holdout OOMed on the training sim's VRAM; "
                            "re-evaluated in a fresh process from model.pt"),
               "recovery_wall_s": round(elapsed, 1)},
    )
    record.save(str(run_dir))
    gc.collect()
    torch.cuda.empty_cache()
    print(f"record: {record_path} tracks={len(holdout)}")
    return 0 if len(holdout) == len(R.C.FOLD_TRACKS) else 1


def _seed_of(run_dir: Path) -> int:
    """Return the training seed encoded in a run directory's name.

    Args:
        run_dir: ``<variant>-<seed>-<spec id>``.

    Returns:
        The seed as an int.
    """
    return int(run_dir.name.split("-")[-2])


if __name__ == "__main__":
    raise SystemExit(main())
