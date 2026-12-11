"""Single-fold Optuna search over the speed-band reward's constants.

The builder is the campaign's feature pipeline with the campaign-best PPO and
MLP frozen; only the `speed_band` weights and band edges move, and every one of
them is a `reward_params` entry. One fold, two seeds per trial, objective
`clean_completion_rate.v1` on the fold's validation tracks. Every worker runs
its own study and root.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

import constants as C
from deepracer_genesis.envs.rewards import SPEED_BAND_DEFAULTS, speed_band
from deepracer_genesis.experiment import (
    PPO,
    Evaluation,
    FeatureEnvironment,
    RewardShaping,
    VectorPolicy,
    split_hp,
)
from deepracer_genesis.experiment.cv import (
    default_finished_record,
    fold_objective,
    suggest_value,
)
from deepracer_genesis.experiment.rsl_backend import run_rsl


def band_params(hp: Mapping[str, Any]) -> dict[str, float]:
    """Return the preset's parameters from a trial mapping, made feasible.

    The search ranges let `v_hi` and `v_cap` meet at 2.8 m/s, which the preset
    rejects (`v_hi < v_cap` is required). A sample on that boundary is projected
    onto the nearest feasible envelope and the effective values are recorded in
    the trial's attributes, so nothing is silently clamped inside the reward.

    Args:
        hp: Frozen base merged with one trial's sampled values.

    Returns:
        Every name in :data:`~deepracer_genesis.envs.rewards.SPEED_BAND_DEFAULTS`
        mapped to its float value, ordered ``0 < v_lo < v_hi < v_cap``.

    Raises:
        KeyError: If the mapping omits a preset constant.
    """
    p = {name: float(hp[name]) for name in SPEED_BAND_DEFAULTS}
    if p["v_lo"] >= p["v_hi"]:
        p["v_lo"] = p["v_hi"] - C.V_CAP_MIN_TAPER
    if p["v_cap"] <= p["v_hi"]:
        p["v_cap"] = p["v_hi"] + C.V_CAP_MIN_TAPER
    return p


def ppo_kwargs(hp: Mapping[str, Any]) -> dict[str, Any]:
    """Return the trainer kwargs from a trial mapping.

    Args:
        hp: Frozen base merged with one trial's sampled values.

    Returns:
        The PPO/stage kwargs, with every reward constant removed.
    """
    ppo, _mlp, _scales = split_hp(
        {k: v for k, v in hp.items() if k not in SPEED_BAND_DEFAULTS},
        arch_keys=())
    return ppo


def build_spec(hp: Mapping[str, Any], seed: int):
    """Build one cell's feature-MLP spec for this study's single fold.

    Args:
        hp: Frozen base merged with the trial's sampled axis values.
        seed: Training seed for the cell.

    Returns:
        The validated experiment spec, with the fixed condition (direction
        flip plus random start) and the trial's reward constants.
    """
    ppo = ppo_kwargs(hp)
    params = band_params(hp)
    pipe = (
        FeatureEnvironment(
            num_envs=C.NUM_ENVS,
            tracks=C.TRAIN_TRACKS,
            lookahead_k=C.LOOKAHEAD_K,
            random_start=C.RANDOM_START,
            random_direction=C.DIRECTION_FLIP_P,
            control_dt_s=C.CONTROL_DT_S,
        )
        >> VectorPolicy(keys=("state",), mlp=dict(C.FIXED_MLP))
        >> RewardShaping(
            fn=speed_band,
            scales={},
            params=params,
            crash_penalty=C.CRASH_PENALTY,
        )
        >> PPO(**ppo)
        >> Evaluation(real_tracks=C.FOLD_TRACKS, charts=C.CHARTS,
                      keep_dr=(C.DR_KNOB,))
    )
    return pipe.build(seed=seed, total_env_steps=C.STEPS,
                      eval_every_steps=C.EVAL_EVERY, group=C.GROUP,
                      variant=C.DR_NAME, objective=C.OBJECTIVE)


def _clean_by_track(record) -> dict[str, float]:
    """Return the record's per-track clean completion on the validation fold.

    Args:
        record: A finished cell as an ``EvalRecord`` or a parsed
            ``eval_record.json`` dict.

    Returns:
        One ``clean_completion_rate`` per validation track.
    """
    holdout = record.get("holdout") if isinstance(record, Mapping) else record.holdout
    holdout = holdout or {}
    return {t: float(holdout[t]["clean_completion_rate"]) for t in C.FOLD_TRACKS}


@dataclass
class CellResult:
    """One trained and scored cell.

    Attributes:
        seed: Training seed.
        objective: Mean clean completion over the fold.
        clean: Per-track clean completion.
        run_dir: The cell's run directory.
        steps: Env steps actually trained.
        wall_s: Wall clock of the cell.
        reused: True when a finished run directory was scored instead of trained.
    """

    seed: int
    objective: float
    clean: dict[str, float]
    run_dir: str
    steps: int
    wall_s: float
    reused: bool


def run_cell(hp: Mapping[str, Any], seed: int, root: str) -> CellResult:
    """Train one cell (or reuse a finished one) and score it on the fold.

    Args:
        hp: Frozen base merged with the trial's sampled axis values.
        seed: Training seed.
        root: Runs root of this worker.

    Returns:
        The cell's objective, per-track scores and cost.
    """
    spec = build_spec(hp, seed)
    run_dir = spec.run_dir(root)
    record = default_finished_record(run_dir)
    reused = record is not None
    started = time.perf_counter()
    if record is None:
        record = run_rsl(spec, root=str(root), early_stop=C.EARLY_STOP)
    wall = time.perf_counter() - started
    train = record.get("train") if isinstance(record, Mapping) else record.train
    return CellResult(
        seed=seed,
        objective=float(fold_objective(record, C.FOLD_TRACKS)),
        clean=_clean_by_track(record),
        run_dir=run_dir,
        steps=int(train["total_env_steps"]),
        wall_s=wall,
        reused=reused,
    )


def _append_jsonl(path: Path, row: Mapping) -> None:
    """Append one JSON-serialisable row to ``path`` (creating the directory).

    Args:
        path: File to append to.
        row: Row to serialise.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


@dataclass
class SingleFoldHPO:
    """Optuna TPE search over one fold: every trial scores both design seeds.

    Attributes:
        worker: Worker index; selects the root, the sampler seed and the
            seeded control this chain starts from.
        hyperspace: ``{axis: range dict | choices}`` searched axes.
        base_hp: Frozen hyper-parameters merged under every sample.
        n_trials: New trials this process asks Optuna for.
        seeds: Training seeds per trial (the trial score is their mean).
        root: Worker runs root; the SQLite study lives here.
        study_name: Optuna study name (one study per worker root).
        tpe_seed: Sampler seed, shifted per worker so chains differ.
        seeded: Fixed config enqueued first, so each chain starts from a
            deliberately chosen point.
    """

    worker: int = 0
    hyperspace: dict = field(default_factory=lambda: dict(C.SPACE))
    base_hp: dict = field(default_factory=lambda: dict(C.BASE_HP))
    n_trials: int = 1
    seeds: tuple[int, ...] = C.SEEDS
    root: str = field(init=False, default="")
    study_name: str = C.DR_NAME
    tpe_seed: int = field(init=False, default=0)
    seeded: dict = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        """Resolve the per-worker root, sampler seed and seeded control."""
        self.root = C.WORKER_ROOTS[self.worker]
        self.tpe_seed = C.TPE_SEED + C.WORKER_SEED_STRIDE * self.worker
        self.seeded = dict(C.SEEDED_BY_WORKER[self.worker % len(
            C.SEEDED_BY_WORKER)])

    def _storage(self):
        """Return the worker's SQLite storage with a generous lock timeout.

        Returns:
            An Optuna RDBStorage on ``<root>/study.db``.
        """
        import optuna

        Path(self.root).mkdir(parents=True, exist_ok=True)
        return optuna.storages.RDBStorage(
            url=f"sqlite:///{Path(self.root) / 'study.db'}",
            engine_kwargs={"connect_args": {"timeout": 120}})

    def study(self):
        """Create or load this worker's study, enqueuing its seed exactly once.

        Returns:
            The Optuna study (maximise; resume-safe).
        """
        import optuna

        study = optuna.create_study(
            study_name=self.study_name,
            storage=self._storage(),
            direction="maximize",
            sampler=optuna.samplers.TPESampler(
                seed=self.tpe_seed, n_startup_trials=C.TPE_STARTUP_TRIALS),
            load_if_exists=True,
        )
        if not study.trials and not study.user_attrs.get("seeded"):
            study.set_user_attr("seeded", True)
            study.set_user_attr("seeded_patch", dict(self.seeded))
            study.enqueue_trial({**self.base_hp, **self.seeded})
        return study

    def objective(self, trial):
        """Evaluate one trial on both seeds of the single fold.

        Args:
            trial: The Optuna trial holding this sample.

        Returns:
            The mean clean completion over seeds and validation tracks.

        Raises:
            RuntimeError: A cell produced no usable validation objective.
        """
        sampled = {name: suggest_value(trial, name, space)
                   for name, space in self.hyperspace.items()}
        hp = {**self.base_hp, **sampled}
        params = band_params(hp)
        trial.set_user_attr("reward_params", params)
        started = time.perf_counter()
        cells: list[CellResult] = []
        for seed in self.seeds:
            cell = run_cell(hp, seed, self.root)
            if not np.isfinite(cell.objective):
                raise RuntimeError(
                    f"trial {trial.number} seed {seed}: no usable validation "
                    "objective")
            cells.append(cell)
            _append_jsonl(Path(self.root) / "results.jsonl", {
                "worker": self.worker, "trial": trial.number, "seed": seed,
                "objective": cell.objective, "steps": cell.steps,
                "wall_s": cell.wall_s, "reused": cell.reused,
                "reward_params": params, "params": sampled, "hp": hp,
                "run_dir": cell.run_dir,
            })
            print(f"  trial {trial.number} seed {seed}: "
                  f"obj={cell.objective:.4f} steps={cell.steps:,} "
                  f"{'reused' if cell.reused else f'{cell.wall_s:,.0f}s'} "
                  f"({cell.steps / max(cell.wall_s, 1e-9):,.0f} steps/s)",
                  flush=True)
        value = float(np.mean([c.objective for c in cells]))
        per_seed = {str(c.seed): c.objective for c in cells}
        per_track = {t: float(np.mean([c.clean[t] for c in cells]))
                     for t in C.FOLD_TRACKS}
        trial.set_user_attr("per_seed", per_seed)
        trial.set_user_attr("per_track", per_track)
        trial.set_user_attr("run_dirs", [c.run_dir for c in cells])
        trial.set_user_attr("steps", [c.steps for c in cells])
        _append_jsonl(Path(self.root) / "trials.jsonl", {
            "worker": self.worker, "trial": trial.number, "value": value,
            "params": sampled, "hp": hp, "reward_params": params,
            "per_seed": per_seed, "per_track": per_track,
            "run_dirs": [c.run_dir for c in cells],
            "steps": [c.steps for c in cells],
            "wall_s": time.perf_counter() - started, "state": "COMPLETE",
        })
        print(f"trial {trial.number} mean={value:.4f} "
              f"({time.perf_counter() - started:,.0f}s)", flush=True)
        return value

    def tune(self):
        """Run the requested number of new trials on this worker's study.

        Returns:
            The Optuna study after this worker's share of the search.
        """
        study = self.study()
        study.optimize(self.objective, n_trials=self.n_trials,
                       catch=(RuntimeError,))
        return study


def describe_space() -> str:
    """Return a one-line description of the searched axes and their ranges.

    Returns:
        ``axis=[low, high]`` pairs, flagging log-scale axes.
    """
    parts = []
    for name, space in C.SPACE.items():
        log = " (log)" if space.get("log") else ""
        parts.append(f"{name}=[{space['low']}, {space['high']}]{log}")
    return " | ".join(parts)


def status() -> str:
    """Return a block summarising the design, budget and controls.

    Returns:
        Multi-line status string for the launcher log.
    """
    return "\n".join([
        f"group={C.GROUP} | objective={C.OBJECTIVE} "
        f"(mean clean completion over {len(C.FOLD_TRACKS)} validation tracks)",
        f"fold={C.FOLD_INDEX}: train={len(C.TRAIN_TRACKS)} tracks, "
        f"val={len(C.FOLD_TRACKS)} tracks, reserved={list(C.TEST_TRACKS)}",
        f"condition={C.DR_NAME}: direction flip p={C.DIRECTION_FLIP_P}, "
        f"random start={C.RANDOM_START}, everything else nominal",
        f"fixed: MLP {C.FIXED_MLP['hidden']} {C.FIXED_MLP['activation']}, "
        f"PPO={C.PPO_BEST}",
        f"reward: {C.REWARD_FN} (verbatim; crash_penalty={C.CRASH_PENALTY}) "
        f"params={C.REWARD_PARAMS}",
        f"budget: {C.NUM_ENVS} envs, {C.STEPS:,} steps, eval every "
        f"{C.EVAL_EVERY:,}, early stop {C.EARLY_STOP}, charts={C.CHARTS}",
        f"axes: {describe_space()}",
        f"trials={C.OPTUNA_N_TRIALS} over {C.WORKERS} workers "
        f"({C.TRIALS_PER_WORKER}/worker) x seeds={list(C.SEEDS)} "
        f"= {C.OPTUNA_N_TRIALS * len(C.SEEDS)} cells",
        f"seeded points: {C.SEEDED_BY_WORKER}",
    ])


def check() -> int:
    """Build every control's spec for both seeds without touching the GPU.

    Returns:
        0 when every control builds and records the expected envelope.
    """
    for worker, patch in enumerate(C.SEEDED_BY_WORKER):
        hp = {**C.BASE_HP, **patch}
        for seed in C.SEEDS:
            spec = build_spec(hp, seed)
            env = spec.env
            print(f"w{worker} seed {seed} id={spec.id()} "
                  f"v=({env.reward_params['v_lo']}, "
                  f"{env.reward_params['v_hi']}, {env.reward_params['v_cap']}) "
                  f"w_prog={env.reward_params['w_prog']:.3f} "
                  f"w_band={env.reward_params['w_band']:.3f} "
                  f"w_grip={env.reward_params['w_grip']:.3f} "
                  f"dir={Path(spec.run_dir(C.ROOT)).name}")
    return 0


def smoke() -> int:
    """Train one tiny cell end to end, proving the builder and the record path.

    Overrides the run constants at runtime only (8 envs, 20k steps, two training
    tracks, three validation tracks) and writes under the scratch root, so a
    smoke never touches the study's run tree.

    Returns:
        0 when the cell trains and every validation track yields a score.
    """
    C.NUM_ENVS = 8
    C.STEPS = 20_000
    C.EVAL_EVERY = 10_000
    C.EARLY_STOP = {"metric": "clean_completion_rate", "patience": 2,
                    "min_steps": 10_000, "min_delta": 0.0}
    C.TRAIN_TRACKS = ("Canada_Training", "Singapore")
    C.FOLD_TRACKS = ("Canada_Training", "Singapore", "2022_may_open")
    root = str(Path(C.ROOT).parent / "reward_speed_hpo_smoke")
    for patch in C.SEEDED_BY_WORKER[:2]:
        cell = run_cell({**C.BASE_HP, **patch}, C.SEEDS[0], root)
        print(f"smoke band={band_params({**C.BASE_HP, **patch})} "
              f"obj={cell.objective:.3f} steps={cell.steps:,} "
              f"wall={cell.wall_s:,.0f}s dir={cell.run_dir}")
        print("  clean:", {k: round(v, 3) for k, v in cell.clean.items()})
    return 0


def main(argv: list[str] | None = None) -> int:
    """Launch one worker of the search.

    Args:
        argv: CLI args: ``worker <index> [trials]``, ``check``, ``smoke`` or
            ``status``.

    Returns:
        Process exit code.
    """
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    mode = argv[0] if argv else "status"
    print(status(), flush=True)
    if mode == "status":
        return 0
    if mode == "check":
        return check()
    if mode == "smoke":
        return smoke()
    if mode != "worker":
        print(f"unknown mode {mode!r}: use worker <index> [trials] | check | "
              "smoke | status")
        return 2
    index = int(argv[1]) if len(argv) > 1 else 0
    trials = int(argv[2]) if len(argv) > 2 else C.TRIALS_PER_WORKER
    print(f"worker {index} -> {C.WORKER_ROOTS[index]}, {trials} trials, "
          f"tpe_seed={C.TPE_SEED + C.WORKER_SEED_STRIDE * index}", flush=True)
    study = SingleFoldHPO(worker=index, n_trials=trials).tune()
    print(f"worker {index} done: {len(study.trials)} trials in its study",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
