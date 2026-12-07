"""K-fold track cross-validation for the DR round.

Folds split TRACKS (track generalization); seeds split TRAINING RUNS (training
variance) -- the two are never conflated (experiment-protocol reference). The
fixed evaluation tracks and the printed car tracks stay out of the CV pool and
out of every fold, so they can never influence hyper-parameter selection; they
are read once, in ``refit``, after the config is frozen.

Two pieces compose the loop (owner review 2026-11-27: the K-fold protocol and
the HPO search are separate concerns): :class:`KFoldExperiment` plans, runs
and refits conditions x folds x seeds at one frozen hp config and owns the
leak guards and the JSONL ledger; :class:`HPOSearch` wraps ONE such experiment
in an Optuna study -- TPESampler + HyperbandPruner over the folds, persisted
to ``<root>/study.db``. One trial draws one config and evaluates every fold
with ``trial_seeds`` (one seed per fold by default); the study's winner is
refit through the experiment with the full ``seeds``. Validation folds come
from ``sklearn.model_selection.KFold`` (seeded shuffle); there is no
hand-rolled split and no in-house grid/random search.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import numpy as np
import optuna
from sklearn.model_selection import KFold

from deepracer_genesis.datasets.splits import ORIGINAL_TRACKS, PRINTED_TRACKS

# config is a top-level module in the notebooks (experiments/scripts on
# sys.path) but a sub-module when the package is imported as
# experiments.dr_optimization (tests); support both import modes.
try:
    from config import HOLDOUT_TRACKS, OPTUNA_N_TRIALS, OPTUNA_TRIAL_SEEDS
except ImportError:  # pragma: no cover - exercised by the package-mode import
    from experiments.scripts.config import (
        HOLDOUT_TRACKS, OPTUNA_N_TRIALS, OPTUNA_TRIAL_SEEDS,
    )
from .metrics import _holdout_completions, _track_completions
from .runner import _finished
from .settings import ABLATION_STEPS, EARLY_STOP, SEEDS

__all__ = [
    "HOLDOUT_TRACKS",
    "usable_tracks",
    "build_folds",
    "assert_no_reserved_tracks",
    "KFoldExperiment",
    "HPOSearch",
    "dr_ablation",
]

# ``steps`` is a budget, not a hyper-parameter: it is fixed across every arm so
# the comparison is at equal budget, and must never enter the search space.
_BUDGET_KEYS = frozenset({"steps"})
_OBJECTIVES = ("clean_completion", "completion")


def usable_tracks(all_tracks=ORIGINAL_TRACKS) -> tuple[str, ...]:
    """Return the CV pool: ``all_tracks`` minus every reserved track.

    Fixes the pseudo-code's ``all_tracks - real_world``: the physical car tracks
    (``PRINTED_TRACKS``, the proposal's "real world") AND the four fixed sim
    evaluation tracks (``HOLDOUT_TRACKS``) are both removed, in input order.

    Args:
        all_tracks: Candidate track names; defaults to the curated originals.

    Returns:
        The pool a K-fold split may train and validate on, never a reserved one.
    """
    reserved = set(PRINTED_TRACKS) | set(HOLDOUT_TRACKS)
    return tuple(t for t in all_tracks if t not in reserved)


def assert_no_reserved_tracks(pool, folds=()) -> None:
    """Raise if the pool or any fold touches a printed or fixed-eval track.

    Args:
        pool: Track names offered to the CV split.
        folds: Validation folds to check as well (each an iterable of names).

    Raises:
        ValueError: A reserved track appears in the pool or in a fold.
    """
    reserved = set(PRINTED_TRACKS) | set(HOLDOUT_TRACKS)
    bad = reserved & set(pool)
    if bad:
        raise ValueError(f"CV pool contains reserved tracks: {sorted(bad)}")
    for i, fold in enumerate(folds):
        bad = reserved & set(fold)
        if bad:
            raise ValueError(f"fold {i} contains reserved tracks: {sorted(bad)}")


def build_folds(pool, n_splits: int = 5, seed: int = 0) -> tuple[tuple[str, ...], ...]:
    """Split ``pool`` into ``n_splits`` balanced validation folds with sklearn.

    ``sklearn.model_selection.KFold(n_splits, shuffle=True, random_state=seed)``
    over the pool's indices: one seeded permutation, then ``n_splits``
    contiguous validation blocks. Shuffling is required (the curated track
    order is not a random draw) and the seed fixes the permutation, so the
    folds are reproducible. Each track is validated exactly once; training
    tracks for a fold are the pool minus it.

    Args:
        pool: Track names; must exclude printed and fixed-eval tracks, no dupes.
        n_splits: Number of folds K (2 <= K <= len(pool)).
        seed: sklearn ``random_state``; change it to redraw the split.

    Returns:
        K tuples of validation track names, each sorted for deterministic run ids.

    Raises:
        ValueError: K out of range, empty/duplicate pool, or a reserved track.
    """
    pool = tuple(pool)
    if not pool:
        raise ValueError("pool is empty")
    if len(set(pool)) != len(pool):
        seen: set[str] = set()
        dupes = sorted({t for t in pool if t in seen or seen.add(t)})
        raise ValueError(f"pool contains duplicate track names: {dupes}")
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}")
    if n_splits > len(pool):
        raise ValueError(f"n_splits ({n_splits}) exceeds pool size ({len(pool)})")
    assert_no_reserved_tracks(pool)
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = tuple(tuple(sorted(pool[i] for i in val))
                  for _, val in kfold.split(np.arange(len(pool)).reshape(-1, 1)))
    assert_no_reserved_tracks(pool, folds)
    flat = [t for f in folds for t in f]
    if sorted(flat) != sorted(pool):
        missing = sorted(set(pool) - set(flat))
        extra = sorted(set(flat) - set(pool))
        raise ValueError(
            f"folds do not partition the pool (missing={missing}, extra={extra})"
        )
    sizes = [len(f) for f in folds]
    if max(sizes) - min(sizes) > 1:
        raise ValueError(f"folds differ by more than one track: sizes {sizes}")
    return folds


def _objective_value(record, objective: str) -> float | None:
    """Read the mean per-track validation objective from a run record.

    Args:
        record: An EvalRecord or a dict with a ``holdout`` per-track mapping.
        objective: ``clean_completion`` (clean-first) or ``completion`` (plain).

    Returns:
        The mean over the record's holdout tracks, or None when absent.
    """
    if isinstance(record, dict):
        holdout = record.get("holdout") or {}
    else:
        holdout = getattr(record, "holdout", None) or {}
    if objective == "clean_completion":
        vals, _ = _holdout_completions(holdout)
    else:
        vals = _track_completions(holdout)
    return float(np.mean(vals)) if vals else None


def _read_record(run_dir: str):
    """Load a finished cell's eval_record.json, or None when unreadable.

    Args:
        run_dir: The cell's run directory.

    Returns:
        The parsed record dict, or None if the file is missing/corrupt.
    """
    path = Path(run_dir) / "eval_record.json"
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _suggest(trial, name: str, spec):
    """Draw one hyper-parameter: a typed range dict or categorical choices.

    Args:
        trial: The Optuna trial drawing the value.
        name: Hyper-parameter name.
        spec: ``{"type": "float"|"int", "low": ..., "high": ..., "log": bool}``
            for a range, or an iterable of categorical choices (a tuple).

    Returns:
        The suggested value, via suggest_float/suggest_int or
        suggest_categorical.
    """
    if isinstance(spec, dict) and spec.get("type") in ("float", "int"):
        fn = trial.suggest_float if spec["type"] == "float" else trial.suggest_int
        return fn(name, spec["low"], spec["high"], log=spec.get("log", False))
    return trial.suggest_categorical(name, list(spec))


@dataclass
class KFoldExperiment:
    """K-fold CV of one frozen hp config over tracks, seeds for run variance.

    Plans conditions x folds x seeds at the single frozen ``base_hp``; run()
    never tunes (the Optuna search lives in :class:`HPOSearch`) and refit()
    retrains a winner on the full pool, evaluating only on ``holdout_tracks``.
    The experiment overrides each spec's ``eval.real_tracks`` (fold tracks for
    CV, holdout for refit) so reserved tracks can never leak into selection.

    Attributes:
        pool: CV track pool; must exclude printed and fixed-eval tracks.
        conditions: DR cells (Condition or any object with .name and .stages()).
        builder: (condition, seed, hp, train_tracks, steps, eval_every) -> spec.
        run_fn: (spec, root) -> record; trains and evaluates one spec.
        root: Output root; run dirs are spec.run_dir(root) (genesis layout), ledger root/kfold_ledger.jsonl.
        folds: Validation folds; auto-built from pool when None.
        n_splits: K used when folds is auto-built.
        fold_seed: Hash seed used when folds is auto-built; also HPOSearch's TPE seed.
        base_hp: Frozen hp for every planned cell (the front's config).
        seeds: Training seeds, replicated identically in every condition.
        steps: Fixed env-step budget per cell (never a hyper-parameter).
        eval_every: In-loop eval cadence in env steps.
        early_stop: Plateau rule exposed for the caller to bind into run_fn.
        objective: Validation objective key ('clean_completion' or 'completion').
        holdout_tracks: Fixed final-eval tracks, read only in refit.
    """

    pool: tuple[str, ...]
    conditions: tuple
    builder: Callable
    run_fn: Callable
    root: str
    folds: tuple[tuple[str, ...], ...] | None = None
    n_splits: int = 5
    fold_seed: int = 0
    base_hp: dict = field(default_factory=dict)
    seeds: tuple[int, ...] = SEEDS
    steps: int = ABLATION_STEPS
    eval_every: int = ABLATION_STEPS // 6
    early_stop: dict | None = field(default_factory=lambda: dict(EARLY_STOP))
    objective: str = "clean_completion"
    holdout_tracks: tuple[str, ...] = HOLDOUT_TRACKS

    def __post_init__(self):
        """Validate the pool, folds, conditions and frozen budget up front."""
        self.pool = tuple(self.pool)
        self.conditions = tuple(self.conditions)
        self.seeds = tuple(self.seeds)
        self.holdout_tracks = tuple(self.holdout_tracks)
        self.base_hp = dict(self.base_hp)
        assert_no_reserved_tracks(self.pool)
        if set(self.holdout_tracks) & set(self.pool):
            raise ValueError("holdout_tracks must be disjoint from the CV pool")
        if not self.conditions:
            raise ValueError("conditions is empty")
        names = [getattr(c, "name", None) for c in self.conditions]
        if any(n is None for n in names) or len(set(names)) != len(names):
            raise ValueError("each condition needs a unique .name")
        if any(not callable(getattr(c, "stages", None)) for c in self.conditions):
            raise ValueError("each condition needs a callable .stages()")
        if not self.seeds:
            raise ValueError("seeds is empty")
        if self.steps <= 0 or self.eval_every < 0:
            raise ValueError("steps must be > 0 and eval_every >= 0")
        if self.objective not in _OBJECTIVES:
            raise ValueError(f"objective must be one of {_OBJECTIVES}")
        if self.folds is None:
            self.folds = build_folds(self.pool, self.n_splits, self.fold_seed)
        else:
            self.folds = tuple(tuple(f) for f in self.folds)
            self._validate_folds()

    def _validate_folds(self) -> None:
        """Check supplied folds are disjoint, cover the pool once, hold no reserved track."""
        assert self.folds is not None
        assert_no_reserved_tracks(self.pool, self.folds)
        flat = [t for f in self.folds for t in f]
        if len(set(flat)) != len(flat):
            raise ValueError("folds overlap: a track appears in more than one fold")
        if set(flat) != set(self.pool):
            raise ValueError("folds must cover the pool exactly (every track validated once)")
        if len(self.folds) < 2:
            raise ValueError("need at least 2 folds")

    def _train_tracks(self, fold: tuple[str, ...]) -> tuple[str, ...]:
        """Return the pool minus one validation fold, in pool order.

        Args:
            fold: The validation tracks held out for this cell.

        Returns:
            The training tracks for the cell.
        """
        held = set(fold)
        return tuple(t for t in self.pool if t not in held)

    def _build_spec(self, condition, seed: int, hp: dict,
                    train_tracks: tuple[str, ...], eval_tracks: tuple[str, ...]):
        """Build a spec via the builder, pin its eval tracks, and guard the pool.

        Args:
            condition: The DR cell being built.
            seed: Training seed.
            hp: Frozen or sampled hyper-parameters.
            train_tracks: Tracks the env trains on (pool minus fold, or full pool).
            eval_tracks: Tracks to evaluate on (the fold for CV, holdout for refit).

        Returns:
            The validated ExperimentSpec with eval.real_tracks pinned.

        Raises:
            ValueError: The builder's env trains on a reserved or out-of-pool track.
        """
        spec = self.builder(condition, seed, dict(hp), tuple(train_tracks),
                            self.steps, self.eval_every)
        env_tracks = set(getattr(spec.env, "tracks", ()) or ())
        reserved = set(PRINTED_TRACKS) | set(self.holdout_tracks)
        leak = env_tracks & reserved
        if leak:
            raise ValueError(f"builder trains on reserved tracks: {sorted(leak)}")
        if not env_tracks <= set(self.pool):
            raise ValueError("builder trains on tracks outside the CV pool")
        return replace(spec, eval=replace(spec.eval, real_tracks=tuple(eval_tracks)))

    def _cells(self):
        """Yield (row, spec) for every frozen-config cell.

        Yields:
            Tuples of a JSON-able row dict and its ExperimentSpec; a builder
            failure yields a 'blocked' row with spec None.
        """
        assert self.folds is not None
        hp = dict(self.base_hp)
        for condition in self.conditions:
            for fi, fold in enumerate(self.folds):
                for seed in self.seeds:
                    yield from self._one_cell(condition, seed, hp, fi, fold, None)

    def _one_cell(self, condition, seed, hp, fi, fold, ci):
        """Build one CV cell's row and spec, marking builder failures blocked.

        Args:
            condition: The DR cell.
            seed: Training seed.
            hp: Hyper-parameters for the cell.
            fi: Fold index.
            fold: Validation tracks for the fold.
            ci: Config index (None for the frozen-config grid).

        Yields:
            A single (row, spec) pair; spec is None when blocked.
        """
        train = self._train_tracks(fold)
        row = {
            "mode": "cv", "condition": condition.name, "config": ci, "hp": dict(hp),
            "fold": fi, "seed": seed, "train_tracks": train, "val_tracks": tuple(fold),
            "steps": self.steps, "status": "planned",
        }
        try:
            spec = self._build_spec(condition, seed, hp, train, fold)
        except Exception as e:  # noqa: BLE001 - a blocked cell must not kill the plan
            row.update(status="blocked", reason=f"{type(e).__name__}: {str(e)[:300]}")
            yield row, None
            return
        row.update(spec_id=spec.id(), run_dir=spec.run_dir(self.root))
        yield row, spec

    def plan(self) -> list[dict]:
        """Return the dry-run grid plan without training.

        Returns:
            One row per condition x fold x seed with spec_id and run_dir
            (status 'planned' or 'blocked').
        """
        return [row for row, _ in self._cells()]

    def _ledger(self, row: dict) -> None:
        """Append one outcome row to the JSONL ledger under root.

        Args:
            row: The outcome dict to record (must be JSON-serializable).
        """
        Path(self.root).mkdir(parents=True, exist_ok=True)
        with open(Path(self.root) / "kfold_ledger.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")

    def run(self, dry_run: bool = True) -> list[dict]:
        """Execute the frozen-config plan, resuming finished cells by spec id.

        Never tunes: the Optuna search lives in :class:`HPOSearch`, and its
        winner is applied afterwards through :meth:`refit`.

        Args:
            dry_run: True returns the plan without training (the safe default).

        Returns:
            One outcome row per cell with status planned/done/skipped/blocked or
            an exception name; CV rows carry the validation ``objective``.
        """
        if dry_run:
            return self.plan()
        outcomes = []
        for row, spec in self._cells():
            if row["status"] == "blocked" or spec is None:
                self._ledger(row)
                outcomes.append(row)
                continue
            run_dir = row["run_dir"]
            if _finished(run_dir):
                row["status"] = "skipped"
                row["objective"] = _objective_value(_read_record(run_dir), self.objective)
                self._ledger(row)
                outcomes.append(row)
                continue
            try:
                record = self.run_fn(spec, self.root)
                row["status"] = "done"
                row["objective"] = _objective_value(record, self.objective)
            except Exception as e:  # noqa: BLE001 - record the failure, keep going
                row["status"] = type(e).__name__
                row["reason"] = str(e)[:2000]
            self._ledger(row)
            outcomes.append(row)
        return outcomes

    def refit(self, best_hp: dict, *, dry_run: bool = False) -> list[dict]:
        """Retrain on the full pool and evaluate ONLY on the fixed holdout tracks.

        Args:
            best_hp: The frozen hyper-parameters (the Optuna study's winner
                merged over base_hp, or the front's frozen config).
            dry_run: True returns the refit plan without training.

        Returns:
            One outcome row per condition x seed, evaluated on holdout_tracks.
        """
        outcomes = []
        for condition in self.conditions:
            for seed in self.seeds:
                row = {"mode": "refit", "condition": condition.name, "config": None,
                       "hp": dict(best_hp), "fold": None, "seed": seed,
                       "train_tracks": self.pool, "val_tracks": self.holdout_tracks,
                       "steps": self.steps, "status": "planned"}
                try:
                    spec = self._build_spec(condition, seed, best_hp,
                                            self.pool, self.holdout_tracks)
                except Exception as e:  # noqa: BLE001
                    row.update(status="blocked", reason=f"{type(e).__name__}: {str(e)[:300]}")
                    self._ledger(row)
                    outcomes.append(row)
                    continue
                row.update(spec_id=spec.id(), run_dir=spec.run_dir(self.root))
                if dry_run:
                    outcomes.append(row)
                    continue
                if _finished(row["run_dir"]):
                    row["status"] = "skipped"
                    row["objective"] = _objective_value(_read_record(row["run_dir"]), self.objective)
                    self._ledger(row)
                    outcomes.append(row)
                    continue
                try:
                    record = self.run_fn(spec, self.root)
                    row["status"] = "done"
                    row["objective"] = _objective_value(record, self.objective)
                except Exception as e:  # noqa: BLE001
                    row["status"] = type(e).__name__
                    row["reason"] = str(e)[:2000]
                self._ledger(row)
                outcomes.append(row)
        return outcomes


@dataclass
class HPOSearch:
    """Optuna TPE + Hyperband search over ONE KFoldExperiment's hyperspace.

    Each trial draws one config and evaluates every fold with ``trial_seeds``
    (one seed per fold by default, the hpo_prelim policy); Hyperband prunes on
    the running fold mean. The persisted study is the selector: ``best_params``
    is the winner, refit afterwards through the experiment with its full seeds.

    Attributes:
        experiment: The KFoldExperiment to search; exactly one condition.
        hyperspace: Search space dict[str, tuple | range dict]; ``steps`` rejected.
        n_trials: Optuna trials per study.
        trial_seeds: Seeds per fold during the search; the winner is refit with
            the experiment's full ``seeds``.
        study_name: Optuna study name; defaults to the condition name.
        storage: Optuna storage URL; defaults to sqlite:///<root>/study.db.
    """

    experiment: KFoldExperiment
    hyperspace: dict
    n_trials: int = OPTUNA_N_TRIALS
    trial_seeds: tuple[int, ...] = OPTUNA_TRIAL_SEEDS
    study_name: str | None = None
    storage: str | None = None

    def __post_init__(self):
        """Validate the wrapped experiment, the trial budget and the space."""
        if not isinstance(self.experiment, KFoldExperiment):
            raise TypeError("experiment must be a KFoldExperiment")
        if len(self.experiment.conditions) != 1:
            raise ValueError("HPOSearch searches hp for a single condition; pass one")
        self.trial_seeds = tuple(self.trial_seeds)
        self.hyperspace = {
            k: (dict(v) if isinstance(v, dict) else tuple(v))
            for k, v in dict(self.hyperspace).items()
        }
        if self.n_trials < 1:
            raise ValueError(f"n_trials must be >= 1, got {self.n_trials}")
        if not self.trial_seeds:
            raise ValueError("trial_seeds is empty")
        bad = _BUDGET_KEYS & set(self.hyperspace)
        if bad:
            raise ValueError(f"budget keys cannot be hyper-parameters: {sorted(bad)}")
        for k, v in self.hyperspace.items():
            if isinstance(v, dict):
                if v.get("type") not in ("float", "int") or "low" not in v or "high" not in v:
                    raise ValueError(
                        f"hyperspace[{k!r}] range spec needs type float/int and low/high")
            elif len(v) == 0:
                raise ValueError("hyperspace values must be non-empty")

    def plan(self) -> list[dict]:
        """Return the dry-run search plan without creating a study.

        Returns:
            A single descriptive Optuna row (mode/condition/n_trials/status)
            instead of a cell grid.
        """
        return [{"mode": "optuna", "condition": self.experiment.conditions[0].name,
                 "n_trials": self.n_trials, "status": "planned"}]

    def tune(self) -> optuna.Study:
        """Run the Optuna search for the single condition over every fold.

        One trial draws one config and evaluates every fold with
        ``trial_seeds`` (one seed per fold by default); the running fold mean
        is reported after each fold and Hyperband may prune the trial early.
        The frozen ``base_hp`` restricted to the search keys is enqueued as
        trial 0 of a fresh study; an existing study is resumed as-is
        (``load_if_exists``), so the baseline is never enqueued twice.

        Returns:
            The Optuna study (direction maximize; resume-safe via load_if_exists).
        """
        exp = self.experiment
        assert exp.folds is not None
        folds = exp.folds
        condition = exp.conditions[0]
        storage = self.storage
        if storage is None:
            Path(exp.root).mkdir(parents=True, exist_ok=True)
            storage = f"sqlite:///{Path(exp.root) / 'study.db'}"
        study = optuna.create_study(
            study_name=self.study_name or condition.name,
            storage=storage,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=exp.fold_seed),
            pruner=optuna.pruners.HyperbandPruner(
                min_resource=1, max_resource=len(folds), reduction_factor=3),
            load_if_exists=True,
        )
        # Enqueue the frozen baseline restricted to the search keys. Optuna
        # rejects a fixed value outside the declared choices/range (it would
        # abort the study), so a key is enqueued only where the space admits it.
        baseline = {}
        for k, spec in self.hyperspace.items():
            if k not in exp.base_hp:
                continue
            v = exp.base_hp[k]
            if isinstance(spec, dict):
                ok = spec["low"] <= v <= spec["high"] and (
                    spec["type"] != "int" or isinstance(v, int))
            else:
                ok = v in spec
            if ok:
                baseline[k] = v
        if not study.trials and not study.user_attrs.get("baseline_enqueued"):
            study.set_user_attr("baseline_enqueued", True)
            study.set_user_attr("baseline", baseline)
            study.enqueue_trial(baseline)

        def objective(trial):
            """Evaluate one sampled config on every fold; prune on fold means."""
            suggested = {name: _suggest(trial, name, spec)
                         for name, spec in self.hyperspace.items()}
            hp = {**exp.base_hp, **suggested}
            fold_means = []
            for fi, fold in enumerate(folds):
                vals = []
                for seed in self.trial_seeds:
                    spec = exp._build_spec(condition, seed, hp,
                                           exp._train_tracks(fold), fold)
                    run_dir = spec.run_dir(exp.root)
                    if _finished(run_dir):
                        record = _read_record(run_dir)
                    else:
                        record = exp.run_fn(spec, exp.root)
                    val = _objective_value(record, exp.objective)
                    if val is None:
                        raise RuntimeError(
                            f"trial {trial.number} fold {fi} seed {seed}: "
                            "no usable validation objective")
                    vals.append(val)
                fold_means.append(float(np.mean(vals)))
                trial.report(float(np.mean(fold_means)), fi)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            return float(np.mean(fold_means))

        # A failed training run marks the trial FAILED and the search moves on
        # (hpo_prelim policy); builder/leak ValueErrors still surface.
        study.optimize(objective, n_trials=self.n_trials, catch=(RuntimeError,))
        return study


def dr_ablation(drs, build_experiment, *, dry_run: bool = True, **kwargs) -> list[dict]:
    """Run one K-fold experiment per DR cell, passing each single dr to the builder.

    Fixes the pseudo-code's ``build_experiment(drs)`` bug: the builder receives
    the individual ``dr``, never the whole list.

    Args:
        drs: Iterable of DR cells (each with a .name).
        build_experiment: (dr, **kwargs) -> KFoldExperiment for that cell.
        dry_run: True plans without training (the safe default).
        **kwargs: Forwarded verbatim to build_experiment.

    Returns:
        One row per dr with name, status, cell count and artifact run dirs.
    """
    rows = []
    known = {"planned", "done", "skipped", "blocked", "n/a"}
    for dr in drs:
        experiment = build_experiment(dr, **kwargs)
        outcomes = experiment.run(dry_run=dry_run)
        statuses = [o.get("status") for o in outcomes]
        if any(s not in known for s in statuses):
            status = "error"
        elif dry_run:
            status = "planned"
        else:
            status = "done"
        rows.append({
            "name": getattr(dr, "name", str(dr)),
            "status": status,
            "n_cells": len(outcomes),
            "blocked": sum(s == "blocked" for s in statuses),
            "artifacts": sorted({o["run_dir"] for o in outcomes if o.get("run_dir")}),
        })
    return rows
