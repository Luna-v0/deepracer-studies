"""CPU tests for dr_optimization.kfold: folds, the Optuna search, dr_ablation, resume.

No GPU training: a fake dataclass spec + fake run_fn exercise the plan/run/
refit logic of KFoldExperiment and the tune() study of HPOSearch, and one
dry-run plan uses the real feature builder (hpo_prelim.hpo_spec) to prove the
interface wires up without launching a sim. The HPOSearch tests run real
Optuna studies against a temporary sqlite store under tmp_path -- never the
user's ./mlruns or runs/.
"""

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import optuna
import pytest
from sklearn.model_selection import KFold

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from experiments.scripts import config as cfg  # noqa: E402
from experiments import dr_optimization as dr  # noqa: E402
from experiments.dr_optimization import kfold  # noqa: E402


# ── fake spec / builder / run_fn (CPU, no genesis sim) ──────────────────────

@dataclass(frozen=True)
class _Eval:
    real_tracks: tuple = ()

@dataclass(frozen=True)
class _Env:
    tracks: tuple = ()

@dataclass(frozen=True)
class _Spec:
    env: _Env
    eval: _Eval
    name: str = ""
    seed: int = 0
    hp: tuple = ()
    group: str = "kfold"
    variant: str = "run"

    def id(self):
        payload = repr((self.name, self.env.tracks, self.eval.real_tracks, self.seed, self.hp))
        return hashlib.sha1(payload.encode()).hexdigest()[:16]

    def run_dir(self, root="runs"):
        # mirrors ExperimentSpec.run_dir: <root>/<group>/<variant>-<seed>-<id>
        return f"{root}/{self.group or 'default'}/{self.variant or 'run'}-{self.seed}-{self.id()}"

def _cond(name):
    return SimpleNamespace(name=name, stages=lambda: [])

def _builder(condition, seed, hp, train_tracks, steps, eval_every):
    return _Spec(env=_Env(tracks=tuple(train_tracks)), eval=_Eval(real_tracks=()),
                 name=condition.name, seed=seed, hp=tuple(sorted(hp.items())),
                 group="kfold", variant=condition.name)

def _make_run_fn(calls, value_fn=None):
    def run_fn(spec, root):
        calls.append(spec)
        val = value_fn(spec) if value_fn else 0.8
        return {"holdout": {t: {"clean_completion_rate": val, "completion_rate": val}
                            for t in spec.eval.real_tracks}}
    return run_fn

def _pool(n=12):
    return tuple(f"t{i}" for i in range(n))

def _experiment(tmp_path, **kw):
    calls = []
    defaults = dict(
        pool=_pool(), conditions=(_cond("none"),), builder=_builder,
        run_fn=_make_run_fn(calls), root=str(tmp_path), n_splits=5, seeds=(0, 1),
    )
    defaults.update(kw)
    exp = kfold.KFoldExperiment(**defaults)
    return exp, calls

def _search(tmp_path, hyperspace=None, n_trials=4, **exp_kw):
    """One HPOSearch over a single-condition KFoldExperiment; (search, exp, calls)."""
    exp, calls = _experiment(tmp_path, **exp_kw)
    search = kfold.HPOSearch(exp, hyperspace={"lr": (0.1, 0.9)} if hyperspace is None
                             else hyperspace, n_trials=n_trials)
    return search, exp, calls

def _ledger_rows(tmp_path):
    path = Path(tmp_path) / "kfold_ledger.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


# ── build_folds ───────────────────────────────────────────────────────────


def test_folds_disjoint_covering_deterministic():
    pool = _pool(12)
    folds = kfold.build_folds(pool, n_splits=5, seed=0)
    assert len(folds) == 5
    flat = [t for f in folds for t in f]
    assert sorted(flat) == sorted(pool)          # covering
    assert len(set(flat)) == len(flat)           # disjoint, each validated once
    assert set(flat) == set(pool)
    sizes = sorted(len(f) for f in folds)
    assert sizes[-1] - sizes[0] <= 1             # balanced round-robin deal
    assert folds == kfold.build_folds(pool, 5, 0)  # deterministic
    assert all(tuple(sorted(f)) == f for f in folds)

def test_folds_reject_bad_k_and_pool():
    pool = _pool(6)
    for k in (0, 1, 7):
        with pytest.raises(ValueError):
            kfold.build_folds(pool, n_splits=k)
    with pytest.raises(ValueError):
        kfold.build_folds((), n_splits=2)
    with pytest.raises(ValueError):
        kfold.build_folds(("a", "a", "b"), n_splits=2)

def test_folds_are_the_sklearn_kfold_partition():
    # decision 2026-11-25: folds come from sklearn.model_selection.KFold
    # (seeded shuffle), not a hand-rolled hash-rank deal.
    pool = _pool(12)
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    expected = tuple(tuple(sorted(pool[i] for i in val))
                     for _, val in kf.split(np.arange(len(pool)).reshape(-1, 1)))
    assert kfold.build_folds(pool, 5, 0) == expected
    assert kfold.build_folds(pool, 5, 1) != expected   # seed redraws the split

def test_folds_shuffle_off_pool_order():
    # a shuffled split must not be the contiguous sklearn no-shuffle deal
    pool = _pool(12)
    kf = KFold(n_splits=3, shuffle=False)
    noperm = tuple(tuple(sorted(pool[i] for i in val))
                   for _, val in kf.split(np.arange(len(pool)).reshape(-1, 1)))
    assert kfold.build_folds(pool, 3, 0) != noperm

def test_usable_tracks_excludes_printed_and_holdout():
    pool = kfold.usable_tracks()
    reserved = set(dr.RESERVED_TEST_TRACKS) | set(cfg.HOLDOUT_TRACKS)
    assert not (set(pool) & reserved)
    assert len(pool) == len(dr.ORIGINAL_TRACKS) - len(reserved)  # 62 - 7 = 55
    assert len(pool) == 55

def test_assert_no_reserved_tracks():
    kfold.assert_no_reserved_tracks(kfold.usable_tracks())  # clean pool passes
    with pytest.raises(ValueError):
        kfold.assert_no_reserved_tracks(("Bowtie_track", "t0"))
    with pytest.raises(ValueError):
        kfold.assert_no_reserved_tracks(("t0",), folds=(("Oval_track",),))
    with pytest.raises(ValueError):
        kfold.build_folds(("reinvent_base", "t0", "t1"), n_splits=2)

def test_no_holdout_in_real_folds():
    pool = kfold.usable_tracks()
    folds = kfold.build_folds(pool, 5, 0)
    reserved = set(dr.RESERVED_TEST_TRACKS) | set(cfg.HOLDOUT_TRACKS)
    assert all(not (set(f) & reserved) for f in folds)
    kfold.assert_no_reserved_tracks(pool, folds)

def test_holdout_tracks_drift_guard():
    # origin: car_timing_retrain.py:77 / config.py:61-62
    assert kfold.HOLDOUT_TRACKS == ("Bowtie_track", "New_York_Track",
                                    "thunder_hill_open", "arctic_open")
    assert kfold.HOLDOUT_TRACKS == cfg.HOLDOUT_TRACKS

def test_experiment_folds_autobuilt_and_supplied_validated(tmp_path):
    # auto-built folds are the sklearn partition of the pool
    exp, _ = _experiment(tmp_path)
    assert exp.folds == kfold.build_folds(exp.pool, exp.n_splits, exp.fold_seed)
    # supplied folds must cover the pool exactly and stay disjoint
    with pytest.raises(ValueError, match="overlap"):
        _experiment(tmp_path, folds=(("t0", "t1"), ("t1", "t2"), ("t3", "t4")),
                    pool=_pool(5))
    with pytest.raises(ValueError, match="cover"):
        _experiment(tmp_path, folds=(("t0",), ("t1",)), pool=_pool(5))
    with pytest.raises(ValueError, match="reserved"):
        _experiment(tmp_path, folds=(("t0", "Bowtie_track"), ("t1", "t2")))


# ── KFoldExperiment validation ────────────────────────────────────────────


def test_experiment_grid_plan_count(tmp_path):
    exp, _ = _experiment(tmp_path, conditions=(_cond("a"), _cond("b"), _cond("c")),
                         n_splits=5, seeds=(0, 1))
    rows = exp.plan()
    assert len(rows) == 3 * 5 * 2          # conditions x folds x seeds
    assert all(r["mode"] == "cv" and r["config"] is None for r in rows)
    assert all(r["status"] == "planned" for r in rows)

def test_holdout_disjoint_from_pool_required(tmp_path):
    # a reserved track in the pool is rejected by the pool guard
    with pytest.raises(ValueError, match="reserved"):
        _experiment(tmp_path, pool=_pool() + ("Bowtie_track",))
    # holdout_tracks overlapping an otherwise-clean pool hits the disjoint guard
    with pytest.raises(ValueError, match="disjoint"):
        _experiment(tmp_path, pool=_pool(), holdout_tracks=("t0",))

def test_conditions_validated(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        _experiment(tmp_path, conditions=())
    with pytest.raises(ValueError, match="unique"):
        _experiment(tmp_path, conditions=(_cond("a"), _cond("a")))
    with pytest.raises(ValueError, match="stages"):
        _experiment(tmp_path, conditions=(SimpleNamespace(name="x"),))

def test_budget_and_objective_validated(tmp_path):
    with pytest.raises(ValueError, match="seeds"):
        _experiment(tmp_path, seeds=())
    with pytest.raises(ValueError, match="steps"):
        _experiment(tmp_path, steps=0)
    with pytest.raises(ValueError, match="objective"):
        _experiment(tmp_path, objective="progress")


# ── HPOSearch validation ──────────────────────────────────────────────────


def test_steps_rejected_in_hyperspace(tmp_path):
    # ``steps`` is a budget, never a hyper-parameter: the search space rejects it
    exp, _ = _experiment(tmp_path)
    with pytest.raises(ValueError, match="budget"):
        kfold.HPOSearch(exp, hyperspace={"lr": (0.1, 0.9),
                                         "steps": (1_000_000, 9_000_000)})

def test_search_requires_single_condition(tmp_path):
    exp, _ = _experiment(tmp_path, conditions=(_cond("a"), _cond("b")))
    with pytest.raises(ValueError, match="single condition"):
        kfold.HPOSearch(exp, hyperspace={"lr": (0.1, 0.9)})

def test_search_requires_kfold_experiment():
    with pytest.raises(TypeError, match="KFoldExperiment"):
        kfold.HPOSearch(object(), hyperspace={"lr": (0.1, 0.9)})

def test_search_budget_validation(tmp_path):
    exp, _ = _experiment(tmp_path)
    with pytest.raises(ValueError, match="n_trials"):
        kfold.HPOSearch(exp, hyperspace={"lr": (0.1, 0.9)}, n_trials=0)
    with pytest.raises(ValueError, match="trial_seeds"):
        kfold.HPOSearch(exp, hyperspace={"lr": (0.1, 0.9)}, trial_seeds=())

def test_hyperspace_range_spec_validation(tmp_path):
    exp, _ = _experiment(tmp_path)
    with pytest.raises(ValueError, match="range spec"):
        kfold.HPOSearch(exp, hyperspace={"lr": {"type": "float", "low": 0.1}})
    with pytest.raises(ValueError, match="range spec"):
        kfold.HPOSearch(exp, hyperspace={"lr": {"type": "str", "low": 0, "high": 1}})
    with pytest.raises(ValueError, match="non-empty"):
        kfold.HPOSearch(exp, hyperspace={"minibatches": ()})

def test_search_defaults_come_from_config(tmp_path):
    exp, _ = _experiment(tmp_path)
    search = kfold.HPOSearch(exp, hyperspace={"lr": (0.1, 0.9)})
    assert search.n_trials == cfg.OPTUNA_N_TRIALS
    assert search.trial_seeds == cfg.OPTUNA_TRIAL_SEEDS
    assert search.study_name is None and search.storage is None

def test_suggest_typed_ranges_and_categoricals():
    study = optuna.create_study()
    trial = study.ask()
    f = kfold._suggest(trial, "lr",
                       {"type": "float", "low": 1e-4, "high": 1e-2, "log": True})
    assert 1e-4 <= f <= 1e-2
    i = kfold._suggest(trial, "epochs", {"type": "int", "low": 3, "high": 8})
    assert isinstance(i, int) and 3 <= i <= 8
    c = kfold._suggest(trial, "minibatches", (1, 2, 4, 8))
    assert c in (1, 2, 4, 8)


# ── Optuna study (HPOSearch.tune) ─────────────────────────────────────────


def test_tune_runs_n_trials_and_enqueues_base(tmp_path):
    exp, calls = _experiment(tmp_path, base_hp={"lr": 0.1, "clip": 0.2})
    search = kfold.HPOSearch(exp, hyperspace={"lr": (0.1, 0.9)}, n_trials=6)
    study = search.tune()
    assert len(study.trials) == 6
    assert study.study_name == "none"          # defaults to the condition name
    assert study.trials[0].params == {"lr": 0.1}  # base_hp restricted to search keys
    assert (tmp_path / "study.db").exists()    # default sqlite under root
    # one trial seed per fold: every search spec used seed 0 only
    assert calls and all(s.seed == 0 for s in calls)
    for spec in calls:
        assert set(spec.eval.real_tracks) <= set(exp.pool)
        assert not (set(spec.eval.real_tracks) & set(cfg.HOLDOUT_TRACKS))
        # leak guard: search trains on pool-minus-fold, never the whole pool
        assert set(spec.env.tracks) == set(exp.pool) - set(spec.eval.real_tracks)

def test_tune_baseline_outside_choices_is_not_enqueued(tmp_path):
    # Optuna 4.9 aborts a study whose enqueued value is outside the choices;
    # the engine must drop such keys instead of crashing the search.
    exp, calls = _experiment(tmp_path, base_hp={"lr": 0.5})
    search = kfold.HPOSearch(exp, hyperspace={"lr": (0.1, 0.9)}, n_trials=3)
    study = search.tune()
    assert len(study.trials) == 3
    assert all(t.params["lr"] in (0.1, 0.9) for t in study.trials)

def test_tune_best_params_selects_best_mean(tmp_path):
    calls = []
    exp = kfold.KFoldExperiment(
        pool=_pool(), conditions=(_cond("none"),), builder=_builder,
        run_fn=_make_run_fn(calls, value_fn=lambda s: dict(s.hp)["lr"]),
        root=str(tmp_path), n_splits=5, seeds=(0, 1), base_hp={"lr": 0.1})
    search = kfold.HPOSearch(exp, hyperspace={"lr": (0.1, 0.9)}, n_trials=12)
    study = search.tune()
    assert study.best_params["lr"] == 0.9
    assert study.best_value == pytest.approx(0.9)

def test_tune_prunes_low_performers(tmp_path):
    calls = []
    exp = kfold.KFoldExperiment(
        pool=_pool(), conditions=(_cond("none"),), builder=_builder,
        run_fn=_make_run_fn(calls, value_fn=lambda s: dict(s.hp)["lr"]),
        root=str(tmp_path), n_splits=5, seeds=(0, 1), base_hp={"lr": 0.1})
    search = kfold.HPOSearch(exp, hyperspace={"lr": (0.1, 0.9)}, n_trials=16)
    study = search.tune()
    states = [t.state for t in study.trials]
    assert optuna.trial.TrialState.PRUNED in states
    assert optuna.trial.TrialState.COMPLETE in states
    assert len(calls) < 16 * 5                 # pruning cuts training

def test_tune_then_refit_uses_full_seeds_and_holdout(tmp_path):
    calls = []
    exp = kfold.KFoldExperiment(
        pool=_pool(), conditions=(_cond("none"),), builder=_builder,
        run_fn=_make_run_fn(calls, value_fn=lambda s: dict(s.hp)["lr"]),
        root=str(tmp_path), n_splits=5, seeds=(0, 1), base_hp={"lr": 0.1})
    search = kfold.HPOSearch(exp, hyperspace={"lr": (0.1, 0.9)}, n_trials=12)
    study = search.tune()
    # the study is the selector; the winner is refit with the FULL seeds
    outcomes = exp.refit({**exp.base_hp, **study.best_params}, dry_run=False)
    assert all(o["mode"] == "refit" for o in outcomes)
    assert len(outcomes) == 2                  # 1 condition x the FULL seed set
    assert {o["seed"] for o in outcomes} == {0, 1}
    assert all(dict(o["hp"])["lr"] == 0.9 for o in outcomes)
    for spec in calls[:-2]:                    # search: trial_seeds only
        assert spec.seed == 0
        assert set(spec.env.tracks) == set(exp.pool) - set(spec.eval.real_tracks)
    for spec in calls[-2:]:                    # refit: full pool, holdout eval
        assert set(spec.env.tracks) == set(exp.pool)
        assert set(spec.eval.real_tracks) == set(cfg.HOLDOUT_TRACKS)
    # refit outcomes land in the ledger too
    refit_rows = [r for r in _ledger_rows(tmp_path) if r["mode"] == "refit"]
    assert len(refit_rows) == 2
    assert {r["seed"] for r in refit_rows} == {0, 1}

def test_search_plan_is_one_optuna_row(tmp_path):
    search, exp, calls = _search(tmp_path, n_trials=7)
    rows = search.plan()
    assert rows == [{"mode": "optuna", "condition": "none",
                     "n_trials": 7, "status": "planned"}]
    assert calls == []                         # nothing trained
    assert not (tmp_path / "study.db").exists()  # planning never creates a study
    # the wrapped experiment still plans its own grid independently
    assert len(exp.plan()) == 1 * 5 * 2

def test_tune_float_range_end_to_end(tmp_path):
    exp, calls = _experiment(tmp_path, base_hp={})
    search = kfold.HPOSearch(exp, n_trials=3,
                             hyperspace={"lr": {"type": "float", "low": 1e-4,
                                                "high": 1e-2, "log": True}})
    study = search.tune()
    assert len(study.trials) == 3
    for t in study.trials:
        if t.state == optuna.trial.TrialState.COMPLETE:
            assert 1e-4 <= t.params["lr"] <= 1e-2

def test_tune_resumes_existing_study(tmp_path):
    search, exp, _ = _search(tmp_path, n_trials=2, base_hp={"lr": 0.1})
    s1 = search.tune()
    assert len(s1.trials) == 2
    s2 = search.tune()  # load_if_exists: same study, more trials, no re-enqueue
    assert s2.study_name == s1.study_name
    assert len(s2.trials) == 4
    assert s2.trials[0].params == {"lr": 0.1}

def test_study_name_and_storage_overrides(tmp_path):
    search, _, _ = _search(tmp_path, n_trials=1)
    search.study_name = "custom_study"
    db = tmp_path / "custom_study.db"
    search.storage = f"sqlite:///{db}"
    study = search.tune()
    assert study.study_name == "custom_study"
    assert db.exists()
    assert not (tmp_path / "study.db").exists()  # the default store stays untouched

def test_refit_evaluates_only_holdout_never_a_fold(tmp_path):
    calls = []
    exp = kfold.KFoldExperiment(
        pool=_pool(), conditions=(_cond("none"),), builder=_builder,
        run_fn=_make_run_fn(calls), root=str(tmp_path), n_splits=5, seeds=(0, 1))
    search = kfold.HPOSearch(exp, hyperspace={"lr": (0.1, 0.9)}, n_trials=4)
    study = search.tune()                        # the study is the selector
    outcomes = exp.refit({**exp.base_hp, **study.best_params}, dry_run=False)
    refit_specs = calls[-2:]
    assert len(refit_specs) == 2               # 1 condition x 2 seeds
    for spec in refit_specs:
        assert set(spec.env.tracks) == set(exp.pool)          # trains on full pool
        assert set(spec.eval.real_tracks) == set(cfg.HOLDOUT_TRACKS)  # eval only holdout
    # no search cell ever evaluated on a reserved track
    for spec in calls[:-2]:
        assert not (set(spec.eval.real_tracks) & set(cfg.HOLDOUT_TRACKS))
        assert set(spec.env.tracks) <= set(exp.pool)
    assert all(r["mode"] == "refit" for r in outcomes)


# ── dr_ablation ───────────────────────────────────────────────────────────


def test_dr_ablation_passes_single_dr_and_loops_once(tmp_path):
    seen = []

    def build_experiment(dr_arg, **kwargs):
        seen.append(dr_arg)
        exp, _ = _experiment(tmp_path, conditions=(dr_arg,), n_splits=3, seeds=(0,))
        return exp

    drs = [_cond("none"), _cond("physics"), _cond("actuators")]
    rows = kfold.dr_ablation(drs, build_experiment, dry_run=True)
    assert seen == drs                      # each single dr, in order, once (not the list)
    assert [r["name"] for r in rows] == ["none", "physics", "actuators"]
    assert all(r["status"] == "planned" for r in rows)
    assert all(r["n_cells"] == 3 for r in rows)  # 1 cond x 3 folds x 1 seed

def test_dr_ablation_with_mock_builder(tmp_path):
    from unittest.mock import MagicMock

    drs = [_cond("x"), _cond("y")]
    fake_exp = MagicMock()
    fake_exp.run.return_value = [{"status": "planned", "run_dir": "r/1"}]
    build = MagicMock(return_value=fake_exp)
    rows = kfold.dr_ablation(drs, build, dry_run=True, foo="bar")
    assert build.call_count == 2
    # the bug fix: builder gets the individual dr, never the whole list
    assert build.call_args_list[0].args == (drs[0],)
    assert build.call_args_list[1].args == (drs[1],)
    assert build.call_args_list[0].kwargs == {"foo": "bar"}
    assert [r["name"] for r in rows] == ["x", "y"]

# ── run / refit / resume / ledger ─────────────────────────────────────────


def test_run_never_tunes(tmp_path):
    # the split's core promise: KFoldExperiment.run has no Optuna path at all;
    # every cell trains the one frozen base_hp config.
    exp, calls = _experiment(tmp_path, base_hp={"lr": 0.3})
    outcomes = exp.run(dry_run=False)
    assert all(o["mode"] == "cv" for o in outcomes)
    assert not (tmp_path / "study.db").exists()
    assert calls and all(dict(s.hp)["lr"] == 0.3 for s in calls)
    # one ledger row per outcome, in order
    rows = _ledger_rows(tmp_path)
    assert len(rows) == len(outcomes)
    assert [(r["seed"], r["fold"]) for r in rows] == \
           [(o["seed"], o["fold"]) for o in outcomes]

def test_resume_skips_finished_dirs(tmp_path):
    calls = []
    exp = kfold.KFoldExperiment(
        pool=_pool(), conditions=(_cond("none"),), builder=_builder,
        run_fn=_make_run_fn(calls), root=str(tmp_path), n_splits=3, seeds=(0,))
    rows = exp.plan()
    assert len(rows) == 3
    # fake two finished cells (model.pt + eval_record.json), keyed by spec id
    for row in rows[:2]:
        d = Path(row["run_dir"])
        d.mkdir(parents=True)
        (d / "model.pt").write_bytes(b"x")
        (d / "eval_record.json").write_text(json.dumps(
            {"holdout": {t: {"clean_completion_rate": 0.7} for t in row["val_tracks"]}}))
    outcomes = exp.run(dry_run=False)
    statuses = [o["status"] for o in outcomes]
    assert statuses.count("skipped") == 2
    assert statuses.count("done") == 1
    assert len(calls) == 1                  # run_fn only called for the unfinished cell
    assert (tmp_path / "kfold_ledger.jsonl").exists()
    assert [r["status"] for r in _ledger_rows(tmp_path)] == statuses

def test_dry_run_does_not_train(tmp_path):
    exp, calls = _experiment(tmp_path)
    rows = exp.run(dry_run=True)
    assert calls == []
    assert all(r["status"] == "planned" for r in rows)
    assert not (tmp_path / "kfold_ledger.jsonl").exists()  # planning writes nothing

def test_run_dir_matches_spec_run_dir(tmp_path):
    exp, _ = _experiment(tmp_path, conditions=(_cond("none"), _cond("physics")))
    for row, spec in exp._cells():
        assert spec is not None
        assert row["run_dir"] == spec.run_dir(exp.root)
        # genesis layout: <root>/<group>/<variant>-<seed>-<id>, NOT root/runs/<id>
        assert row["run_dir"].startswith(f"{exp.root}/kfold/")
        assert row["run_dir"].endswith(f"-{row['seed']}-{spec.id()}")
    for row in exp.refit({"lr": 0.001}, dry_run=True):
        assert "/runs/" not in row["run_dir"]

def test_blocked_cells_are_ledgered_not_run(tmp_path):
    # a builder that leaks a reserved track blocks the cell without killing the plan
    def leaky_builder(condition, seed, hp, train_tracks, steps, eval_every):
        return _Spec(env=_Env(tracks=train_tracks + ("Bowtie_track",)),
                     eval=_Eval(), name=condition.name, seed=seed)

    calls = []
    exp = kfold.KFoldExperiment(
        pool=_pool(), conditions=(_cond("none"),), builder=leaky_builder,
        run_fn=_make_run_fn(calls), root=str(tmp_path), n_splits=3, seeds=(0,))
    rows = exp.plan()
    assert all(r["status"] == "blocked" and "reserved" in r["reason"] for r in rows)
    outcomes = exp.run(dry_run=False)
    assert all(o["status"] == "blocked" for o in outcomes)
    assert calls == []                       # a blocked cell never trains
    assert len(_ledger_rows(tmp_path)) == len(outcomes)  # blocked rows are ledgered

def test_resume_skips_real_shaped_dir(tmp_path):
    calls = []
    exp = kfold.KFoldExperiment(
        pool=_pool(), conditions=(_cond("none"),), builder=_builder,
        run_fn=_make_run_fn(calls), root=str(tmp_path), n_splits=3, seeds=(0,))
    rows = exp.plan()
    # a finished dir in the REAL genesis shape (group/variant-seed-id) is skipped
    target = rows[0]
    d = Path(target["run_dir"])
    assert d == Path(exp.root) / "kfold" / f"none-0-{target['spec_id']}"
    d.mkdir(parents=True)
    (d / "model.pt").write_bytes(b"x")
    (d / "eval_record.json").write_text(json.dumps(
        {"holdout": {t: {"clean_completion_rate": 0.7} for t in target["val_tracks"]}}))
    outcomes = exp.run(dry_run=False)
    by_id = {o["spec_id"]: o for o in outcomes}
    assert by_id[target["spec_id"]]["status"] == "skipped"
    assert by_id[target["spec_id"]]["objective"] == pytest.approx(0.7)
    assert len(calls) == len(rows) - 1     # the finished cell never re-trained


# ── real feature builder, dry-run only (CPU, no sim launched) ─────────────

def test_real_feature_builder_dry_run_plan(tmp_path):
    try:
        from experiments.scripts import hpo_prelim
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"hpo_prelim import unavailable: {e}")

    def real_builder(condition, seed, hp, train_tracks, steps, eval_every):
        spec = hpo_prelim.hpo_spec(
            kind="feature", params=dict(hp), steps=steps, eval_every=eval_every,
            variant="kfold_test", group="kfold_test", seed=seed, backend="cpu",
            tracks=tuple(train_tracks), holdout=())
        for stage in condition.stages():
            spec = stage.apply(spec)
        return spec

    pool = kfold.usable_tracks()
    none_cond = next(c for c in dr.condition_matrix() if c.name == "none")
    exp = kfold.KFoldExperiment(
        pool=pool, conditions=(none_cond,), builder=real_builder,
        run_fn=lambda spec, root: pytest.fail("dry-run must not train"),
        root=str(tmp_path), n_splits=5, fold_seed=0, seeds=dr.SEEDS,
        base_hp=dict(hpo_prelim.BASELINE["feature"]))
    rows = exp.plan()
    assert len(rows) == 1 * 5 * len(dr.SEEDS)   # 25 cells
    assert all(r["status"] == "planned" for r in rows), [
        (r["condition"], r.get("reason")) for r in rows if r["status"] != "planned"]
    reserved = set(dr.RESERVED_TEST_TRACKS) | set(cfg.HOLDOUT_TRACKS)
    assert all(not (set(r["train_tracks"]) & reserved) for r in rows)
    assert all(not (set(r["val_tracks"]) & reserved) for r in rows)
    print(f"real feature builder dry-run plan rows: {len(rows)}")
