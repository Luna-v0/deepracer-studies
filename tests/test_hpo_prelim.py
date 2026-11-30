"""Preliminary HPO logic: shared space, VRAM gate, pruning, ranking (no GPU, no sim)."""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import optuna
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deepracer_genesis.experiment.rsl_backend import spec_to_train_cfg

from experiments.scripts import car_timing_retrain, hpo_prelim
from experiments.scripts.live_std import PPOLiveStd

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _draw(kind, seed):
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=seed))
    trial = study.ask()
    params = hpo_prelim.suggest(trial, kind)
    return params, trial.distributions


def test_both_studies_draw_the_same_ppo_knobs_from_the_same_ranges():
    _, feature = _draw("feature", 0)
    _, camera = _draw("camera", 0)
    for name in hpo_prelim.PPO_SPACE:
        assert feature[name] == camera[name], name
    assert set(feature) - set(hpo_prelim.PPO_SPACE) == {"num_envs", "mlp"}
    assert set(camera) - set(hpo_prelim.PPO_SPACE) == {"num_envs"}


def test_baselines_lie_inside_the_space():
    for kind, base in hpo_prelim.BASELINE.items():
        spaces = {**hpo_prelim.PPO_SPACE, **hpo_prelim.MODALITY_SPACE[kind]}
        assert set(base) == set(spaces)
        for name, space in spaces.items():
            if hasattr(space, "values"):
                assert base[name] in space.values, (kind, name)
            else:
                assert space.lo <= base[name] <= space.hi, (kind, name)


def test_memory_model_matches_the_fit_and_the_live_std_run():
    # the fit's own numbers at 4 minibatches
    extra = hpo_prelim.HOLDOUT_EXTRA_GIB
    x = hpo_prelim.rollout_gib(128, 24, hpo_prelim.CAMERA_OBS_FLOATS)
    assert hpo_prelim.predicted_peak_gib(128, 24, 4) == pytest.approx(
        2.32 * x + 2.17 + extra
    )
    # live-std seed 0 (N=128, T=24, mb=4) trained at 5118 MiB: within the fit's 14 %
    train_only = hpo_prelim.predicted_peak_gib(128, 24, 4) - extra
    assert train_only == pytest.approx(5118 / 1024, rel=0.14)
    # calibration N=256, T=24, mb=4: 7964 MiB training, 9746 MiB after the holdout
    assert hpo_prelim.predicted_peak_gib(256, 24, 4) - extra == pytest.approx(
        7964 / 1024, rel=0.14
    )
    assert hpo_prelim.predicted_peak_gib(256, 24, 4) >= 9746 / 1024
    assert hpo_prelim.mem_slope(8) == hpo_prelim.mem_slope(4) == 2.32
    assert hpo_prelim.mem_slope(2) > hpo_prelim.mem_slope(4)
    assert hpo_prelim.mem_slope(1) > hpo_prelim.mem_slope(2)


def test_vram_gate_refuses_only_the_draws_over_14_gib():
    rows = hpo_prelim.vram_table()
    refused = {
        (r["num_envs"], r["horizon"], r["minibatches"]) for r in rows if not r["launch"]
    }
    assert (256, 48, 8) in refused  # 14.4 GiB even at the fitted slope
    assert (128, 24, 4) not in refused
    assert all(r["pred_peak_gib"] > 14.0 for r in rows if not r["launch"])
    assert all(r["pred_peak_gib"] <= 14.0 for r in rows if r["launch"])


def test_camera_baseline_is_the_live_std_variant():
    ours = hpo_prelim.hpo_spec(
        "camera",
        hpo_prelim.BASELINE["camera"],
        steps=car_timing_retrain.FINAL_STEPS,
        eval_every=car_timing_retrain.EVAL_EVERY,
        variant="x",
        group="g",
    ).to_dict()
    theirs = car_timing_retrain.car_timing_spec("car_timing_fs2_livestd").to_dict()
    for key in ("eval", "group", "variant"):
        ours.pop(key, None)
        theirs.pop(key, None)
    assert ours == theirs


def test_feature_spec_trains_at_car_timing_with_live_std():
    params = {**hpo_prelim.BASELINE["feature"], "horizon": 32, "horizon_s": 2.0}
    spec = hpo_prelim.hpo_spec(
        "feature", params, steps=10**6, eval_every=10**5, variant="x", group="g"
    )
    assert spec.env.modality == "feature"
    assert spec.env.control_dt_s == car_timing_retrain.CONTROL_DT_S
    assert spec.env.random_direction
    assert spec.env.tracks == car_timing_retrain.TRAIN_TRACKS
    assert spec.action_dr.latency_ms == car_timing_retrain.LATENCY_MS
    assert "steering_sq" in spec.env.reward_scales
    assert spec.policy.distribution == hpo_prelim.LIVE_STD_DISTRIBUTION
    assert spec.algorithm.cls is PPOLiveStd
    cfg = spec_to_train_cfg(spec)
    assert cfg["num_steps_per_env"] == 32
    assert cfg["actor"]["distribution_cfg"]["init_std"] == 0.6
    assert cfg["algorithm"]["gamma"] == pytest.approx(math.exp(-0.07 / 2.0))
    assert cfg["actor"]["hidden_dims"] == [256, 128, 64]


def test_score_and_holdout_value():
    assert hpo_prelim.score({"episodes": 0}) == 0.0
    # Eq 3.1: 2.0 m/s, one halt in ten episodes -> 2 / (1 + 10 * 0.1) = 1
    assert hpo_prelim.score({"mean_speed_mps": 2.0, "halts": 1, "episodes": 10}) == 1.0
    # no halts: the speed passes through unchanged
    assert hpo_prelim.score({"mean_speed_mps": 2.0, "halts": 0, "episodes": 10}) == 2.0
    # a larger c penalizes the same halt rate more; a missing speed scores 0.0
    assert hpo_prelim.score(
        {"mean_speed_mps": 2.0, "halts": 1, "episodes": 10}, c=100.0
    ) == pytest.approx(2.0 / 11.0)
    assert hpo_prelim.score({"completion_rate": 0.5, "mean_progress_m": 40.0}) == 0.0
    holdout = {
        t: {"mean_speed_mps": 1.0, "halts": 0, "episodes": 4}
        for t in hpo_prelim.HOLDOUT_TRACKS
    }
    assert hpo_prelim.holdout_value(holdout) == 1.0
    holdout.pop(hpo_prelim.HOLDOUT_TRACKS[0])
    with pytest.raises(RuntimeError, match="missing"):
        hpo_prelim.holdout_value(holdout)


@pytest.fixture()
def offline(tmp_path, monkeypatch):
    """No GPU, git or VRAM polling; ROOT under tmp_path."""
    monkeypatch.setattr(hpo_prelim, "ROOT", str(tmp_path))
    monkeypatch.setattr(hpo_prelim, "provenance", dict)
    monkeypatch.setattr(hpo_prelim, "wait_for_vram", lambda need: (16000, 0.0))

    class _Sampler:
        peak_bytes = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(hpo_prelim, "_peak_sampler", _Sampler)
    return tmp_path


def _study(kind, params):
    cfg = hpo_prelim.STUDIES[kind]
    study = optuna.create_study(
        direction="maximize", pruner=hpo_prelim.make_pruner(cfg)
    )
    study.enqueue_trial(params)
    return study


def _fake_run(progress, holdout=None):
    def run(spec, root, on_eval):
        for i, p in enumerate(progress, start=1):
            on_eval(
                i * spec.eval_every_steps,
                {"completion_rate": 0.0, "mean_progress_m": p},
            )
        return SimpleNamespace(
            metrics={"completion_rate": 0.1},
            holdout=holdout or {},
            train={"steps_per_s": 1234.0},
        )

    return run


def test_a_draw_over_the_vram_limit_is_pruned_before_launch(offline, monkeypatch):
    def run(*_, **__):
        raise AssertionError("an over-limit draw must never launch")

    monkeypatch.setattr(hpo_prelim, "run", run)
    params = {**hpo_prelim.BASELINE["camera"], "num_envs": 256, "horizon": 48}
    study = _study("camera", params)
    study.optimize(lambda t: hpo_prelim.objective(t, "camera"), n_trials=1)
    trial = study.trials[0]
    assert trial.state == optuna.trial.TrialState.PRUNED
    assert trial.user_attrs["outcome"] == "vram_predicted"
    assert trial.user_attrs["pred_peak_gib"] > hpo_prelim.VRAM_LIMIT_GIB
    counts = hpo_prelim.trial_counts(study)
    assert counts["vram_predicted"] == 1 and counts["trained"] == 0


def test_a_parked_draw_is_pruned_at_the_floor(offline, monkeypatch):
    cfg = hpo_prelim.STUDIES["camera"]
    progress = [5.0] * (cfg.parked_from_eval - 1) + [0.5, 30.0]
    monkeypatch.setattr(hpo_prelim, "run", _fake_run(progress))
    study = _study("camera", hpo_prelim.BASELINE["camera"])
    study.optimize(lambda t: hpo_prelim.objective(t, "camera"), n_trials=1)
    trial = study.trials[0]
    assert trial.state == optuna.trial.TrialState.PRUNED
    assert trial.user_attrs["outcome"] == "parked"
    assert len(trial.intermediate_values) == cfg.parked_from_eval
    assert len(trial.user_attrs["evals"]) == cfg.parked_from_eval
    assert json.loads(Path(offline, "ledger.jsonl").read_text())["gpu_s"] >= 0


def test_a_finished_trial_scores_the_held_out_tracks(offline, monkeypatch):
    speeds = (1.0, 2.0, 3.0, 4.0)
    halts = (1, 0, 0, 0)
    holdout = {
        t: {"mean_speed_mps": v, "halts": h, "episodes": 10}
        for t, v, h in zip(hpo_prelim.HOLDOUT_TRACKS, speeds, halts, strict=True)
    }
    progress = [10.0] * hpo_prelim.STUDIES["feature"].evals
    monkeypatch.setattr(hpo_prelim, "run", _fake_run(progress, holdout))
    study = _study("feature", hpo_prelim.BASELINE["feature"])
    study.optimize(lambda t: hpo_prelim.objective(t, "feature"), n_trials=1)
    trial = study.trials[0]
    assert trial.state == optuna.trial.TrialState.COMPLETE
    # Eq 3.1 per track, then the mean: only the 1 m/s track halted (1/10).
    expected = (1.0 / (1.0 + 10 * 0.1) + 2.0 + 3.0 + 4.0) / 4
    assert trial.value == pytest.approx(expected)
    assert trial.user_attrs["steps_per_s"] == 1234.0
    assert set(trial.user_attrs["holdout"]) == set(hpo_prelim.HOLDOUT_TRACKS)


def test_ranking_puts_complete_trials_first_then_the_furthest_pruned():
    study = optuna.create_study(direction="maximize")
    dist = {"x": optuna.distributions.FloatDistribution(0, 1)}

    def add(state, value=None, inter=None, number_attrs=None):
        study.add_trial(
            optuna.trial.create_trial(
                state=state,
                value=value,
                params={"x": 0.5},
                distributions=dist,
                intermediate_values=inter or {},
                user_attrs={"params": {"x": 0.5}, **(number_attrs or {})},
            )
        )

    states = optuna.trial.TrialState
    add(states.PRUNED, inter={1: 0.9})
    add(states.COMPLETE, value=0.3, inter={1: 0.1, 2: 0.2})
    add(states.PRUNED, inter={1: 0.2, 2: 0.5})
    add(states.COMPLETE, value=0.6, inter={1: 0.1})
    add(states.PRUNED, number_attrs={"outcome": "vram_predicted"})
    ranked = hpo_prelim.ranked_trials(study)
    assert [r["number"] for r in ranked] == [3, 1, 2, 0]
    assert [r["source"] for r in ranked] == ["complete", "complete", "pruned", "pruned"]
    counts = hpo_prelim.trial_counts(study)
    assert counts == {
        "complete": 2,
        "pruned_training": 2,
        "vram_predicted": 1,
        "failed": 0,
        "trained": 4,
    }


def test_retrain_queue_runs_every_config_once_before_any_second_seed():
    picks = [{}, {}, {}]
    assert hpo_prelim.retrain_queue("camera", picks) == [
        (1, 1),
        (2, 1),
        (3, 1),
        (1, 2),
        (2, 2),
        (3, 2),
    ]


def test_required_camera_retrains_come_first_in_the_queue():
    # the first REQUIRED_RETRAINS entries must cover 2 configs x 2 seeds
    queue = hpo_prelim.retrain_queue("camera", [{}, {}])
    assert len(queue) == hpo_prelim.REQUIRED_RETRAINS
    assert {r for r, _ in queue} == {1, 2} and {s for _, s in queue} == {1, 2}


def test_ledger_hours_sums_every_job(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text('{"gpu_s": 1800}\n{"gpu_s": 5400}\n\n')
    assert hpo_prelim.ledger_hours(path) == pytest.approx(2.0)
    assert hpo_prelim.ledger_hours(tmp_path / "none.jsonl") == 0.0


def test_projected_retrain_hours_use_the_trial_throughput():
    steps = hpo_prelim.STUDIES["camera"].final_steps
    fast = hpo_prelim.projected_retrain_h("camera", {"train_sps": 3600.0})
    assert fast == pytest.approx(
        steps / 3600.0 / 3600.0 * hpo_prelim.CAMERA_RETRAIN_OVERHEAD
        + hpo_prelim.CAMERA_RETRAIN_FIXED_H
    )
    # without a measurement: the calibration by env count, then the fallback
    by_envs = hpo_prelim.projected_retrain_h("camera", {"params": {"num_envs": 64}})
    assert by_envs > hpo_prelim.projected_retrain_h(
        "camera", {"params": {"num_envs": 256}}
    )
    assert hpo_prelim.projected_retrain_h("camera", {}) > fast


def test_train_sps_is_the_median_of_the_rsl_rl_iteration_lines(tmp_path):
    log = tmp_path / "job.log"
    log.write_text(
        "noise\n Steps per second: 1000 \n x\n Steps per second: 3000\n"
        "Steps per second: 2000\n"
    )
    assert hpo_prelim.train_sps(str(log)) == 2000.0
    assert hpo_prelim.train_sps(str(tmp_path / "missing.log")) is None


@pytest.fixture()
def driver(tmp_path, monkeypatch):
    """study_phase on a throwaway sqlite study, with children faked."""
    import dataclasses

    monkeypatch.setattr(hpo_prelim, "ROOT", str(tmp_path))
    monkeypatch.setattr(hpo_prelim, "STORAGE", f"sqlite:///{tmp_path}/study.db")
    monkeypatch.setattr(hpo_prelim, "notify", lambda msg: None)
    small = dataclasses.replace(hpo_prelim.STUDIES["feature"], trials=2, min_trials=2)
    monkeypatch.setattr(hpo_prelim, "STUDIES", {**hpo_prelim.STUDIES, "feature": small})
    return tmp_path


def _add(state, outcome):
    study = hpo_prelim.load_study("feature")
    dist = {"x": optuna.distributions.FloatDistribution(0, 1)}
    study.add_trial(
        optuna.trial.create_trial(
            state=state,
            value=0.5 if state == optuna.trial.TrialState.COMPLETE else None,
            params={"x": 0.5},
            distributions=dist,
            user_attrs={"outcome": outcome, "params": {"x": 0.5}},
        )
    )


def test_study_phase_counts_trained_trials_not_vram_prunes(driver, monkeypatch):
    outcomes = iter(
        [
            (optuna.trial.TrialState.PRUNED, "vram_predicted"),
            (optuna.trial.TrialState.COMPLETE, "completed"),
            (optuna.trial.TrialState.PRUNED, "hyperband"),
        ]
    )
    calls = []

    def fake_child(args, what):
        calls.append(args)
        _add(*next(outcomes))
        return -11  # a teardown crash after a recorded trial is not a failure

    monkeypatch.setattr(hpo_prelim, "child", fake_child)
    counts = hpo_prelim.study_phase("feature", reserve_h=0.0)
    assert len(calls) == 3
    assert counts["trained"] == 2 and counts["vram_predicted"] == 1


def test_study_phase_stops_after_three_children_that_finish_nothing(
    driver, monkeypatch
):
    monkeypatch.setattr(hpo_prelim, "child", lambda args, what: 0)
    with pytest.raises(SystemExit):
        hpo_prelim.study_phase("feature", reserve_h=0.0)


def test_study_phase_stops_at_the_budget(driver, monkeypatch):
    monkeypatch.setattr(
        hpo_prelim, "child", lambda args, what: pytest.fail("over budget launch")
    )
    Path(driver, "ledger.jsonl").write_text(
        json.dumps({"gpu_s": (hpo_prelim.BUDGET_H + 1.0) * 3600}) + "\n"
    )
    counts = hpo_prelim.study_phase("feature", reserve_h=0.0)
    assert counts.get("budget_stop")
