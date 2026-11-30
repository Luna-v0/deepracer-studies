"""Takeoff-guarded draws of the car-timing retrain (no GPU, no sim: run is faked)."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.scripts import car_timing_retrain

VARIANT = "car_timing_fs2"


class _Spec:
    def __init__(self, variant, seed):
        self.variant = variant
        self.seed = seed

    def id(self):
        return f"id{self.seed}"

    def run_dir(self, root):
        group = car_timing_retrain.GROUP
        return f"{root}/{group}/{self.variant}-{self.seed}-id{self.seed}"


def _fake_run(outcomes, calls):
    """A ``run`` whose first eval reports each draw's progress, or raises."""

    def run(spec, root, on_eval):
        calls.append((spec.variant, spec.seed))
        Path(spec.run_dir(root)).mkdir(parents=True, exist_ok=True)
        outcome = outcomes[len(calls) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        on_eval(car_timing_retrain.EVAL_EVERY, {"mean_progress_m": outcome})
        return SimpleNamespace(
            metrics={"completion_rate": 0.5},
            eval_history=[],
            holdout={},
            train={"steps_per_s": 1.0},
        )

    return run


@pytest.fixture()
def git_repo(tmp_path):
    """A throwaway git checkout standing in for deepracer-studies."""
    repo = tmp_path / "studies"
    repo.mkdir()

    def git(*args):
        subprocess.run(
            [
                "git",
                "-c",
                "user.email=t@t",
                "-c",
                "user.name=t",
                "-C",
                str(repo),
                *args,
            ],
            check=True,
            capture_output=True,
        )

    git("init", "-q")
    (repo / "tracked.py").write_text("x = 1\n")
    git("add", "tracked.py")
    git("commit", "-q", "-m", "init")
    (repo / "tracked.py").write_text("x = 2\n")
    (repo / "untracked.py").write_text("y = 1\n")
    return repo


def _patch(monkeypatch, git_repo, outcomes):
    calls = []
    monkeypatch.setattr(car_timing_retrain, "run", _fake_run(outcomes, calls))
    monkeypatch.setattr(
        car_timing_retrain,
        "car_timing_spec",
        lambda variant, draw, seed: _Spec(draw, seed),
    )
    monkeypatch.setattr(car_timing_retrain, "STUDIES_ROOT", git_repo)
    return calls


def _record(root, draw):
    path = Path(root) / "logs" / f"{VARIANT}_d{draw}.result.json"
    return json.loads(path.read_text())


def test_a_flat_first_eval_is_recorded_as_a_failure_and_redrawn(
    tmp_path, monkeypatch, git_repo
):
    """Deliberately inverted 2026-10-13 (review): a failed draw now leaves a record."""
    root = tmp_path / "runs"
    calls = _patch(monkeypatch, git_repo, [1.0, 5.0, 5.0])
    result = car_timing_retrain.guarded_run(VARIANT, root=str(root))
    assert calls == [(f"{VARIANT}_d0", 0), (f"{VARIANT}_d1", 1)]
    failed = _record(root, 0)
    assert failed["takeoff_failed"] is True
    assert failed["seed"] == 0 and failed["draw"] == 0
    assert "1.00 m" in failed["reason"]
    assert failed["first_eval"]["mean_progress_m"] == 1.0
    assert failed["first_eval"]["frames"] == car_timing_retrain.EVAL_EVERY
    assert failed["run_dir"].endswith(f"{VARIANT}_d0-0-id0")
    assert _record(root, 1) == result
    assert result["draw"] == 1 and result["seed"] == 1
    assert "takeoff_failed" not in result
    assert [f["draw"] for f in result["failed_draws"]] == [0]
    assert result["failed_draws"][0]["mean_progress_m"] == 1.0


def test_each_draw_trains_with_its_own_seed(tmp_path, monkeypatch, git_repo):
    calls = _patch(monkeypatch, git_repo, [0.0, 0.0, 0.0])
    result = car_timing_retrain.guarded_run(VARIANT, root=str(tmp_path))
    seeds = [seed for _, seed in calls]
    assert seeds == [car_timing_retrain.SEED + n for n in range(3)]
    run_dirs = {
        json.loads(path.read_text())["run_dir"]
        for path in (tmp_path / "logs").glob("*.result.json")
    }
    assert len(run_dirs) == 3  # a distinct run dir per draw: nothing is overwritten
    assert result["draw"] == car_timing_retrain.FINAL_DRAWS_MAX - 1  # last always runs


def test_a_relaunch_resumes_after_the_last_failed_draw(tmp_path, monkeypatch, git_repo):
    root = tmp_path / "runs"
    calls = _patch(monkeypatch, git_repo, [1.0, RuntimeError("GPU lost")])
    with pytest.raises(RuntimeError, match="GPU lost"):
        car_timing_retrain.guarded_run(VARIANT, root=str(root))
    d0_before = (root / "logs" / f"{VARIANT}_d0.result.json").read_text()
    crashed_d1 = Path(_Spec(f"{VARIANT}_d1", 1).run_dir(str(root)))
    assert crashed_d1.is_dir()

    calls2 = _patch(monkeypatch, git_repo, [5.0])
    result = car_timing_retrain.guarded_run(VARIANT, root=str(root))
    assert calls2 == [(f"{VARIANT}_d1", 1)]  # d0 is never re-run
    assert (root / "logs" / f"{VARIANT}_d0.result.json").read_text() == d0_before
    assert result["draw"] == 1 and [f["draw"] for f in result["failed_draws"]] == [0]
    # the crashed attempt was set aside, not overwritten
    aside = list(crashed_d1.parent.glob(f"{crashed_d1.name}.crashed-*"))
    assert len(aside) == 1 and calls[0][0] == f"{VARIANT}_d0"


def test_a_recorded_success_is_reused_and_never_retrained(
    tmp_path, monkeypatch, git_repo
):
    calls = _patch(monkeypatch, git_repo, [5.0, 5.0])
    first = car_timing_retrain.guarded_run(VARIANT, root=str(tmp_path))
    again = car_timing_retrain.guarded_run(VARIANT, root=str(tmp_path))
    assert calls == [(f"{VARIANT}_d0", 0)] and again == first


def test_every_draw_snapshots_the_launcher_and_the_studies_git_state(
    tmp_path, monkeypatch, git_repo
):
    root = tmp_path / "runs"
    _patch(monkeypatch, git_repo, [1.0, 5.0])
    car_timing_retrain.guarded_run(VARIANT, root=str(root))
    module = Path(car_timing_retrain.__file__)
    for draw in (0, 1):
        launch = Path(_record(root, draw)["run_dir"]) / "_launch"
        assert (launch / module.name).read_bytes() == module.read_bytes()
        assert "+x = 2" in (launch / "studies_diff_head.patch").read_text()
        status = (launch / "studies_status.txt").read_text()
        assert " M tracked.py" in status and "?? untracked.py" in status
        assert len((launch / "studies_head.txt").read_text().strip()) == 40


def test_horizons_keep_final_d1s_seconds():
    assert round(car_timing_retrain.HORIZON_S, 2) == 3.99
    assert round(car_timing_retrain.LAM_HORIZON_S, 2) == 0.39
    assert car_timing_retrain.EVAL_EVERY == 4_375_000


def test_car_timing_lastact_routes_only_the_last_action_to_the_actor():
    """Variant C: B's routing minus v_forward (no speed sensor on the Evo)."""
    spec = car_timing_retrain.car_timing_spec("car_timing_lastact")
    assert spec.env.obs_routing["base"] == car_timing_retrain.CLASSIC_BLOCKS
    assert spec.env.obs_routing["actor"] == ("last_action",)
    assert spec.env.obs_routing["critic"] == ("*",)  # same privileged critic as B
    assert spec.policy.actor_keys == ("camera", "obs_actor")
    assert spec.policy.critic_keys == ("camera", "obs_critic")


def test_car_timing_lastact_spec_id_is_stable_and_differs_from_proprios():
    first = car_timing_retrain.car_timing_spec("car_timing_lastact").id()
    second = car_timing_retrain.car_timing_spec("car_timing_lastact").id()
    proprio = car_timing_retrain.car_timing_spec("car_timing_proprio").id()
    assert first == second
    assert first != proprio


# --- live std variant (maintenance report 2026-10-14-steering-std) -----------------

#: ids of the launched/launchable variants at seed 0, from the index version of this
#: module before the live-std variant was added (A ran as 3f3e4c3b3afb, B b3ffdbc8b766)
PINNED_IDS = {
    "car_timing_fs2": "3f3e4c3b3afb",
    "car_timing_proprio": "b3ffdbc8b766",
    "car_timing_lastact": "d2d1dc62ca33",
}


@pytest.mark.parametrize("variant", sorted(PINNED_IDS))
def test_existing_variant_spec_ids_are_unchanged(variant):
    assert car_timing_retrain.car_timing_spec(variant).id() == PINNED_IDS[variant]


def test_a_d2_spec_id_is_unchanged():
    spec = car_timing_retrain.car_timing_spec(
        "car_timing_fs2", draw="car_timing_fs2_d2", seed=2
    )
    assert spec.id() == "31f04f5195c3"


def _without(spec_dict, *paths):
    out = json.loads(json.dumps(spec_dict, default=str))
    for path in paths:
        node = out
        *head, last = path
        for key in head:
            node = node[key]
        node.pop(last)
    return out


def test_livestd_is_fs2_except_the_std_init_and_the_algorithm_class():
    from experiments.scripts.live_std import INIT_STD, PPOLiveStd

    fs2 = car_timing_retrain.car_timing_spec("car_timing_fs2")
    live = car_timing_retrain.car_timing_spec("car_timing_fs2_livestd")
    assert live.policy.distribution == {"std_range": (0.1, 1.0), "init_std": INIT_STD}
    assert live.algorithm.cls is PPOLiveStd
    assert live.algorithm.ppo == fs2.algorithm.ppo
    differing = (("policy", "distribution"), ("algorithm", "cls"), ("variant",))
    assert _without(live.to_dict(), *differing) == _without(fs2.to_dict(), *differing)
    assert live.id() != fs2.id()


def test_livestd_reaches_the_rsl_rl_runner_config():
    from experiments.scripts.live_std import PPOLiveStd

    spec = car_timing_retrain.car_timing_spec("car_timing_fs2_livestd")
    cfg = car_timing_retrain.spec_to_train_cfg(spec)
    assert cfg["algorithm"]["class_name"] is PPOLiveStd
    dist = cfg["actor"]["distribution_cfg"]
    assert dist["class_name"] == "GaussianDistribution"
    assert dist["init_std"] == 0.6 and list(dist["std_range"]) == [0.1, 1.0]


def _patch_trial(monkeypatch, git_repo, outcomes, free=(20000,)):
    calls = _patch(monkeypatch, git_repo, outcomes)
    frees = list(free)
    monkeypatch.setattr(
        car_timing_retrain,
        "_free_vram_mib",
        lambda: frees.pop(0) if len(frees) > 1 else frees[0],
    )
    monkeypatch.setattr(car_timing_retrain.time, "sleep", lambda s: None)
    return calls


def _trial_record(root, seed, variant=VARIANT):
    path = Path(root) / "logs" / f"{variant}_s{seed}.result.json"
    return json.loads(path.read_text())


def test_seed_trial_runs_every_seed_and_records_each_takeoff(
    tmp_path, monkeypatch, git_repo
):
    calls = _patch_trial(monkeypatch, git_repo, [5.0, 1.0, 6.0])
    records = car_timing_retrain.seed_trial(VARIANT, [0, 1, 2], root=str(tmp_path))
    # no stop at the first success: every seed trains, each with its own seed
    assert calls == [(f"{VARIANT}_s{s}", s) for s in (0, 1, 2)]
    assert [r["takeoff"] for r in records] == [True, False, True]
    for seed, record in zip((0, 1, 2), records):
        assert _trial_record(tmp_path, seed) == json.loads(json.dumps(record))
    failed = _trial_record(tmp_path, 1)
    assert failed["first_eval"]["mean_progress_m"] == 1.0
    assert failed["first_eval"]["frames"] == car_timing_retrain.EVAL_EVERY
    # the guarded draws' records are a separate namespace
    assert not list((tmp_path / "logs").glob(f"{VARIANT}_d*.result.json"))


def test_seed_trial_resumes_after_recorded_seeds(tmp_path, monkeypatch, git_repo):
    _patch_trial(monkeypatch, git_repo, [1.0, RuntimeError("GPU lost")])
    with pytest.raises(RuntimeError, match="GPU lost"):
        car_timing_retrain.seed_trial(VARIANT, [0, 1, 2], root=str(tmp_path))
    calls = _patch_trial(monkeypatch, git_repo, [5.0, 5.0])
    records = car_timing_retrain.seed_trial(VARIANT, [0, 1, 2], root=str(tmp_path))
    assert calls == [(f"{VARIANT}_s1", 1), (f"{VARIANT}_s2", 2)]  # s0 is never re-run
    assert [r["takeoff"] for r in records] == [False, True, True]


def test_seed_trial_waits_for_free_vram_before_each_seed(
    tmp_path, monkeypatch, git_repo
):
    need = car_timing_retrain.VRAM_NEEDED_MIB
    _patch_trial(monkeypatch, git_repo, [5.0], free=(need - 1, need - 1, need + 500))
    records = car_timing_retrain.seed_trial(VARIANT, [0], root=str(tmp_path))
    assert records[0]["free_vram_mib_at_start"] == need + 500


def test_wait_for_vram_gives_up_instead_of_waiting_forever(monkeypatch):
    monkeypatch.setattr(car_timing_retrain, "_free_vram_mib", lambda: 100)
    monkeypatch.setattr(car_timing_retrain.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="100 MiB free"):
        car_timing_retrain.wait_for_vram(7000, timeout_s=-1)
