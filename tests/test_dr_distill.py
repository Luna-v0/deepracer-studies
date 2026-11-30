"""dr_distill: the distilled-camera DAgger front (spec, resume, ledger, CLI).

Covers the E34 plan constants, spec_for's shape/grouping against the accepted
car_timing_fs2 env, the resume/skip logic, the ledger append against the
patched seam, the facade star-import parity, and the argparse surface — all
CPU-only, never launching a training.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.scripts import distill_camera as dc
from experiments.scripts import dr_distill


# --- constants --------------------------------------------------------------

def test_constants_mirror_the_e34_plan():
    assert dc.GROUP == "distill_camera" and dc.ROOT == "runs/distill_camera"
    assert dc.SEEDS == (0, 1)
    assert (dc.TOTAL_STEPS, dc.EVAL_EVERY, dc.NUM_ENVS) == (
        9_000_000, 1_500_000, 128)
    assert dc.INIT_STD == 0.3 and dc.DISTILL_LR == 3e-4
    assert dc.GRADIENT_LENGTH == 24  # divides genesis' 24 steps/iter
    assert dc.LEDGER == Path(dc.ROOT, "ledger.jsonl").as_posix()


def test_teacher_ckpt_is_the_pre_registered_safe_recipe_stage1():
    assert "/runs/safe_recipe_20261111/ckpt/stage1/safe_wide_s4/" in (
        dc.TEACHER_CKPT)
    assert dc.TEACHER_CKPT.endswith("model_008978432.pt")


def test_base_tracks_is_the_seven_track_safe_recipe_set():
    tracks = dc.base_tracks()
    assert len(tracks) == 7 and tracks[0] == "reinvent_base"
    from experiments.scripts.car_timing_retrain import TRAIN_TRACKS
    assert tracks == tuple(TRAIN_TRACKS)


# --- spec_for shape ----------------------------------------------------------

def test_spec_for_shape_grouping_and_defaults(monkeypatch, tmp_path):
    # hermetic teacher: spec_for's require_path gate must see an existing
    # checkpoint on any machine (the real *.pt is gitignored).
    teacher = tmp_path / "teacher.pt"
    teacher.write_bytes(b"")
    monkeypatch.setattr(dr_distill, "TEACHER_CKPT", str(teacher))
    spec = dc.spec_for(3, backend="cpu", num_envs=4, steps=96, eval_every=0,
                       holdout=())
    assert spec.group == dc.GROUP and spec.seed == 3
    assert spec.run_dir(dc.ROOT).startswith(f"{dc.ROOT}/{dc.GROUP}/distill_s3-3-")
    full = dc.spec_for(3, backend="cpu", num_envs=4, steps=96, eval_every=0)
    assert tuple(full.eval.real_tracks) == tuple(dc.HOLDOUT_TRACKS)
    assert tuple(full.env.tracks) == dc.base_tracks()


# --- resume / skip logic ------------------------------------------------------

def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def test_resume_path_prefers_model_last(tmp_path):
    _touch(tmp_path / "model_250.pt")
    _touch(tmp_path / "model_last.pt")
    assert dc.resume_path(str(tmp_path)).endswith("model_last.pt")


def test_resume_path_falls_back_to_newest_iter(tmp_path):
    _touch(tmp_path / "model_100.pt")
    _touch(tmp_path / "model_250.pt")
    _touch(tmp_path / "model_something.pt")  # interval names only
    assert dc.resume_path(str(tmp_path)).endswith("model_250.pt")


def test_resume_path_and_finished_on_fresh_dir(tmp_path):
    assert dc.resume_path(str(tmp_path)) is None
    assert not dc.finished(str(tmp_path))
    _touch(tmp_path / "model.pt")
    assert not dc.finished(str(tmp_path))  # needs the eval record too


def test_finished_needs_ckpt_and_record(tmp_path):
    _touch(tmp_path / "model.pt")
    _touch(tmp_path / "eval_record.json")
    assert dc.finished(str(tmp_path))
    assert dc.resume_path(str(tmp_path)) is None  # done: nothing to resume


def test_run_seed_skips_finished_without_training(tmp_path, monkeypatch):
    """The seam test: a stubbed front must never reach run_distill."""
    def boom(*args, **kwargs):
        raise AssertionError("run_distill must not launch for a done seed")

    monkeypatch.setattr(dr_distill, "run_distill", boom)
    spec = dc.spec_for(0, backend="cpu", num_envs=2, steps=48, eval_every=0,
                       holdout=())
    run_dir = Path(spec.run_dir(str(tmp_path)))
    _touch(run_dir / "model.pt")
    _touch(run_dir / "eval_record.json")
    monkeypatch.setattr(dr_distill, "spec_for",
                        lambda seed, *, steps=None: spec)
    out = dc.run_seed(0, root=str(tmp_path), steps=48)
    assert out == {"seed": 0, "status": "skipped", "run_dir": str(run_dir)}


# --- ledger --------------------------------------------------------------------

def test_append_ledger_writes_one_json_line(tmp_path, monkeypatch):
    ledger = tmp_path / "nested" / "ledger.jsonl"
    monkeypatch.setattr(dr_distill, "LEDGER", str(ledger))
    dc._append_ledger({"seed": 1, "status": "done"})
    dc._append_ledger({"seed": 2, "status": "skipped"})
    rows = [json.loads(line) for line in
            ledger.read_text(encoding="utf-8").splitlines()]
    assert [r["seed"] for r in rows] == [1, 2]
    assert all("ts" in r for r in rows)


# --- facade parity ---------------------------------------------------------------

_OLD_TOP_LEVEL = [
    "TEACHER_CKPT", "ROOT", "GROUP", "SEEDS", "TOTAL_STEPS", "EVAL_EVERY",
    "NUM_ENVS", "INIT_STD", "DISTILL_LR", "GRADIENT_LENGTH", "LEDGER",
    "spec_for", "base_tracks", "resume_path", "finished", "run_seed",
    "_append_ledger", "smoke", "_read_scalars", "main",
    "argparse", "dataclasses", "glob", "json", "os", "time", "Sequence",
    "Path", "run_distill", "HOLDOUT_TRACKS", "car_timing_spec",
]


@pytest.mark.parametrize("name", _OLD_TOP_LEVEL)
def test_facade_reexports_every_old_top_level_name(name):
    assert hasattr(dc, name) and name in dc.__all__
    assert getattr(dc, name) is getattr(dr_distill, name)


def test_star_import_parity_between_facades():
    ns_mod, ns_pkg = {}, {}
    exec("from experiments.scripts.distill_camera import *", ns_mod)
    exec("from experiments.scripts.dr_distill import *", ns_pkg)
    ns_mod = {k: v for k, v in ns_mod.items() if not k.startswith("__")}
    ns_pkg = {k: v for k, v in ns_pkg.items() if not k.startswith("__")}
    assert set(ns_mod) == set(ns_pkg) == set(dc.__all__)
    assert all(ns_mod[k] is ns_pkg[k] for k in ns_mod)


# --- CLI surface -------------------------------------------------------------

def test_cli_help_carries_the_front_description(capsys):
    with pytest.raises(SystemExit) as exc:
        dc.main(["--help"])
    assert exc.value.code == 0
    assert "Distilled camera student" in capsys.readouterr().out


def test_cli_requires_a_subcommand(capsys):
    with pytest.raises(SystemExit) as exc:
        dc.main([])
    assert exc.value.code == 2
    assert "{smoke,run}" in capsys.readouterr().err


def test_cli_smoke_routes_kwargs_to_the_facade(monkeypatch, capsys):
    seen = {}

    def fake_smoke(**kwargs):
        seen.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(dr_distill, "smoke", fake_smoke)
    assert dc.main(["smoke", "--num-envs", "3", "--iters", "2",
                    "--backend", "cpu", "--root", "runs/x"]) == 0
    assert seen == {"num_envs": 3, "iters": 2, "backend": "cpu",
                    "root": "runs/x"}
    assert json.loads(capsys.readouterr().out) == {"ok": True}


def test_cli_run_loops_seeds_and_appends(monkeypatch, capsys):
    calls = []

    def fake_run_seed(seed, *, root, steps):
        calls.append((seed, root, steps))
        return {"seed": seed, "status": "skipped", "run_dir": f"{root}/{seed}"}

    monkeypatch.setattr(dr_distill, "run_seed", fake_run_seed)
    assert dc.main(["run", "--seeds", "0", "1", "--steps", "96",
                    "--root", "runs/loop"]) == 0
    assert calls == [(0, "runs/loop", 96), (1, "runs/loop", 96)]
    printed = capsys.readouterr().out
    assert "[distill] seed 0 ..." in printed
    arr = json.loads(printed[printed.rindex("\n[") + 1:])
    assert [o["seed"] for o in arr] == [0, 1]
