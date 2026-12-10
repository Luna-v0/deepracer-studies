"""Verification for the five dr_ablation_l1 notebooks.

Dry-run plan/grid/fold checks, per-condition spec behaviour (modality and
enabled DR groups), engine-cell drift guards across the four PPO fronts, the
frozen_cnn launch refusal, and a STUBBED END-TO-END run that executes EVERY
cell of feature, e2e and perception with fake trainers writing synthetic
records — proving RESULTS/FINALISTS read the tuned studies, not the frozen
GRID. MLflow smokes use a temporary file store, never the user's ./mlruns.

Run: env -u PYTHONPATH .venv/bin/python -m pytest tests/test_dr_ablation_l1_notebooks.py -v
"""

import hashlib
import io
import json
import math
import os
import re
import sys
import zlib
from contextlib import redirect_stdout
from pathlib import Path

import pytest

STUDIES = Path(__file__).resolve().parents[1]
NB_DIR = STUDIES / "experiments/dr_optimization/dr_ablation_l1"
if str(STUDIES) not in sys.path:
    sys.path.insert(0, str(STUDIES))

#: Expected condition counts per front (none + each applicable group alone).
EXPECTED = {
    "e2e": {"conditions": 6, "cells": 150, "fold_size": 11},
    "feature": {"conditions": 4, "cells": 100, "fold_size": 11},
    "distill": {"conditions": 6, "cells": 150, "fold_size": 11},
    "frozen_cnn": {"conditions": 6, "cells": 150, "fold_size": 11},
    "perception": {"conditions": 4, "cells": 100, "fold_size": None},
}

#: The four PPO fronts share these cells; they must never drift.
PPO_ARCHS = ("distill", "e2e", "feature", "frozen_cnn")

#: Marker -> shared code cell that must be byte-identical across PPO_ARCHS.
#: The CV/HPO engine is no longer inline: it is imported from
#: deepracer_genesis.experiment (see test_engine_imported_not_inlined).
SHARED_CELL_MARKERS = {
    "metrics": "def _track_completions",
    "demo": "DEMO_PLAN = pd.DataFrame",
    "results": "def _record_provenance",
    "finalists": "def study_winner",
    "plot": "ax.set_title",
}


def _cells(arch):
    """Load a notebook's cells as (type, source) pairs."""
    nb = json.loads((NB_DIR / f"{arch}.ipynb").read_text())
    return [(c["cell_type"], "".join(c["source"])) for c in nb["cells"]]


def _plan_index(cells):
    """Index of the dry-run plan cell (the last cell the dry tests execute)."""
    for i, (kind, src) in enumerate(cells):
        if kind == "code" and "PLAN = pd.DataFrame" in src:
            return i
    raise AssertionError("notebook has no dry-run PLAN cell")


def _cond_names(conditions):
    """Condition names from either (name, groups) pairs or objects with .name."""
    return [c[0] if isinstance(c, tuple) else c.name for c in conditions]


def _prepare(arch, monkeypatch, tmp_path, workdir=None):
    """Isolate env/cwd/sys.path and force a fresh constants import."""
    store = tmp_path / "mlruns"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file://{store}")
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("DRG_MLFLOW", "0")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.chdir(workdir or NB_DIR)  # notebooks run from their own folder
    for path in (NB_DIR, STUDIES / "experiments/scripts"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    # Fresh constants/config per notebook so C/cfg pick up the temp URI and path.
    for mod in ("constants", "config"):
        sys.modules.pop(mod, None)


def _exec_through_plan(arch, monkeypatch, tmp_path):
    """Exec code cells 0..plan-index in a fresh namespace; return it.

    Args:
        arch: Notebook stem (e2e/feature/distill/frozen_cnn/perception).
        monkeypatch: pytest fixture (cwd + env isolation).
        tmp_path: pytest fixture; hosts the temporary MLflow file store.

    Returns:
        The executed namespace (PLAN, GRID, FOLDS, CONDITIONS, ...), plus
        ``_shown`` (displayed objects) and ``_stdout`` (captured prints).
    """
    _prepare(arch, monkeypatch, tmp_path)
    cells = _cells(arch)
    idx = _plan_index(cells)
    shown = []
    out = io.StringIO()
    ns = {"__name__": "__main__", "display": lambda *a, **k: shown.append(a)}
    with redirect_stdout(out):
        for i, (kind, src) in enumerate(cells[: idx + 1]):
            if kind != "code":
                continue
            try:
                exec(compile(src, f"{arch}.ipynb cell {i}", "exec"), ns)
            except Exception as e:
                raise AssertionError(
                    f"{arch} cell {i} failed: {type(e).__name__}: {e}") from e
    ns["_shown"] = shown
    ns["_plan_index"] = idx
    ns["_stdout"] = out.getvalue()
    return ns


def _exec_all(arch, monkeypatch, tmp_path, after_cell=None):
    """Execute EVERY code cell of a notebook against stubbed trainers.

    Args:
        arch: Notebook stem to execute end to end.
        monkeypatch: pytest fixture (cwd + env isolation).
        tmp_path: Working directory; all run roots land under it.
        after_cell: Optional hook ``(index, source, ns)`` run after each code
            cell executes (used to swap in the perception train_one stub).

    Returns:
        The executed namespace, plus ``_shown`` and ``_raised`` (indices of
        cells that raised RuntimeError by design, e.g. a blocked launch).
    """
    _prepare(arch, monkeypatch, tmp_path, workdir=tmp_path)
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cells = _cells(arch)
    shown = []
    raised = []
    ns = {"__name__": "__main__", "display": lambda *a, **k: shown.append(a)}
    for i, (kind, src) in enumerate(cells):
        if kind != "code":
            continue
        try:
            exec(compile(src, f"{arch}.ipynb cell {i}", "exec"), ns)
        except RuntimeError as e:
            # only the frozen_cnn launch cell may raise by design
            if "raise RuntimeError(BACKEND_BLOCKED)" not in src:
                raise AssertionError(
                    f"{arch} cell {i} failed: RuntimeError: {e}") from e
            raised.append((i, str(e)))
        except Exception as e:
            raise AssertionError(
                f"{arch} cell {i} failed: {type(e).__name__}: {e}") from e
        if after_cell is not None:
            after_cell(i, src, ns)
    ns["_shown"] = shown
    ns["_raised"] = raised
    return ns


# ---------------------------------------------------------------------------
# Dry-run plan / grid / folds
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", sorted(EXPECTED))
def test_plan_counts_and_folds(arch, monkeypatch, tmp_path):
    """Study plan, cell grid, fold coverage, reserved tracks, unique run dirs."""
    exp = EXPECTED[arch]
    ns = _exec_through_plan(arch, monkeypatch, tmp_path)
    plan = ns["PLAN"]
    grid = ns["GRID"] if "GRID" in ns else plan
    folds = ns["FOLDS"]
    conditions = ns["CONDITIONS"]
    seeds = ns["SEEDS"]
    reserved = set(ns["PRINTED_TRACKS"]) | set(ns["HOLDOUT_TRACKS"])

    # condition count and the mandatory-Optuna study plan
    names = _cond_names(conditions)
    assert len(conditions) == exp["conditions"], names
    assert names[0] == "none"
    assert len(seeds) == 5
    if arch != "perception":
        # the PPO fronts publish the study plan plus the cell grid behind it
        assert len(plan) == len(conditions), len(plan)
        assert (plan["mode"] == "optuna").all()
        assert plan["n_trials"].gt(0).all()
        assert (plan["status"] == "planned").all()

    # the cell grid behind the studies
    assert len(grid) == exp["cells"], len(grid)
    assert len(grid) == len(conditions) * len(folds) * len(seeds)
    assert (grid["status"] == "planned").all()

    # fold coverage
    flat = [t for f in folds for t in f]
    assert len(flat) == len(set(flat)), "folds overlap"
    if arch == "perception":
        k = ns["K"]
        available = ns["AVAILABLE"]
        assert k == min(5, len(available))
        assert len(folds) == k
        assert set(flat) == set(available)
        assert len(grid) == 4 * k * 5
    else:
        assert len(folds) == 5
        assert all(len(f) == exp["fold_size"] for f in folds)
        assert set(flat) == set(ns["POOL"])
        assert len(ns["POOL"]) == 55

    # zero reserved tracks in ANY train/val split (grid rows + fold tuples)
    assert not (reserved & set(flat)), "reserved track inside a fold"
    for _, row in grid.iterrows():
        assert not (reserved & set(row["train_units"])), row["run_dir"]
        assert not (reserved & set(row["val_units"])), row["run_dir"]
        assert set(row["train_units"]).isdisjoint(row["val_units"])

    # unique run dirs, all under the front's root
    assert grid["run_dir"].is_unique
    root = ns["ROOT"]
    assert all(str(d).startswith(root) for d in grid["run_dir"])
    if arch != "perception":
        assert grid["spec_id"].is_unique
        assert (grid["n_train"] == 44).all()
        assert (grid["n_val"] == 11).all()
    # every condition x fold x seed combination appears exactly once
    keys = list(zip(grid["condition"], grid["fold"], grid["seed"]))
    assert len(keys) == len(set(keys))


# ---------------------------------------------------------------------------
# Behaviour: per-condition specs, dry-run planning, contracts
# ---------------------------------------------------------------------------

FRONT_GROUPS = {"feature": "GROUPS_FEATURE", "e2e": "GROUPS_CAMERA",
                "distill": "GROUPS_CAMERA", "frozen_cnn": "GROUPS_CAMERA"}
FRONT_MODALITY = {"feature": "feature", "e2e": "camera",
                  "distill": "camera", "frozen_cnn": "camera"}


def _dr_active(d: dict, group: str) -> bool:
    """Whether a built spec dict shows one DR group actually enabled.

    Args:
        d: ``ExperimentSpec.to_dict()`` of a built condition spec.
        group: The DR group name to probe.

    Returns:
        True when the group's knobs are live in the spec.
    """
    odr, adr = d["obs_dr"], d["action_dr"]
    if group == "camera_geometry":
        return bool(odr["camera_jitter"])
    if group == "image":
        return "brightness" in odr["image_aug"] and bool(odr["appearance"])
    if group == "background":
        return "background" in odr["image_aug"]
    if group == "actuators":
        return bool(adr["steer_noise"]) or bool(adr["latency_ms"])
    if group == "physics":
        return bool(odr["physics"])
    if group == "track_width":
        tw = (odr["physics"] or {}).get("track_width_scale")
        return tw is not None and list(tw) != [1.0, 1.0]
    raise AssertionError(f"unknown group {group}")


@pytest.mark.parametrize("arch", sorted(FRONT_GROUPS))
def test_condition_specs_match_enabled_groups(arch, monkeypatch, tmp_path):
    """Each condition's built spec enables exactly its own DR groups."""
    ns = _exec_through_plan(arch, monkeypatch, tmp_path)
    vocab = tuple(getattr(ns["C"], FRONT_GROUPS[arch]))
    fold = ns["FOLDS"][0]
    for name, groups in ns["CONDITIONS"]:
        exp = ns["build_experiment"](name, groups, tune=False)
        row, spec = next(iter(exp._cells()))
        assert row["status"] == "planned" and spec is not None, row
        d = spec.to_dict()
        assert d["env"]["modality"] == FRONT_MODALITY[arch], name
        if arch == "frozen_cnn":
            assert d["encoder"]["kind"] == "frozen_cnn", name
            assert d["encoder"]["checkpoint"] == ns["C"].FROZEN_CKPT
            assert d["encoder"]["output_dim"] == ns["C"].FROZEN_DIM
        else:
            assert d["encoder"]["kind"] == "none", name
        for g in vocab:
            expected = g in groups
            if arch == "feature" and g == "physics":
                # physics and track_width share ONE physics stage, so the
                # stage's presence marks either group being enabled
                expected = bool({"physics", "track_width"} & set(groups))
            assert _dr_active(d, g) is expected, f"{name}: group {g}"
        # the engine pins the eval tracks to the fold; training is pool-minus-fold
        assert tuple(d["eval"]["real_tracks"]) == tuple(fold), name
        assert set(d["env"]["tracks"]) == set(ns["POOL"]) - set(fold), name
        if arch == "distill":
            # the frozen distill recipe rides in the spec: ppo block + params
            assert d["algorithm"]["ppo"]["lr"] == ns["C"].DISTILL_LR, name
            assert d["algorithm"]["params"]["init_std"] == ns["C"].INIT_STD
            assert (d["algorithm"]["params"]["gradient_length"]
                    == ns["C"].GRADIENT_LENGTH)


def test_distill_run_fn_forwards_every_searched_key(monkeypatch, tmp_path):
    """run_distill receives each HYPERSPACE key read back from the spec."""
    import inspect

    from deepracer_genesis.experiment.rsl_backend import distill_train_cfg
    ns = _exec_through_plan("distill", monkeypatch, tmp_path)
    # the search space is exactly what the distill trainer can consume
    assert set(ns["HYPERSPACE"]) == {"lr", "init_std", "gradient_length",
                                     "epochs"}
    consumable = set(inspect.signature(distill_train_cfg).parameters)
    assert set(ns["HYPERSPACE"]) <= consumable, consumable

    captured = {}

    def fake_run_distill(spec, teacher_ckpt=None, root="runs", **kw):
        captured.update(kw)
        captured["teacher_ckpt"] = teacher_ckpt
        return None

    ns["run_distill"] = fake_run_distill
    hp = {**ns["DISTILL_BEST"], "lr": 7e-4, "init_std": 0.42,
          "gradient_length": 12, "epochs": 3}
    exp = ns["build_experiment"]("none", (), tune=False)
    spec = exp._build_spec(exp.conditions[0], 0, hp,
                           exp._train_units(ns["FOLDS"][0]), ns["FOLDS"][0])
    ns["RUN_FN"](spec, "runs")
    assert captured["lr"] == pytest.approx(7e-4)
    assert captured["epochs"] == 3
    assert captured["init_std"] == pytest.approx(0.42)
    assert captured["gradient_length"] == 12
    assert captured["early_stop"] == ns["C"].EARLY_STOP
    assert captured["teacher_ckpt"] == ns["C"].TEACHER_CKPT


@pytest.mark.parametrize("arch", sorted(EXPECTED))
def test_dry_run_plans_without_training(arch, monkeypatch, tmp_path):
    """plan() on both engine classes plans only: a raising run_fn is never hit."""
    ns = _exec_through_plan(arch, monkeypatch, tmp_path)
    calls = []

    def boom(*a, **k):
        calls.append((a, k))
        raise AssertionError("trained during a dry run")

    exp = ns["build_experiment"]("none", (), tune=False)
    if arch == "perception":
        ns["train_one"] = boom
    else:
        exp.run_fn = boom
    rows = exp.plan()
    assert rows and all(r["status"] == "planned" for r in rows)
    assert not calls
    search = ns["build_experiment"]("none", ())
    plan = search.plan()
    assert plan[0]["mode"] == "optuna" and plan[0]["status"] == "planned"
    assert not calls
    # neither dry path created a study or touched the storage
    assert not (Path(ns["ROOT"]) / "study.db").exists()


@pytest.mark.parametrize("arch", sorted(EXPECTED))
def test_no_gates_single_config_native_tracking(arch):
    """No RUN/TUNE gate, one shared config, tracking contract, plan-only demo."""
    cells = _cells(arch)
    code_src = "\n".join(src for kind, src in cells if kind == "code")
    assert not re.search(r"\bRUN\s*=", code_src), "RUN gate found"
    assert "if RUN" not in code_src
    assert not re.search(r"\bTUNE\s*=", code_src), "TUNE gate found"
    assert "import config" not in code_src, "second config module imported"
    assert "sys.path" not in code_src, "sys.path juggling is not needed"
    assert 'os.environ["MLFLOW_TRACKING_URI"] = C.MLFLOW_TRACKING_URI' in code_src
    if arch == "perception":
        # supervised front: no rsl hook, the driver is the single writer
        assert code_src.count("mlflow.start_run") == 1
        assert "mlflow.set_experiment(GROUP)" in code_src
        assert "mlflow.log_artifacts" in code_src
    else:
        # PPO fronts: native hook owns tracking; no manual mlflow calls
        assert "mlflow.start_run" not in code_src
        assert "mlflow.log_metrics" not in code_src
        assert 'GROUP = f"{C.MLFLOW_EXPERIMENT}/{ARCH}"' in code_src
        # the engine is imported from genesis, never inlined (dedicated test)
        assert "tune_hp" not in code_src
    # the executable run table is cell 2; every markdown cell is one line
    assert [k for k, _ in cells[:3]] == ["markdown", "code", "code"]
    table = cells[2][1]
    assert "RUN_TABLE = pd.DataFrame" in table and "display(RUN_TABLE)" in table
    assert all(len(src.strip().splitlines()) == 1
               for kind, src in cells if kind == "markdown")
    # the standalone HPO demo cell plans only: it must not tune or refit, so
    # the baseline arm cannot consume a second search budget
    demo = [src for kind, src in cells if kind == "code" and "DEMO_PLAN" in src]
    assert len(demo) == 1, "expected exactly one plan-only demo cell"
    assert ".tune()" not in demo[0]
    assert "refit(" not in demo[0]
    assert "study.optimize" not in demo[0]
    if arch == "frozen_cnn":
        # blocked front: BLOCKED in the title and in every RUN_TABLE row, and
        # the launch cell refuses instead of calling dr_ablation
        assert "BLOCKED" in cells[0][1]
        assert '"status": "BLOCKED"' in table
        launch = [src for kind, src in cells if kind == "code"
                  and re.search(r"^raise RuntimeError\(BACKEND_BLOCKED\)$",
                                src, re.M)]
        assert len(launch) == 1, "frozen_cnn launch cell must refuse"
        assert "dr_ablation(CONDITIONS" not in code_src
        assert "run_ablation(" not in code_src
    else:
        # launch cell exists and is ungated (executed by the user, not here)
        assert any("dry_run=False" in src for kind, src in cells if kind == "code")


def test_shared_cells_identical_across_ppo_fronts():
    """Shared-cell drift guard: the shared cells are byte-identical across fronts."""
    for label, marker in SHARED_CELL_MARKERS.items():
        per_arch = {}
        for arch in PPO_ARCHS:
            matches = [src for kind, src in _cells(arch)
                       if kind == "code" and marker in src]
            assert len(matches) == 1, (arch, label, len(matches))
            per_arch[arch] = hashlib.sha1(matches[0].encode()).hexdigest()
        assert len(set(per_arch.values())) == 1, (label, per_arch)


@pytest.mark.parametrize("arch", sorted(EXPECTED))
def test_engine_imported_not_inlined(arch):
    """The CV/HPO engine is imported from genesis, never defined inline."""
    code_src = "\n".join(src for kind, src in _cells(arch) if kind == "code")
    for cls in ("KFoldExperiment", "HPOSearch",
                "KFoldPerceptionExperiment", "HPOSearchPerception"):
        assert f"class {cls}" not in code_src, f"{arch} inlines {cls}"
    assert "from deepracer_genesis.experiment import" in code_src
    blocks = re.findall(
        r"from deepracer_genesis\.experiment import \(([^)]*)\)", code_src)
    engine = [b for b in blocks if "KFoldExperiment" in b]
    assert engine, f"{arch} has no genesis engine import block"
    for name in ("KFoldExperiment", "HPOSearch", "run_ablation"):
        assert any(name in b for b in engine), f"{arch} does not import {name}"


# ---------------------------------------------------------------------------
# frozen_cnn: blocked, honest, runnable top-to-bottom except the launch
# ---------------------------------------------------------------------------

def test_frozen_cnn_refuses_to_launch(monkeypatch, tmp_path):
    """The blocked front runs to the end but refuses the launch, once, clearly."""
    from deepracer_genesis.experiment import rsl_backend
    real_calls = []
    monkeypatch.setattr(rsl_backend, "run_rsl",
                        lambda *a, **k: real_calls.append((a, k)))
    ns = _exec_all("frozen_cnn", monkeypatch, tmp_path)

    # exactly one cell raised by design: the launch refusal
    assert len(ns["_raised"]) == 1, ns["_raised"]
    idx, msg = ns["_raised"][0]
    assert "run.py:114" in msg and "rsl_supported" in msg, msg
    assert "BLOCKED" in msg

    # run_rsl was NEVER called with an encoder spec (or any spec)
    assert not real_calls
    with pytest.raises(RuntimeError, match="BLOCKED"):
        ns["RUN_FN"](object(), "runs")

    # the built specs are genuinely unsupported by the backend
    exp = ns["build_experiment"]("none", (), tune=False)
    _, spec = next(iter(exp._cells()))
    assert not rsl_backend.rsl_supported(spec)

    # RUN_TABLE and the title mark the front BLOCKED
    assert (ns["RUN_TABLE"]["status"] == "BLOCKED").all()
    assert "BLOCKED" in _cells("frozen_cnn")[0][1]

    # downstream cells stay honest: no results, no finalists, no silent refit
    assert ns["RESULTS"].empty
    assert ns["FINALISTS"] == []
    assert ns["WINNERS"] == {}
    with pytest.raises(RuntimeError, match="no completed Optuna study"):
        ns["winning_hp"]("none", ())


# ---------------------------------------------------------------------------
# Constants / store / corpus contracts
# ---------------------------------------------------------------------------

def test_folder_has_exactly_seven_files():
    """Five CV notebooks, the offline-distillation notebook and constants.py.

    A real run cannot break this: the MLflow sqlite store lives under the repo
    run root (constants._MLFLOW_STORE_DIR) and every other artifact (study.db,
    ledger, run dirs, plots) lands under the front's ROOT, never here.
    """
    names = sorted(p.name for p in NB_DIR.iterdir()
                   if p.is_file() and not p.name.startswith("."))
    assert names == sorted([
        "constants.py", "distill_offline.ipynb", "e2e.ipynb", "feature.ipynb",
        "distill.ipynb", "frozen_cnn.ipynb", "perception.ipynb",
    ]), names


def test_constants_match_shared_config():
    """Pin the notebooks' constants file to experiments/scripts/config.py."""
    from experiments.scripts import config as cfg

    sys.path.insert(0, str(NB_DIR))
    sys.modules.pop("constants", None)
    import constants as C  # noqa: E402

    same = ["SEEDS", "ABLATION_STEPS", "EVAL_EVERY_DIVISOR",
            "E19_THRESHOLD", "KFOLD_N_SPLITS", "KFOLD_SEED", "OPTUNA_N_TRIALS",
            "OPTUNA_TRIAL_SEEDS", "HOLDOUT_TRACKS", "PRINTED_TRACKS", "GROUPS",
            "NUM_ENVS", "RESOLUTION", "CAMERA_FOV_DEG", "CAMERA_TILT_DEG",
            "CAMERA_FRAME_STACK", "CONTROL_DT_S", "TARGET_SPEED",
            "REWARD_SCALES", "PPO_BEST", "HORIZON_S", "LAM_HORIZON_S",
            "TEACHER_CKPT", "INIT_STD", "DISTILL_LR", "GRADIENT_LENGTH",
            "BACKGROUND_BANK", "DR_VALUES"]
    for name in same:
        assert getattr(C, name) == getattr(cfg, name), name
    # EARLY_STOP intentionally DIFFERS from the shared config: the L1 fronts
    # stop on the study's own quantity (clean laps, reported by the periodic
    # in-loop eval) and drop the dead min_steps floor — (patience + 1) x
    # eval_every = 6M steps is structural. The shared config keeps the legacy
    # completion_rate plateau rule until the owner syncs it.
    assert C.EARLY_STOP == {"metric": "clean_completion_rate", "patience": 3,
                            "min_steps": 0, "min_delta": 0.0}
    assert cfg.EARLY_STOP["metric"] == "completion_rate"
    # frozen_cnn constants derive from the e2e front's actual run root
    prefix = f"{C.ROOTS['e2e']}/{C.MLFLOW_EXPERIMENT}/e2e/none"
    assert C.FROZEN_CKPT_GLOB.startswith(prefix)
    assert C.FROZEN_CKPT.startswith(prefix)
    assert C.FROZEN_DIM == 128
    # the supervised budget lives only in the notebooks' constants file
    assert C.PERCEPTION_EPOCHS == 8
    assert C.PERCEPTION_BATCH == 64
    assert C.GROUPS_FEATURE == cfg.FEATURE_GROUPS
    assert C.GROUPS_PERCEPTION == ("camera_geometry", "image", "background")
    assert C.GROUPS_CAMERA == ("camera_geometry", "image", "background",
                              "actuators", "physics")


def test_default_mlflow_store_is_sqlite_under_run_root(monkeypatch):
    """The default store is sqlite under the repo run root, not the notebook dir."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    if str(NB_DIR) not in sys.path:
        sys.path.insert(0, str(NB_DIR))
    sys.modules.pop("constants", None)
    import constants as C  # noqa: E402

    uri = C.MLFLOW_TRACKING_URI
    assert uri.startswith("sqlite:///"), uri
    db = Path(uri[len("sqlite:///"):])
    assert db == STUDIES / "runs" / "dr_ablation_l1" / "mlflow.db", db
    assert db.parent != NB_DIR


def test_mlflow_smoke_temp_store(tmp_path, monkeypatch):
    """Round-trip params/metrics/artifacts on a temporary file store.

    Proves the store the notebooks point at works end to end; never touches
    the user's ./mlruns or the default sqlite store.
    """
    import mlflow
    from mlflow.tracking import MlflowClient

    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    store = tmp_path / "mlruns"
    uri = f"file://{store}"
    mlflow.set_tracking_uri(uri)
    exp_name = "dr_ablation_l1/e2e"
    exp_id = mlflow.create_experiment(exp_name)
    art = tmp_path / "eval_record.json"
    art.write_text(json.dumps({"holdout": {"track_a": {"completion_rate": 0.9}}}))
    with mlflow.start_run(experiment_id=exp_id, run_name="e2e-none-f0-s0") as run:
        mlflow.log_params({"architecture": "e2e", "condition": "none",
                           "fold": 0, "seed": 0, "steps": 9_000_000})
        mlflow.log_metric("eval.clean_completion_mean", 0.9)
        mlflow.log_artifact(str(art))
        run_id = run.info.run_id
    client = MlflowClient(tracking_uri=uri)
    got = client.get_run(run_id)
    assert got.data.params["architecture"] == "e2e"
    assert got.data.params["steps"] == "9000000"
    assert got.data.metrics["eval.clean_completion_mean"] == 0.9
    names = [f.path for f in client.list_artifacts(run_id)]
    assert "eval_record.json" in names
    assert client.get_experiment_by_name(exp_name) is not None
    assert store.exists()
    assert not (STUDIES / "mlruns").exists() or uri != f"file://{STUDIES / 'mlruns'}"


def test_perception_corpus_resolution(monkeypatch, tmp_path):
    """Perception folds use only real corpora; holdout gaps are named honestly."""
    ns = _exec_through_plan("perception", monkeypatch, tmp_path)
    data_root = Path(ns["ds_mod"].DATA_ROOT)
    assert data_root == STUDIES / "experiments/data", data_root
    for t in ns["AVAILABLE"]:
        assert (data_root / f"{t}_proof" / "meta.json").is_file()
    for t in ns["MISSING"]:
        assert not (data_root / f"{t}_proof" / "meta.json").is_file()
    # honest reporting: K is the largest valid fold count, never faked to 5
    assert ns["K"] == min(ns["C"].KFOLD_N_SPLITS, len(ns["AVAILABLE"]))
    assert ns["EPOCHS"] == ns["C"].PERCEPTION_EPOCHS == 8
    assert ns["BATCH"] == ns["C"].PERCEPTION_BATCH == 64
    # holdout coverage: the available/missing split covers the protocol tracks,
    # at least one corpus exists for refit, and today exactly two are missing
    hold = set(ns["HOLDOUT_TRACKS"])
    assert set(ns["HOLDOUT_AVAILABLE"]) | set(ns["HOLDOUT_MISSING"]) == hold
    assert not set(ns["HOLDOUT_AVAILABLE"]) & set(ns["HOLDOUT_MISSING"])
    assert ns["HOLDOUT_AVAILABLE"], "refit would have nothing to read"
    assert len(ns["HOLDOUT_MISSING"]) == 2, ns["HOLDOUT_MISSING"]
    # the RUN_TABLE caveat line names every missing holdout corpus, and the
    # executed cell printed them
    missing_cell = ", ".join(ns["HOLDOUT_MISSING"])
    assert set(ns["RUN_TABLE"]["holdout missing"].iloc[0].split(", ")) \
        == set(ns["HOLDOUT_MISSING"]), missing_cell
    for t in ns["HOLDOUT_MISSING"]:
        assert t in ns["_stdout"], t
    # no PPO 9M claim in the perception notebook (calls, not comments)
    code_src = "\n".join(s for k, s in _cells("perception") if k == "code")
    assert "ABLATION_STEPS" not in code_src
    assert "run_rsl(" not in code_src
    assert "run_distill(" not in code_src


# ---------------------------------------------------------------------------
# STUBBED END-TO-END: every cell executes; the studies drive RESULTS/FINALISTS
# ---------------------------------------------------------------------------

def _make_ppo_stub(calls):
    """Fake run_rsl/run_distill writing a synthetic eval_record.json per cell.

    Args:
        calls: List the stub appends one provenance dict to per cell.

    Returns:
        A drop-in trainer with the real run_rsl signature; the synthetic score
        rises with lr toward 8e-4 so tuned trials beat the frozen baseline.
    """
    from deepracer_genesis.experiment.evaluator import EvalRecord

    def stub(spec, root="runs", on_eval=None, early_stop=None, **kw):
        run_dir = spec.run_dir(root)
        os.makedirs(run_dir, exist_ok=True)
        base = 0.30 + 0.04 * (zlib.crc32(spec.variant.encode()) % 5)
        lr = float(spec.algorithm.ppo.get("lr", 3e-4))
        base += 0.25 * math.exp(
            -((math.log10(lr) - math.log10(8e-4)) ** 2) / 0.3)
        holdout = {}
        for t in spec.eval.real_tracks:
            jitter = 0.02 * ((zlib.crc32(t.encode()) + spec.seed) % 5) / 4.0
            v = min(1.0, max(0.0, base + jitter))
            holdout[t] = {"completion_rate": v, "clean_completion_rate": v,
                          "halt_rate": 0.0, "flip_rate": 0.0}
        record = EvalRecord(spec_id=spec.id(), spec=spec.to_dict(),
                            seed=spec.seed, group=spec.group,
                            variant=spec.variant,
                            metrics={"completion_rate": base,
                                     "clean_completion_rate": base},
                            eval_history=[], holdout=holdout,
                            train={"backend": "stub"})
        record.save(run_dir)
        (Path(run_dir) / "model.pt").write_bytes(b"stub")
        calls.append({"run_dir": run_dir, "variant": spec.variant,
                      "seed": spec.seed,
                      "real_tracks": tuple(spec.eval.real_tracks),
                      "train_tracks": tuple(spec.env.tracks),
                      "early_stop": early_stop})
        return record

    return stub


def _make_perception_stub(calls):
    """Fake train_one writing a synthetic perception_record.json per cell.

    Args:
        calls: List the stub appends one provenance dict to per cell.

    Returns:
        A drop-in trainer with the real train_one signature; the synthetic
        rmse drops with lr toward 3e-4 so tuned trials beat the frozen recipe.
    """
    def stub(condition, seed, train_tracks, val_tracks, run_dir, *, epochs=8,
             device=None, hp=None, select_epoch_on_val=True):
        name, groups = condition
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        lr = float((hp or {}).get("lr", 1e-4))
        rmse = 0.40 + 0.03 * (zlib.crc32(name.encode()) % 4)
        rmse -= 0.15 * math.exp(
            -((math.log10(lr) - math.log10(3e-4)) ** 2) / 0.4)
        rmse = max(0.01, rmse + 0.01 * (seed % 3) / 2.0)
        rec = {"variant": name, "condition": name, "seed": seed,
               "groups": list(groups), "status": "done",
               "run_dir": str(run_dir),
               "checkpoint": str(run_dir / "model.pt"),
               "epochs": epochs, "train_stacks": 1000,
               "train_tracks": list(train_tracks),
               "val_tracks": list(val_tracks),
               "best_val_mse": rmse * rmse,
               "select_epoch_on_val": select_epoch_on_val,
               **({"hp": dict(hp)} if hp else {}),
               "rmse_channels": {"steer": rmse, "speed": rmse},
               "rmse_mean": rmse, "normalized_mse": rmse}
        (run_dir / "perception_record.json").write_text(
            json.dumps(rec, indent=2))
        (run_dir / "model.pt").write_bytes(b"stub")
        calls.append({"run_dir": str(run_dir), "condition": name, "seed": seed,
                      "val_tracks": tuple(val_tracks),
                      "train_tracks": tuple(train_tracks),
                      "select_epoch_on_val": select_epoch_on_val,
                      "hp": dict(hp or {})})
        return rec

    return stub


@pytest.mark.parametrize("arch", ["feature", "e2e", "perception"])
def test_stubbed_end_to_end_reads_tuned_studies(arch, monkeypatch, tmp_path):
    """Execute EVERY cell with stub trainers; the studies must drive selection.

    Asserts: RESULTS is non-empty and covers the tuned trials (hp beyond the
    frozen recipe, run dirs beyond the GRID, all five refit seeds); exactly one
    study per condition with equal trial counts (the demo cell plans only);
    FINALISTS are the studies' best_value winners and winning_hp merges their
    best_params; refit reads only the holdout tracks and never selects the
    perception epoch on them.
    """
    import optuna

    calls = []
    after = None
    if arch == "perception":
        stub = _make_perception_stub(calls)

        def after(i, src, ns):  # noqa: E306 - swap right after the definition
            if "def train_one(" in src:
                ns["train_one"] = stub
    else:
        from deepracer_genesis.experiment import rsl_backend
        stub = _make_ppo_stub(calls)
        monkeypatch.setattr(rsl_backend, "run_rsl", stub)
        monkeypatch.setattr(rsl_backend, "run_distill", stub)

    ns = _exec_all(arch, monkeypatch, tmp_path, after_cell=after)
    assert not ns["_raised"], ns["_raised"]
    C = ns["C"]
    cond_names = _cond_names(ns["CONDITIONS"])

    # --- RESULTS: non-empty, and it covers the TUNED trials ------------------
    results = ns["RESULTS"]
    assert not results.empty, "RESULTS must be non-empty after a stubbed launch"
    cv = results[results["mode"] == "cv"]
    refit = results[results["mode"] == "refit"]
    assert not cv.empty and not refit.empty
    # tuned-trial cells exist beyond the frozen GRID's run dirs ...
    grid_dirs = set(ns["GRID"]["run_dir"])
    assert set(cv["run_dir"]) - grid_dirs, "RESULTS missed the tuned trials"
    # ... carry more than the frozen recipe's hp ...
    for cond, g in cv.groupby("condition"):
        hps = {json.dumps(h, sort_keys=True, default=str) for h in g["hp"]}
        assert len(hps) > 1, f"{cond}: only the frozen recipe reached RESULTS"
    # ... and the winner refits cover all five seeds (not just seed 0)
    assert set(cv["seed"]) == set(C.OPTUNA_TRIAL_SEEDS)
    assert set(refit["seed"]) == set(C.SEEDS)
    assert set(results["condition"]) == set(cond_names)

    # --- one study per condition, equal trial counts (no double-tuned arm) ---
    storage = f"sqlite:///{Path(ns['ROOT']) / 'study.db'}"
    names = optuna.study.get_all_study_names(storage=storage)
    assert sorted(names) == sorted(cond_names), names
    best = {}
    for n in names:
        st = optuna.load_study(study_name=n, storage=storage)
        assert len(st.trials) == C.OPTUNA_N_TRIALS, (n, len(st.trials))
        assert any(t.state == optuna.trial.TrialState.COMPLETE
                   for t in st.trials), n
        best[n] = st.best_value

    # --- FINALISTS come from the study winners, never from the GRID ----------
    # every study maximizes: completion directly, perception via -rmse
    reverse = True
    expected = [n for n, _ in sorted(best.items(), key=lambda kv: kv[1],
                                     reverse=reverse)[:2]]
    assert list(ns["FINALISTS"]) == expected, ns["FINALISTS"]
    groups_of = dict(ns["CONDITIONS"])
    for n in expected:
        st = optuna.load_study(study_name=n, storage=storage)
        base = ns["BASE_HP"] if arch == "perception" \
            else ns["build_experiment"](n, groups_of[n]).experiment.base_hp
        assert ns["winning_hp"](n, groups_of[n]) == {**base, **st.best_params}
    # winning_hp refuses (never silently refits the frozen recipe) without one
    optuna.delete_study(study_name=expected[0], storage=storage)
    with pytest.raises(RuntimeError, match="no completed Optuna study"):
        ns["winning_hp"](expected[0], groups_of[expected[0]])

    # --- refit reads ONLY the holdout tracks ----------------------------------
    hold = set(ns["HOLDOUT_AVAILABLE"] if arch == "perception"
               else ns["HOLDOUT_TRACKS"])
    pool = set(ns["AVAILABLE"] if arch == "perception" else ns["POOL"])
    assert ns["REFIT_ROWS"], "finalist refit produced no rows"
    for row in ns["REFIT_ROWS"]:
        assert set(row["val_units"]) == hold, row["run_dir"]
        assert set(row["train_units"]) == pool, row["run_dir"]
    assert {r["condition"] for r in ns["REFIT_ROWS"]} == set(expected)
    assert {r["seed"] for r in ns["REFIT_ROWS"]} == set(C.SEEDS)
    # no search/CV cell ever touched a holdout track, and perception never
    # selects its epoch on the holdout (fixed epochs there, best-val on folds)
    for c in calls:
        if arch == "perception":
            is_refit = set(c["val_tracks"]) == hold
            assert c["select_epoch_on_val"] == (not is_refit), c["run_dir"]
            assert not (set(c["train_tracks"]) & hold), c["run_dir"]
        else:
            if set(c["real_tracks"]) != hold:
                assert not (set(c["real_tracks"]) & hold), c["run_dir"]
            assert not (set(c["train_tracks"]) & hold), c["run_dir"]

    # --- launch outcomes: every condition done; isolation never had to fire ---
    assert [r["status"] for r in ns["OUTCOMES"]] == ["done"] * len(cond_names)

    # --- PPO fronts: early stop is bound to the study's own quantity ----------
    if arch != "perception":
        assert C.EARLY_STOP["metric"] == "clean_completion_rate"
        assert C.EARLY_STOP["min_steps"] == 0
        assert calls and all(c["early_stop"] == C.EARLY_STOP for c in calls)
