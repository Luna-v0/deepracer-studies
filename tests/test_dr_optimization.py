"""dr_optimization: holdout-based decisions, the clean-lap gate, the reserved
test tracks, the three camera conditions and the BG-20k bank default.

Covers the 2026-11-22 fixes: load_results/aggregate read BOTH the in-loop
self-DR metrics and the DR-stripped per-track holdout; the decision gate
prefers the evaluator's clean_completion_rate with a completion_rate
fallback for legacy records and reports the basis; H2/RQ2 never see the
two proposal-reserved TEST tracks (dr_optimization.round_train_tracks); the
camera notebooks run the round-1 singleton ablation (none + each group
alone) via ablation_conditions, with a 9M early-stop ceiling; the interaction
matrix (camera_conditions) is kept for round 2. The four dr_* notebooks ship
as static unexecuted drafts (RUN=False), checked directly against the .ipynb.
"""

import glob
import importlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments import dr_optimization


def _write_record(root: Path, variant: str, seed: int, metrics: dict,
                  holdout: dict | None) -> Path:
    """Write one eval_record.json under root/variant/ and return its dir."""
    run_dir = root / variant / f"seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {"variant": variant, "seed": seed, "metrics": metrics,
               "holdout": holdout if holdout is not None else {}}
    (run_dir / "eval_record.json").write_text(json.dumps(payload))
    return run_dir


def test_load_results_reads_holdout_alongside_self_dr(tmp_path):
    """In-loop metrics AND per-track holdout both land in the frame."""
    _write_record(
        tmp_path, "alone_image", 0,
        {"completion_rate": 0.90, "mean_progress_m": 12.0,
         "offtrack_rate": 0.10},
        {"Bowtie_track": {"completion_rate": 0.40, "mean_progress_m": 6.0,
                          "offtrack_rate": 0.50},
         "New_York_Track": {"completion_rate": 0.80, "mean_progress_m": 9.0,
                            "offtrack_rate": 0.20}})
    df = dr_optimization.load_results(str(tmp_path))
    assert len(df) == 1
    row = df.iloc[0]
    # in-loop (self-DR) family, unchanged columns
    assert row["completion_rate"] == 0.90
    assert row["mean_progress_m"] == 12.0
    assert row["off_track_frac"] == 0.10  # offtrack_rate alias fixed
    # holdout (DR-stripped transfer) family
    assert row["holdout_completion"] == pytest.approx(0.60)
    assert row["holdout_completion_min"] == pytest.approx(0.40)
    assert row["holdout_progress_mean"] == pytest.approx(7.5)
    assert row["holdout_offtrack_rate"] == pytest.approx(0.35)
    assert row["holdout_n_tracks"] == 2
    # per-track breakdown columns
    assert row["holdout_completion_Bowtie_track"] == pytest.approx(0.40)
    assert row["holdout_completion_New_York_Track"] == pytest.approx(0.80)


def test_load_results_legacy_record_has_null_holdout(tmp_path):
    """Records predating Part N.3 keep working: holdout columns are None."""
    (tmp_path / "old_run").mkdir()
    (tmp_path / "old_run" / "eval_record.json").write_text(json.dumps(
        {"variant": "full", "seed": 3,
         "metrics": {"completion_rate": 0.5, "mean_progress_m": 4.0}}))
    df = dr_optimization.load_results(str(tmp_path))
    assert df.iloc[0]["holdout_completion"] is None or \
        pd.isna(df.iloc[0]["holdout_completion"])
    assert df.iloc[0]["holdout_n_tracks"] == 0


def test_aggregate_exposes_both_families(tmp_path):
    """aggregate() keeps the in-loop columns and adds the holdout means."""
    for seed, (self_c, h_a) in enumerate([(0.9, 0.4), (0.8, 0.6)]):
        _write_record(tmp_path, "alone_image", seed,
                      {"completion_rate": self_c, "mean_progress_m": 10.0},
                      {"Bowtie_track": {"completion_rate": h_a}})
    agg = dr_optimization.aggregate(dr_optimization.load_results(str(tmp_path)))
    row = agg[agg["condition"] == "alone_image"].iloc[0]
    assert row["completion_mean"] == pytest.approx(0.85)   # in-loop
    assert row["learnability_completion_mean"] == pytest.approx(0.85)
    assert row["holdout_completion_mean"] == pytest.approx(0.50)
    assert row["holdout_completion_worst"] == pytest.approx(0.40)
    assert row["n_seeds"] == 2


def _agg_frame() -> pd.DataFrame:
    """Agg-shaped frame where holdout and self-DR disagree everywhere."""
    return pd.DataFrame([
        {"condition": "alone_a", "completion_mean": 0.90,
         "completion_worst": 0.85, "holdout_completion_mean": 0.40,
         "holdout_completion_worst": 0.30},
        {"condition": "alone_b", "completion_mean": 0.55,
         "completion_worst": 0.50, "holdout_completion_mean": 0.80,
         "holdout_completion_worst": 0.71},
        {"condition": "alone_c", "completion_mean": 0.60,
         "completion_worst": 0.55, "holdout_completion_mean": 0.72,
         "holdout_completion_worst": 0.70},
        {"condition": "full", "completion_mean": 0.60,
         "completion_worst": 0.55, "holdout_completion_mean": 0.75,
         "holdout_completion_worst": 0.74},
    ])


def test_decisions_use_holdout_not_self_dr():
    """H2/RQ2 come from the holdout column; self-DR stays secondary.

    A frame without the gate columns (pre-gate aggregation) is scored on
    the legacy pooled-holdout column and reports completion_rate basis.
    """
    out = dr_optimization.decisions(_agg_frame())
    assert out["decision_basis"] == "holdout"
    assert out["decision_metric_column"] == "holdout_completion_mean"
    assert out["holdout_completion_metric"] == "completion_rate"
    # holdout: alone_b (0.80) and alone_c (0.72) clear 0.70; margin
    # best_alone 0.80 - full 0.75 = 5.0 pp.
    assert out["h2_groups_at_threshold"] == 2
    assert out["rq2_margin_pp"] == pytest.approx(5.0)
    # self-DR learnability: only alone_a (0.90) clears 0.70; margin
    # 0.90 - 0.60 = 30.0 pp — reported, never decisive.
    assert out["learnability_h2_groups_at_threshold"] == 1
    assert out["learnability_rq2_margin_pp"] == pytest.approx(30.0)


def test_decisions_fall_back_to_self_dr_without_holdout():
    """Frames with no holdout data (legacy records) still produce verdicts."""
    agg = _agg_frame().drop(columns=["holdout_completion_mean",
                                     "holdout_completion_worst"])
    out = dr_optimization.decisions(agg)
    assert out["decision_basis"] == "self_dr"
    assert out["decision_metric_column"] == "completion_mean"
    assert out["holdout_completion_metric"] is None
    assert out["h2_groups_at_threshold"] == 1
    assert out["rq2_margin_pp"] == pytest.approx(30.0)
    assert out["learnability_rq2_margin_pp"] == pytest.approx(30.0)


def test_decision_constants_unchanged():
    """E19 threshold and RQ2 margin are frozen pending the GLM review."""
    assert dr_optimization.E19_THRESHOLD == 0.70
    assert dr_optimization.RQ2_MARGIN_PP == 10.0


# --- background bank ------------------------------------------------------

def test_background_bank_default_holds_jpgs():
    """The resolved bank is the leaf dir the non-recursive glob finds jpgs in.

    The bank resolves env-override-first (DR_BACKGROUND_BANK), repo-relative
    second (``data/bg20k``); machines without a bank on disk skip.
    """
    bank = Path(dr_optimization.BACKGROUND_BANK)
    if not bank.is_dir():
        pytest.skip(f"BG-20k bank not on disk at {bank}; set "
                    "DR_BACKGROUND_BANK to the leaf image dir")
    # _load_bg_bank globs *.jpg/*.jpeg/*.png NON-recursively in this dir
    n = len(glob.glob(str(bank / "*.jpg"))
            + glob.glob(str(bank / "*.jpeg"))
            + glob.glob(str(bank / "*.png")))
    assert n > 0, f"resolved bank {bank} holds no images"


def test_background_bank_env_override(monkeypatch):
    """DR_BACKGROUND_BANK wins over the default at import time."""
    with monkeypatch.context() as m:
        m.setenv("DR_BACKGROUND_BANK", "/tmp/custom_bg_bank")
        importlib.reload(dr_optimization)
        assert dr_optimization.BACKGROUND_BANK == "/tmp/custom_bg_bank"
    importlib.reload(dr_optimization)  # restore the default for later tests
    assert dr_optimization.BACKGROUND_BANK != "/tmp/custom_bg_bank"


def test_plan_rows_background_not_blocked_by_missing_bank(tmp_path, monkeypatch):
    """With a bank on disk, background cells are not bank-blocked in plans.

    Hermetic: DR_BACKGROUND_BANK points at a tmp leaf dir holding one jpg,
    so the gate is exercised on any machine. Builds the Condition directly:
    condition_matrix() currently hits pre-existing genesis-dev stage drift
    (DomainRandomizationActions kwargs), unrelated to the bank check under
    test.
    """
    (tmp_path / "bg.jpg").write_bytes(b"")
    with monkeypatch.context() as m:
        m.setenv("DR_BACKGROUND_BANK", str(tmp_path))
        importlib.reload(dr_optimization)
        cond = dr_optimization.Condition(name="alone_background", group="background",
                                     groups=("background",), camera_ok=True,
                                     feature_ok=False, rationale="bank probe")

        def builder(c, seed, steps, eval_every):
            raise RuntimeError("spec-build stub")

        rows = dr_optimization.plan_rows(builder, conditions=(cond,), seeds=(0,),
                                     steps=100, eval_every=50, camera=True)
    importlib.reload(dr_optimization)  # restore the default for later tests
    assert len(rows) == 1
    assert "BG-20k" not in rows[0].get("reason", "")  # not bank-blocked
    assert rows[0]["status"] == "blocked"  # blocked by the stub, not the bank


# --- reserved test tracks (proposal :1828) -----------------------------------

def test_round_train_tracks_drops_reserved_test_tracks():
    """The DR pool excludes exactly the three reserved printed TEST tracks."""
    pool = dr_optimization.round_train_tracks(
        ("reinvent_base", "Oval_track", "Mexico_track", "China_track"))
    assert pool == ("Mexico_track", "China_track")
    assert dr_optimization.RESERVED_TEST_TRACKS == ("reinvent_base",
                                                    "Oval_track", "di_track")


def test_the_round_trains_on_the_curated_pool_minus_the_printed_tracks():
    """The round trains on ORIGINAL_TRACKS (62) minus the 3 printed tracks.

    The pool and holdout come from the genesis split module; car_timing_retrain
    keeps its own 7-track retrain pool untouched (it is not a selection round).
    """
    from experiments.scripts import car_timing_retrain as ct
    assert len(ct.TRAIN_TRACKS) == 7  # retrain pool itself untouched
    assert len(dr_optimization.ORIGINAL_TRACKS) == 62
    assert len(dr_optimization.TRAIN_POOL) == 59
    assert not set(dr_optimization.TRAIN_POOL) & set(dr_optimization.RESERVED_TEST_TRACKS)
    assert set(dr_optimization.TRAIN_POOL) | set(dr_optimization.RESERVED_TEST_TRACKS) \
        == set(dr_optimization.ORIGINAL_TRACKS)
    assert "di_track" in dr_optimization.RESERVED_TEST_TRACKS


# --- camera conditions re-scoped to 3 (proposal :112) ------------------------

def _stub_stage_kwargs(monkeypatch):
    """Let group_settings() build under the stale uv.lock genesis pin.

    The pinned genesis (GLM review finding 3) rejects the new
    DomainRandomizationActions kwargs. Only the constructor matters for
    the classification logic under test (Condition flags never build a
    spec here), so a permissive stand-in keeps the tests live on this
    machine; against the fixed worktree the real class is used as-is.
    """
    class _Permissive:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr(dr_optimization, "DomainRandomizationActions",
                        _Permissive)


def test_camera_conditions_returns_three_rows(monkeypatch):
    """The camera round runs none/full/selected, not all 14 rows."""
    _stub_stage_kwargs(monkeypatch)
    conds = dr_optimization.camera_conditions(None)
    assert [c.name for c in conds] == ["none", "full", "selected"]
    assert conds[0].groups == ()
    assert set(conds[1].groups) == {"camera_geometry", "image",
                                    "background", "actuators", "physics"}
    assert "track_width" not in conds[1].groups
    sel = conds[2]
    assert sel.groups == () and not sel.camera_ok and not sel.feature_ok
    assert "not fixed" in sel.rationale


def test_camera_conditions_selected_plans_na_until_confirmed():
    """A pending 'selected' row plans n/a for every seed: never auto-run."""
    pending = dr_optimization.Condition(name="selected", group=None, groups=(),
                                    camera_ok=False, feature_ok=False,
                                    rationale="Confirmed set ... not fixed")

    def builder(c, seed, steps, eval_every):
        raise AssertionError("must not build a spec for a pending row")

    rows = dr_optimization.plan_rows(builder, conditions=(pending,),
                                 seeds=(0, 1, 2), steps=100, eval_every=50,
                                 camera=True)
    assert all(r["status"] == "n/a" for r in rows)
    assert len(rows) == 3


def test_camera_conditions_confirmed_set_and_guards(monkeypatch):
    """Confirmed groups land in 'selected'; unknown/width-only handled."""
    _stub_stage_kwargs(monkeypatch)
    conds = dr_optimization.camera_conditions(("actuators", "physics"))
    assert conds[2].groups == ("actuators", "physics")
    assert conds[2].camera_ok
    width_only = dr_optimization.camera_conditions(("track_width",))[2]
    assert not width_only.camera_ok  # inert on a camera policy -> n/a
    with pytest.raises(ValueError):
        dr_optimization.camera_conditions(("gps",))  # type: ignore[arg-type]


# --- clean-lap holdout gate ----------------------------------------------------

def test_holdout_completions_clean_first_with_fallback():
    """_holdout_completions prefers clean, falls back, flags mixed."""
    h = {"a": {"completion_rate": 0.8, "clean_completion_rate": 0.5},
         "b": {"completion_rate": 0.6, "clean_completion_rate": 0.3}}
    vals, basis = dr_optimization._holdout_completions(h)
    assert sorted(vals) == [0.3, 0.5]
    assert basis == "clean_completion_rate"
    legacy = {"a": {"completion_rate": 0.8}, "b": {"completion_rate": 0.6}}
    vals, basis = dr_optimization._holdout_completions(legacy)
    assert sorted(vals) == [0.6, 0.8] and basis == "completion_rate"
    mixed = {"a": {"completion_rate": 0.8, "clean_completion_rate": 0.5},
             "b": {"completion_rate": 0.6}}
    vals, basis = dr_optimization._holdout_completions(mixed)
    assert sorted(vals) == [0.5, 0.6] and basis == "mixed"
    assert dr_optimization._holdout_completions({}) == ([], None)
    # A track that reported nothing usable is skipped, not zero-filled.
    vals, basis = dr_optimization._holdout_completions(
        {"a": {}, "b": {"completion_rate": 0.7}})
    assert vals == [0.7] and basis == "completion_rate"


def _agg_from_holdout(tmp_path, holdout: dict) -> pd.DataFrame:
    """Aggregate one 'full' record whose holdout carries `holdout`."""
    _write_record(tmp_path, "full", 0,
                  {"completion_rate": 0.9, "mean_progress_m": 10.0}, holdout)
    return dr_optimization.aggregate(dr_optimization.load_results(str(tmp_path)))


def test_gate_prefers_clean_completion_rate(tmp_path):
    """Records with the evaluator's clean key gate on clean laps."""
    agg = _agg_from_holdout(tmp_path, {
        "Bowtie_track": {"completion_rate": 0.80,
                         "clean_completion_rate": 0.40},
        "arctic_open": {"completion_rate": 0.60,
                        "clean_completion_rate": 0.20}})
    row = agg[agg["condition"] == "full"].iloc[0]
    assert row["holdout_completion_mean"] == pytest.approx(0.70)  # descriptive
    assert row["holdout_gate_completion_mean"] == pytest.approx(0.30)
    assert row["holdout_gate_completion_worst"] == pytest.approx(0.30)
    out = dr_optimization.decisions(agg)
    assert out["decision_basis"] == "holdout"
    assert out["decision_metric_column"] == "holdout_gate_completion_mean"
    assert out["holdout_completion_metric"] == "clean_completion_rate"


def test_gate_falls_back_to_completion_rate_for_legacy(tmp_path):
    """Pre-clean-key records still gate: on completion_rate, basis noted."""
    agg = _agg_from_holdout(tmp_path, {"Bowtie_track": {"completion_rate": 0.8}})
    row = agg[agg["condition"] == "full"].iloc[0]
    assert row["holdout_gate_completion_mean"] == pytest.approx(0.8)
    out = dr_optimization.decisions(agg)
    assert out["decision_metric_column"] == "holdout_gate_completion_mean"
    assert out["holdout_completion_metric"] == "completion_rate"


def test_gate_reports_mixed_basis(tmp_path):
    """Partly clean-keyed frames report 'mixed' rather than hiding it."""
    agg = _agg_from_holdout(tmp_path, {
        "Bowtie_track": {"completion_rate": 0.80,
                         "clean_completion_rate": 0.40},
        "arctic_open": {"completion_rate": 0.60}})
    row = agg[agg["condition"] == "full"].iloc[0]
    assert row["holdout_gate_completion_mean"] == pytest.approx(0.5)
    out = dr_optimization.decisions(agg)
    assert out["holdout_completion_metric"] == "mixed"


def test_load_results_legacy_record_gate_is_none(tmp_path):
    """No holdout dict at all -> gate columns are None, not zero."""
    (tmp_path / "old_run").mkdir()
    (tmp_path / "old_run" / "eval_record.json").write_text(json.dumps(
        {"variant": "full", "seed": 3,
         "metrics": {"completion_rate": 0.5, "mean_progress_m": 4.0}}))
    df = dr_optimization.load_results(str(tmp_path))
    row = df.iloc[0]
    assert pd.isna(row["holdout_gate_completion"])
    assert row["holdout_gate_basis"] is None or pd.isna(row["holdout_gate_basis"])
    assert not row["holdout_uses_clean"]


# --- shipped notebooks (static drafts) -----------------------------------------

def test_shipped_notebooks_are_unexecuted_and_correct():
    """The four dr_* drafts ship unexecuted, RUN=False, with the fixed protocol.

    The notebooks are static published artifacts; the generator that produced
    them is internal scaffolding kept outside the repo, so these invariants are
    checked directly against the shipped .ipynb files rather than by regeneration.
    """
    import ast as _ast

    nb_dir = Path(__file__).resolve().parent.parent / "experiments" / "notebooks"
    names = ["dr_e2e.ipynb", "dr_feature.ipynb",
             "dr_distill.ipynb", "dr_frozen_cnn.ipynb"]
    for name in names:
        nb = json.loads((nb_dir / name).read_text())
        assert nb["nbformat"] == 4
        src = "\n".join("".join(c["source"]) for c in nb["cells"])
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            assert cell["execution_count"] is None
            assert cell["outputs"] == []
            _ast.parse("".join(cell["source"]))
        assert "RUN = False" in src
        # the corrected condition counts: no stale applicable-count labels
        assert "13 applicable" not in src and "12 applicable" not in src
        assert "14 DR conditions" not in src
        # reserved test tracks never train/select; pool comes from the constants
        assert "tracks=ct.TRAIN_TRACKS" not in src
        assert "round_train_tracks(ct.TRAIN_TRACKS)" not in src
        assert "TRAIN = cfg.TRAIN_POOL" in src
        assert "tracks=TRAIN" in src
        # self-contained: config (constants) is the ONLY shared import; the
        # condition matrix, run loop, aggregation, decisions and plots are inlined
        assert "import config as cfg" in src
        for shared in ("dr_optimization", "car_timing_retrain", "distill_camera"):
            assert f"import {shared}" not in src
            assert f"from {shared}" not in src
        # run_matrix is always scoped to the notebook's CONDITIONS
        assert "conditions=CONDITIONS" in src
        # round-1 budget: 9M ceiling + graceful early stopping wired in
        assert "ABLATION_STEPS" in src
        assert "EARLY_STOP" in src
        assert "early_stop=" in src
        assert "singleton ablation" in src
    for cam in ("dr_e2e.ipynb", "dr_distill.ipynb", "dr_frozen_cnn.ipynb"):
        src = (nb_dir / cam).read_text()
        assert "ablation_conditions" in src
        # CONFIRMED_GROUPS survives only as the round-2 handoff prose
        assert "CONFIRMED_GROUPS" in src
        assert "camera_conditions" not in src
    frozen = (nb_dir / "dr_frozen_cnn.ipynb").read_text()
    assert "Optional analysis" in frozen
    assert "not part of the RQ2 round" in frozen
    feature = (nb_dir / "dr_feature.ipynb").read_text()
    assert "singleton ablation" in feature
    assert "RQ2 round itself" not in feature


def test_display_frames_render_the_plan_and_features():
    """conditions_frame/settings_frame show the round-1 plan and live DR values."""
    conds = dr_optimization.ablation_conditions()
    cf = dr_optimization.conditions_frame(conds)
    assert list(cf.index) == [c.name for c in conds]
    assert cf.loc["none"].tolist() == ["-"] * len(dr_optimization.GROUPS)
    assert cf.loc["alone_camera_geometry", "camera_geometry"] == "on"
    assert cf.loc["alone_camera_geometry", "image"] == "-"
    sf = dr_optimization.settings_frame()
    assert set(sf["group"]) == set(dr_optimization.GROUPS)
    assert {"group", "channel", "setting", "value"} <= set(sf.columns)
    assert len(sf) > 0
    fc = dr_optimization.ablation_conditions(dr_optimization.FEATURE_GROUPS, camera=False)
    fcf = dr_optimization.conditions_frame(fc, dr_optimization.FEATURE_GROUPS)
    assert list(fcf.columns) == list(dr_optimization.FEATURE_GROUPS)


def test_notebooks_open_with_a_code_rendered_intro_table():
    """Every dr_* notebook displays conditions_frame/settings_frame before the RUN gate."""
    nb_dir = Path(__file__).resolve().parents[1] / "experiments" / "notebooks"
    for name in ("dr_e2e", "dr_feature", "dr_distill", "dr_frozen_cnn", "dr_perception"):
        nb = json.loads((nb_dir / f"{name}.ipynb").read_text())
        code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        intro = next((s for s in code if "conditions_frame" in s), None)
        assert intro is not None, f"{name}: no code-rendered intro table"
        assert "settings_frame" in intro
        gate_idx = next(i for i, s in enumerate(code) if s.lstrip().startswith("if RUN"))
        assert code.index(intro) < gate_idx, f"{name}: intro must precede the RUN gate"


def test_config_matches_the_package_constants():
    """The notebooks' config and dr_optimization.settings must not drift.

    The notebooks read config; the package/tests read settings. Both define
    the same budget, seeds, pool and thresholds, so a change to one must reach
    the other.
    """
    from experiments.scripts import config as cfg

    assert cfg.SEEDS == dr_optimization.SEEDS
    assert cfg.ABLATION_STEPS == dr_optimization.ABLATION_STEPS
    assert cfg.EARLY_STOP == dr_optimization.EARLY_STOP
    assert cfg.E19_THRESHOLD == dr_optimization.E19_THRESHOLD
    assert cfg.RQ2_MARGIN_PP == dr_optimization.RQ2_MARGIN_PP
    assert cfg.GROUPS == dr_optimization.GROUPS
    assert cfg.FEATURE_GROUPS == dr_optimization.FEATURE_GROUPS
    assert cfg.RESERVED_TEST_TRACKS == dr_optimization.RESERVED_TEST_TRACKS
    assert cfg.TRAIN_POOL == dr_optimization.TRAIN_POOL
    assert cfg.KFOLD_N_SPLITS == 5 and cfg.KFOLD_SEED == 0
    assert cfg.KFOLD_TEST_FRACTION == 0.2
