"""dr_perception: the observation-side DR round (camera/image/background).

Covers the round-1 singleton ablation slice (none + each observation
group alone; the interaction cells are round 2), the group→frame-space
mapping, the clean_completion_rate holdout fallback, the plan/record
plumbing against the frozen dr_optimization rules, and (when the rollout
corpus is on disk) one DR dataset smoke.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments import dr_optimization as P
from experiments.scripts import dr_perception as dp


def _stub_settings():
    """Rebuild dr_optimization's six-group settings without touching the
    actuation stage (uv.lock's pinned genesis predates those kwargs;
    GLM finding 3). Values are copied from the live group_settings()."""
    return {
        "camera_geometry": P.GroupDR(camera={
            "camera_jitter": {"pitch_deg": 2.0, "pos_m": 0.01,
                              "fov_deg": (38.0, 52.0)},
            "camera_mount_height_m": (-0.03, -0.02),
        }),
        "image": P.GroupDR(
            camera={
                "brightness": (0.7, 1.3), "contrast": (0.8, 1.2),
                "saturation": (0.8, 1.2), "hue": 0.05, "blur": 0.3,
                "noise": 0.02, "gamma": (0.85, 1.15), "white_balance": 0.10,
                "vignette": 0.15, "shot_noise": 0.02, "cutout": 0.05,
                "frame_drop": 0.05, "latency_steps": 1,
            },
            extra=(P.DomainRandomizationTrackAppearance(strength=0.6),),
        ),
        "background": P.GroupDR(extra=(P.BackgroundDR(0.5, "BANK"),),
                                needs_camera=True),
        "actuators": P.GroupDR(),
        "physics": P.GroupDR(),
        "track_width": P.GroupDR(rand={"track_width": (0.85, 1.15)}),
    }


@pytest.fixture()
def stubbed(monkeypatch):
    """Group settings without the pinned-genesis drift; cache cleared."""
    monkeypatch.setattr(P, "group_settings", _stub_settings)
    monkeypatch.setattr(dp, "_OBSERVATION_GROUPS", None)
    yield
    monkeypatch.setattr(dp, "_OBSERVATION_GROUPS", None)


# --- matrix and group mapping ---------------------------------------------

def test_observation_groups_are_the_three_camera_side_groups(stubbed):
    assert dp.observation_groups() == ("camera_geometry", "image",
                                       "background")


def test_perception_matrix_shape(stubbed):
    names = [c.name for c in dp.perception_matrix()]
    assert names == ["none", "alone_camera_geometry", "alone_image",
                     "alone_background"]
    assert all(c.camera_ok for c in dp.perception_matrix())


def test_perception_matrix_is_the_singleton_ablation_slice(stubbed):
    """Round 1 composes the shared ablation slice, no interaction cells."""
    assert dp.perception_matrix() == P.ablation_conditions(
        dp.observation_groups(), camera=True)
    assert not [c.name for c in dp.perception_matrix()
                if c.name == "full" or c.name.startswith("full_minus")]


def test_none_condition_maps_to_no_dr(stubbed):
    cond = next(c for c in dp.perception_matrix() if c.name == "none")
    cfg = dp.offline_aug_config(cond)
    assert cfg["image_aug"] == {} and cfg["geometry"] == {}
    assert cfg["latency_steps"] == 0 and cfg["frame_drop"] == 0.0


def test_camera_geometry_maps_to_crop_and_shift(stubbed):
    cond = next(c for c in dp.perception_matrix()
                if c.name == "alone_camera_geometry")
    geo = dp.offline_aug_config(cond)["geometry"]
    assert geo["crop"] == pytest.approx(1 - 38.0 / 52.0)
    assert geo["shift_frac"] == pytest.approx(2.0 / dp.RENDER_FOV_DEG)
    assert dp.offline_aug_config(cond)["image_aug"] == {}


def test_image_maps_to_photometric_and_temporal(stubbed):
    cond = next(c for c in dp.perception_matrix() if c.name == "alone_image")
    cfg = dp.offline_aug_config(cond)
    assert cfg["image_aug"]["brightness"] == (0.7, 1.3)
    assert "background" not in cfg["image_aug"]
    assert cfg["latency_steps"] == 1 and cfg["frame_drop"] == 0.05
    assert cfg["geometry"] == {}
    assert cfg["uncovered"] == ("image:DomainRandomizationTrackAppearance",)


def test_background_maps_to_sky_replace_keys(stubbed):
    cond = next(c for c in dp.perception_matrix()
                if c.name == "alone_background")
    cfg = dp.offline_aug_config(cond)
    assert cfg["image_aug"]["background"] == 0.5
    assert cfg["image_aug"]["background_dir"] == "BANK"
    assert cfg["latency_steps"] == 0


def test_interaction_cells_merge_consistently(stubbed):
    """Round-2 condition_matrix cells still merge the alone configs via
    offline_aug_config, so the later full-matrix round reads stay correct."""
    m = {c.name: dp.offline_aug_config(c)
         for c in P.condition_matrix(dp.observation_groups(), camera=True)}
    for key in ("latency_steps", "frame_drop"):
        assert m["full"][key] == max(m["alone_camera_geometry"][key],
                                     m["alone_image"][key],
                                     m["alone_background"][key])
    assert m["full"]["image_aug"].keys() >= (
        m["alone_image"]["image_aug"].keys()
        | m["alone_background"]["image_aug"].keys())
    minus_bg = set(m["full_minus_background"]["image_aug"])
    assert "background" not in minus_bg and "brightness" in minus_bg
    assert m["full_minus_camera_geometry"]["geometry"] == {}


# --- holdout metric rules ---------------------------------------------------

def test_pick_completion_prefers_clean_laps():
    assert dp.pick_completion({"clean_completion_rate": 0.42,
                               "completion_rate": 0.55}) == 0.42
    assert dp.pick_completion({"completion_rate": 0.55}) == 0.55
    assert dp.pick_completion({"mean_progress_m": 3.0}) is None
    assert dp.pick_completion({}) is None


def test_gate_values_labels_basis():
    assert dp._gate_values({}) == ([], None)
    v, b = dp._gate_values({"a": {"clean_completion_rate": 0.5}})
    assert v == [0.5] and b == "clean_completion_rate"
    v, b = dp._gate_values({"a": {"completion_rate": 0.5}})
    assert v == [0.5] and b == "completion_rate"
    v, b = dp._gate_values({"a": {"clean_completion_rate": 0.8},
                            "b": {"completion_rate": 0.6}})
    assert v == [0.8, 0.6] and b == "mixed"


def test_e19_track_rule_needs_two_tracks():
    two = dp.e19_track_rule({"a": {"clean_completion_rate": 0.8},
                             "b": {"completion_rate": 0.7},
                             "c": {"completion_rate": 0.5}})
    assert two["tracks_at_threshold"] == 2 and two["passes_e19"]
    one = dp.e19_track_rule({"a": {"completion_rate": 0.9},
                             "b": {"completion_rate": 0.3}})
    assert not one["passes_e19"]
    none = dp.e19_track_rule({"a": {}})
    assert none["tracks_at_threshold"] == 0 and not none["passes_e19"]


# --- plan / records / protocol plumbing -------------------------------------

def test_plan_matrix_blocked_rows(stubbed, monkeypatch, tmp_path):
    monkeypatch.setattr(P, "BACKGROUND_BANK", str(tmp_path / "no_bank"))
    (tmp_path / "sentinel.txt").write_text("x")  # dir exists, has no jpgs
    rows = dp.plan_matrix(conditions=dp.perception_matrix(),
                          seeds=(0,), root=str(tmp_path / "runs"))
    by = {r["condition"]: r for r in rows}
    assert by["alone_background"]["status"] == "blocked"
    assert "BG-20k" in by["alone_background"]["reason"]
    assert by["none"]["status"] in ("planned", "blocked")
    assert by["none"]["aug_summary"]["image_aug"] == []


def test_plan_matrix_planned_with_bank_and_data(stubbed, monkeypatch,
                                                tmp_path):
    (tmp_path / "bg.jpg").write_bytes(b"\xff\xd8")
    monkeypatch.setattr(P, "BACKGROUND_BANK", str(tmp_path))
    monkeypatch.setattr(dp, "resolve_dataset_tracks",
                        lambda: (("a",), ("b",), []))
    rows = dp.plan_matrix(seeds=(0, 1), root=str(tmp_path / "runs"))
    assert len(rows) == 8  # 4 ablation conditions x 2 seeds
    assert {r["status"] for r in rows} == {"planned"}
    assert all("epochs" in r for r in rows)
    assert next(r for r in rows if r["condition"] == "alone_background")[
        "aug_summary"]["image_aug"] == ["background", "background_dir"]


def _write_record(root: Path, cond: str, seed: int, holdout: dict,
                  rmse: float = 0.2):
    d = root / cond / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "perception_record.json").write_text(json.dumps(
        {"variant": cond, "condition": cond, "seed": seed, "status": "done",
         "groups": [cond], "rmse_mean": rmse, "normalized_mse": 1.1,
         "holdout": holdout}))
    return d


def test_load_perception_results_and_dr_optimization_rules(tmp_path):
    _write_record(tmp_path, "alone_image", 0,
                  {"Bowtie_track": {"clean_completion_rate": 0.80,
                                    "completion_rate": 0.90,
                                    "mean_progress_m": 10.0,
                                    "offtrack_rate": 0.1},
                   "New_York_Track": {"completion_rate": 0.60,
                                      "mean_progress_m": 8.0}},
                  rmse=0.20)
    _write_record(tmp_path, "alone_image", 1,
                  {"Bowtie_track": {"clean_completion_rate": 0.60},
                   "New_York_Track": {"clean_completion_rate": 0.90}},
                  rmse=0.30)
    _write_record(tmp_path, "none", 0,
                  {"Bowtie_track": {"clean_completion_rate": 0.75},
                   "New_York_Track": {"clean_completion_rate": 0.55}},
                  rmse=0.10)
    df = dp.load_perception_results(str(tmp_path))
    assert len(df) == 3
    # clean_completion_rate wins over completion_rate on the gate column;
    # the plain per-track column keeps the legacy laps-with-late-halts read
    first = df[(df["seed"] == 0) & (df["condition"] == "alone_image")].iloc[0]
    assert first["holdout_completion_Bowtie_track"] == pytest.approx(0.90)
    assert first["holdout_clean_completion_Bowtie_track"] == pytest.approx(0.80)
    assert first["holdout_gate_completion_Bowtie_track"] == pytest.approx(0.80)
    assert first["holdout_gate_basis"] == "mixed"
    assert first["holdout_completion"] == pytest.approx(0.70)
    agg = P.aggregate(df)
    dec = P.decisions(agg)
    assert dec["decision_basis"] == "holdout"
    assert dec["decision_metric_column"] == "holdout_gate_completion_mean"
    # alone_image seed-mean gate = 0.725 >= threshold -> 1 at threshold
    assert dec["h2_groups_at_threshold"] == 1
    tab = dp.rmse_table(str(tmp_path))
    assert set(tab["condition"]) == {"alone_image", "none"}
    assert tab[tab["condition"] == "alone_image"]["rmse_mean"].iloc[
        0] == pytest.approx(0.25)


def test_plan_matrix_marks_finished_rows_done(tmp_path, stubbed):
    _write_record(tmp_path / "runs", "alone_image", 0, {})
    rows = dp.plan_matrix(conditions=tuple(c for c in dp.perception_matrix()
                                           if c.name == "alone_image"),
                          seeds=(0,), root=str(tmp_path / "runs"))
    assert rows[0]["status"] == "done"


def test_combined_frame_spans_both_halves(tmp_path, monkeypatch):
    pol = tmp_path / "dr_feature"
    _write_record(tmp_path / "dr_perception", "alone_image", 0,
                  {"Bowtie_track": {"clean_completion_rate": 0.75}})
    d = pol / "alone_physics" / "seed0"
    d.mkdir(parents=True)
    (d / "eval_record.json").write_text(json.dumps(
        {"variant": "alone_physics", "seed": 0,
         "metrics": {"completion_rate": 0.9},
         "holdout": {"Bowtie_track": {"completion_rate": 0.72}}}))
    df = dp.combined_conditions_frame(roots=[str(pol)],
                                      perception_root=str(
                                          tmp_path / "dr_perception"))
    assert sorted(df["condition"]) == ["alone_image", "alone_physics"]
    agg = P.aggregate(df)
    dec = P.decisions(agg)
    assert dec["h2_groups_at_threshold"] == 2  # one per pipeline half


def test_missing_records_are_not_zero(tmp_path):
    _write_record(tmp_path, "alone_image", 0, {})  # done, no holdout yet
    df = dp.load_perception_results(str(tmp_path))
    assert df["holdout_completion"].isna().all()
    assert int(df["holdout_n_tracks"].iloc[0]) == 0


# --- geometry sampler -------------------------------------------------------

def test_sample_geometry_bounds_and_determinism():
    rng1 = np.random.default_rng([0, 1])
    rng2 = np.random.default_rng([0, 1])
    geo = {"crop": 0.25, "shift_frac": 0.04}
    a = dp._sample_geometry(rng1, geo)
    b = dp._sample_geometry(rng2, geo)
    assert a == b
    scale, tx, ty = a
    assert 0.75 <= scale <= 1.0
    room = 1.0 - scale
    assert abs(tx) <= min(room, geo["shift_frac"]) + 1e-12
    assert abs(ty) <= min(room, geo["shift_frac"]) + 1e-12


# --- dataset smoke (needs the rollout corpus on disk) ------------------------

_STUDIES = Path(__file__).resolve().parents[1]
_HAS_DATA = (_STUDIES / "experiments/data/Mexico_track_proof/meta.json"
             ).is_file()


@pytest.fixture()
def corpus(monkeypatch):
    """Point the genesis dataset module at studies/experiments/data."""
    from deepracer_genesis.perception import dataset as ds_mod

    root = _STUDIES / "experiments/data"
    monkeypatch.setattr(ds_mod, "DATA_ROOT", root)
    monkeypatch.setattr(ds_mod, "CACHE", root / "cache")


@pytest.mark.skipif(not _HAS_DATA, reason="rollout corpus not on disk")
def test_dr_dataset_shapes_range_and_determinism(corpus, stubbed):
    import torch

    cond = next(c for c in dp.perception_matrix() if c.name == "alone_image")
    dr = dp.offline_aug_config(cond)
    ds = dp.DRPerceptionDataset(("Mexico_track_proof",), dr, seed=0)
    assert len(ds) > 0
    frames, target = ds[0]
    assert frames.shape == (3 * ds.k, 120, 160)
    assert frames.dtype == torch.float32 and target.shape[0] == 7
    assert -1e-6 <= float(frames.min()) and float(frames.max()) <= 1 + 1e-6
    again = ds[0]
    assert torch.equal(again[0], frames)  # (seed, index) stream reproduces

    plain = dp.DRPerceptionDataset(("Mexico_track_proof",), {}, seed=0)
    assert len(plain) == len(ds) or len(ds) <= len(plain)  # latency filter
    # the alone_image config shifts stacks by latency_steps=1; stacks near
    # an episode start drop out, so the DR set cannot exceed the plain one
    assert len(ds) <= len(dp.DRPerceptionDataset(
        ("Mexico_track_proof",), {"latency_steps": 0}, seed=0))


def test_recipe_constants_mirror_genesis_train_cnn():
    """Genesis experiments/perception/train_cnn.py (read-only) is the
    recipe of record; the round retrains with identical settings."""
    assert (dp.EPOCHS, dp.BATCH, dp.LR, dp.WEIGHT_DECAY) == (8, 64, 1e-4,
                                                             1e-4)
    assert dp.VAL_MAX == 60_000 and dp.STRIDE == 1


def test_train_tracks_exclude_printed_test_tracks():
    assert "reinvent_base" not in dp.TRAIN_TRACKS
    assert "Oval_track" not in dp.TRAIN_TRACKS
