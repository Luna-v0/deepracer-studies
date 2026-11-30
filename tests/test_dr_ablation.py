"""Round-1 ablation slice and the graceful early-stop contract.

Covers the 2026-11-23 re-scope: ablation_conditions() is the singleton
slice (no-DR baseline + each group alone, no full/full-minus cells) for
all three modality views, modality applicability rides unchanged on the
shared condition rows, ABLATION_STEPS/EARLY_STOP carry the PPO-front
budget, and rsl_backend._early_stop_hit implements the stateless
patience test the ablation runs launch with. The full interaction
matrix stays in test_dr_optimization (round 2).
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deepracer_genesis.experiment.rsl_backend import _early_stop_hit

from experiments import dr_optimization
from experiments.dr_optimization.conditions import _applicable

GROUPS = dr_optimization.GROUPS
FEATURE_GROUPS = dr_optimization.FEATURE_GROUPS
OBSERVATION_GROUPS = ("camera_geometry", "image", "background")

_NO_CFG = {**dr_optimization.EARLY_STOP, "min_steps": 0}


def _names(conds):
    """Report-order names of a condition tuple."""
    return [c.name for c in conds]


def _interaction_cells(conds):
    """Names of the round-2 interaction cells inside a condition tuple."""
    return [c.name for c in conds
            if c.name == "full" or c.name.startswith("full_minus_")]


def test_ablation_default_is_none_plus_one_alone_per_group():
    """The all-groups camera slice is none + alone_<g> for each of the 6."""
    conds = dr_optimization.ablation_conditions()
    assert _names(conds) == (
        ["none"] + [f"alone_{g}" for g in GROUPS])
    assert len(conds) == 1 + len(GROUPS)


def test_ablation_contains_no_interaction_cells():
    """Neither 'full' nor any 'full_minus_*' row appears in the slice."""
    assert _interaction_cells(dr_optimization.ablation_conditions()) == []
    assert _interaction_cells(
        dr_optimization.ablation_conditions(FEATURE_GROUPS,
                                            camera=False)) == []


def test_ablation_is_the_leading_matrix_slice():
    """Ablation rows are literally condition_matrix's first 1+len(groups).

    The singleton cells keep the same applicability flags and settings
    the round-2 matrix gives them, so both rounds run identical rows.
    """
    for groups, camera in ((GROUPS, True), (FEATURE_GROUPS, False),
                           (OBSERVATION_GROUPS, True)):
        matrix = dr_optimization.condition_matrix(groups, camera)
        assert dr_optimization.ablation_conditions(groups,
                                                   camera) == matrix[
                                                       :1 + len(groups)]
    # Sanity: the full matrix still carries the round-2 cells the
    # ablation drops (so the slice assertion above is not vacuous).
    assert "full" in _names(dr_optimization.condition_matrix())


def test_ablation_feature_slice_names():
    """camera=False over FEATURE_GROUPS gives none + the 3 feature alones."""
    assert _names(
        dr_optimization.ablation_conditions(FEATURE_GROUPS,
                                            camera=False)) == [
        "none", "alone_actuators", "alone_physics", "alone_track_width"]


def test_ablation_observation_slice_names():
    """The perception front's view: none + the 3 observation alones."""
    assert _names(
        dr_optimization.ablation_conditions(OBSERVATION_GROUPS,
                                            camera=True)) == [
        "none", "alone_camera_geometry", "alone_image",
        "alone_background"]


def test_singleton_applicability_is_unchanged():
    """track_width-alone plans feature-only; observation alones camera-only."""
    cam = {c.name: c for c in dr_optimization.ablation_conditions()}
    width = cam["alone_track_width"]
    assert width.feature_ok and not width.camera_ok
    assert _applicable(width, camera=False)
    assert not _applicable(width, camera=True)
    for name in ("alone_camera_geometry", "alone_image", "alone_background"):
        assert cam[name].camera_ok and not cam[name].feature_ok
    assert cam["none"].camera_ok and cam["none"].feature_ok
    feat = {c.name: c for c in dr_optimization.ablation_conditions(
        FEATURE_GROUPS, camera=False)}
    assert feat["alone_track_width"].feature_ok


def test_ablation_budget_constants():
    """ABLATION_STEPS is the 9M ceiling and EARLY_STOP the documented cfg."""
    assert dr_optimization.ABLATION_STEPS == 9_000_000
    assert dr_optimization.EARLY_STOP == {
        "metric": "completion_rate", "patience": 3,
        "min_steps": 3_000_000, "min_delta": 0.0}


def _history(vals):
    """Periodic-eval history carrying completion_rate v at each listed value."""
    return [{"frames": i * 1_000_000, "completion_rate": v}
            for i, v in enumerate(vals, start=1)]


def test_early_stop_hit_false_while_improving():
    """A still-climbing series never trips the patience window."""
    assert not _early_stop_hit(
        _history([0.1, 0.2, 0.35, 0.5, 0.65, 0.8]), 6_000_000, _NO_CFG)


def test_early_stop_hit_true_on_plateau_after_min_steps():
    """Three evals that fail to beat the earlier best fire at >= min_steps."""
    hist = _history([0.1, 0.5, 0.8, 0.8, 0.8, 0.8])
    assert _early_stop_hit(hist, 4_000_000, dr_optimization.EARLY_STOP)


def test_early_stop_hit_false_before_min_steps_floor():
    """The same plateau stays silent until the min_steps floor is met."""
    hist = _history([0.1, 0.5, 0.8, 0.8, 0.8, 0.8])
    assert not _early_stop_hit(hist, 2_000_000, dr_optimization.EARLY_STOP)


def test_early_stop_hit_false_on_gain_beyond_min_delta():
    """With min_delta=0.0 any new high (0.81) resets the patience clock."""
    assert not _early_stop_hit(
        _history([0.1, 0.5, 0.8, 0.8, 0.8, 0.81]), 6_000_000, _NO_CFG)


def test_early_stop_hit_false_until_patience_plus_one_evals():
    """Fewer than patience+1 scored evals cannot fill the window."""
    assert not _early_stop_hit(_history([0.8, 0.8, 0.8]), 9_000_000, _NO_CFG)


def test_early_stop_hit_ignores_evals_lacking_the_metric():
    """Eval records without the metric key are filtered from the series."""
    hist = _history([0.1, 0.5, 0.8, 0.8, 0.8, 0.8])
    hist[1].pop("completion_rate")  # the 0.5 eval never scored completion
    assert _early_stop_hit(hist, 9_000_000, _NO_CFG)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
