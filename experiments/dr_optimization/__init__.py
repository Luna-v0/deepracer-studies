"""Shared protocol for the DR-evaluation notebooks (2026-11-22, re-scoped).

One definition of the condition matrix, the seed aggregation and the
decision rules; each notebook supplies only its variant's spec builder.
The RQ2 round runs on the decoupled feature pipeline; the camera
pipelines run the three scoped conditions of proposal :112 (see
:func:`camera_conditions`), and the frozen-CNN notebook is optional
analysis outside the round. The training pool drops the two reserved
test tracks (:func:`round_train_tracks`). Nothing here launches training:
``run_matrix`` is gated by ``dry_run`` and the notebooks ship with
``RUN = False`` until the owner reviews them.

Package map (one reason to change per module):

- :mod:`.settings` — groups, seeds, tracks, DR ranges, thresholds.
- :mod:`.conditions` — the Condition matrix and its camera slice.
- :mod:`.runner` — dry-run plans, the launch loop, the resume ledger.
- :mod:`.metrics` — per-track holdout readers (clean-first gate).
- :mod:`.results` — load/aggregate frames and the H2/RQ2 decisions.
- :mod:`.plots` — the conditions bar chart.
- :mod:`.display` — code-rendered plan/feature tables for notebook intros.
- :mod:`.kfold` — K-fold track CV, the Optuna HPO search and dr_ablation.
"""

import importlib
import sys

if "_PACKAGE_LOADED" in globals():
    # Package reload (tests rely on it): re-execute settings so the
    # env-derived DR_BACKGROUND_BANK refreshes, as a module reload did.
    importlib.reload(sys.modules[f"{__name__}.settings"])

from deepracer_genesis.experiment import (
    DomainRandomizationActions,
    DomainRandomizationCamera,
    DomainRandomizationPhysics,
    DomainRandomizationTrackAppearance,
    ExperimentSpec,
    Stage,
)

from .conditions import (
    Condition,
    ablation_conditions,
    camera_conditions,
    condition_matrix,
)
from .display import conditions_frame, settings_frame
from .metrics import (
    CLEAN_COMPLETION_KEY,
    _holdout_completions,  # noqa: F401 - re-export: tests use it
    _metric,  # noqa: F401 - re-export: tests use it
    _track_completions,  # noqa: F401 - re-export: runner/tests use it
    _track_means,  # noqa: F401 - re-export: results/tests use it
)
from .plots import plot_conditions
from .results import (
    HOLDOUT_DECISION_COL,
    HOLDOUT_GATE_DECISION_COL,
    SELF_DR_DECISION_COL,
    aggregate,
    decisions,
    load_results,
)
from .runner import plan_rows, run_matrix
from .settings import (
    ABLATION_STEPS,
    BACKGROUND_BANK,
    E19_THRESHOLD,
    EARLY_STOP,
    FEATURE_GROUPS,
    GROUPS,
    ORIGINAL_TRACKS,
    RESERVED_TEST_TRACKS,
    RQ2_MARGIN_PP,
    SEEDS,
    TRAIN_POOL,
    BackgroundDR,
    Group,
    GroupDR,
    group_settings,
    round_train_tracks,
)
from .kfold import (
    HOLDOUT_TRACKS,
    HPOSearch,
    KFoldExperiment,
    assert_no_reserved_tracks,
    build_folds,
    dr_ablation,
    usable_tracks,
)

__all__ = [
    "ABLATION_STEPS",
    "BACKGROUND_BANK",
    "CLEAN_COMPLETION_KEY",
    "E19_THRESHOLD",
    "EARLY_STOP",
    "FEATURE_GROUPS",
    "GROUPS",
    "HOLDOUT_DECISION_COL",
    "HOLDOUT_GATE_DECISION_COL",
    "HOLDOUT_TRACKS",
    "ORIGINAL_TRACKS",
    "RESERVED_TEST_TRACKS",
    "RQ2_MARGIN_PP",
    "SEEDS",
    "SELF_DR_DECISION_COL",
    "TRAIN_POOL",
    "BackgroundDR",
    "Condition",
    "DomainRandomizationActions",
    "DomainRandomizationCamera",
    "DomainRandomizationPhysics",
    "DomainRandomizationTrackAppearance",
    "ExperimentSpec",
    "Group",
    "GroupDR",
    "HPOSearch",
    "KFoldExperiment",
    "Stage",
    "ablation_conditions",
    "aggregate",
    "assert_no_reserved_tracks",
    "build_folds",
    "camera_conditions",
    "condition_matrix",
    "conditions_frame",
    "decisions",
    "dr_ablation",
    "group_settings",
    "load_results",
    "plan_rows",
    "plot_conditions",
    "round_train_tracks",
    "run_matrix",
    "settings_frame",
    "usable_tracks",
]

_PACKAGE_LOADED = True
