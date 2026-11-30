"""Drift guard for the generated dr_hpo notebook (CPU only).

Executes the notebook's code cells in order with the review gates left at their
shipped False values, and asserts the plan shape the protocol requires: the
55-track pool, five folds, five seeds, four feature conditions.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.model_selection import KFold

NOTEBOOK = (Path(__file__).resolve().parents[1]
            / "experiments" / "notebooks" / "dr_hpo.ipynb")


@pytest.fixture(scope="module")
def notebook_namespace():
    """Execute the notebook's code cells and return the resulting namespace.

    Returns:
        The shared namespace after every code cell ran (no training: RUN=False).
    """
    nb = json.loads(NOTEBOOK.read_text())

    def display(*args, **kwargs):
        """Stand-in for IPython's display in a plain interpreter."""
        return None

    ns = {"display": display, "__name__": "__main__"}
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        exec(compile(source, f"{NOTEBOOK.name}:cell{i}", "exec"), ns)
    return ns


def test_review_gates_ship_false(notebook_namespace):
    """The notebook must not launch or refit on open."""
    assert notebook_namespace["RUN"] is False
    assert notebook_namespace["REFIT"] is False
    assert notebook_namespace["TUNE"] is False


def test_pool_and_folds(notebook_namespace):
    """The pool is the 55-track CV pool and the five folds cover it once."""
    ns = notebook_namespace
    assert len(ns["POOL"]) == 55
    assert len(ns["FOLDS"]) == 5
    assert all(len(fold) == 11 for fold in ns["FOLDS"])
    assert sorted(t for fold in ns["FOLDS"] for t in fold) == sorted(ns["POOL"])


def test_folds_come_from_sklearn_kfold(notebook_namespace):
    """The notebook's folds are sklearn KFold's partition, not a hand-rolled deal."""
    ns = notebook_namespace
    kf = KFold(n_splits=ns["cfg"].KFOLD_N_SPLITS, shuffle=True,
               random_state=ns["cfg"].KFOLD_SEED)
    expected = tuple(tuple(sorted(ns["POOL"][i] for i in val))
                     for _, val in kf.split(np.arange(len(ns["POOL"])).reshape(-1, 1)))
    assert ns["FOLDS"] == expected
    assert ns["KFold"] is KFold


def test_plan_shape_is_conditions_folds_seeds(notebook_namespace):
    """The ablation plan is 4 conditions x 5 folds x 5 seeds, all planned."""
    ns = notebook_namespace
    plan = ns["PLAN"]
    assert len(plan) == 4 * 5 * 5
    assert set(plan["condition"]) == {
        "none", "alone_actuators", "alone_physics", "alone_track_width"}
    assert (plan["status"] == "planned").all()
    assert plan["run_dir"].nunique() == len(plan)


def test_no_reserved_track_in_any_cell(notebook_namespace):
    """No train or validation split may touch a printed or fixed-eval track."""
    ns = notebook_namespace
    reserved = set(ns["PRINTED_TRACKS"]) | set(ns["HOLDOUT_TRACKS"])
    for _, row in ns["PLAN"].iterrows():
        assert reserved.isdisjoint(row["train_tracks"])
        assert reserved.isdisjoint(row["val_tracks"])
