"""Planning and running the observation round, one cell per seed.

``plan_matrix`` is the supervised twin of ``dr_optimization.plan_rows``
(dry-run ledger; blocked rows cite missing prerequisites);
``run_perception_matrix`` trains the cells and appends every outcome to
the round's JSONL ledger.
"""

from __future__ import annotations

import json
from pathlib import Path

from experiments import dr_optimization

from .augment import offline_aug_config
from .config import EPOCHS, _facade
from .groups import background_bank_ready, perception_matrix
from .train import train_condition


def plan_matrix(*, conditions: tuple[dr_optimization.Condition, ...] | None = None,
                seeds: tuple[int, ...] = dr_optimization.SEEDS,
                root: str = "runs/dr_perception") -> list[dict]:
    """Dry-run plan for the observation round: one row per condition/seed.

    Mirrors :func:`experiments.dr_optimization.plan_rows` for the supervised
    side: nothing is built or launched; blocked rows cite the missing BG
    bank or rollout dirs.

    Args:
        conditions: Defaults to :func:`perception_matrix`.
        seeds: The seed tuple.
        root: Runs root the rows would write under.

    Returns:
        JSON-able rows with the condition's resolved DR in
        ``aug_summary``, status planned/blocked/skipped(done).
    """
    conditions = conditions or perception_matrix()
    # resolve through the facade: the tests patch the round's track
    # mapper on dr_perception itself (pre-split single-module semantics).
    train_set, holdout_set, missing = _facade().resolve_dataset_tracks()
    rows = []
    for cond in conditions:
        dr = offline_aug_config(cond)
        summary = {"image_aug": sorted(dr["image_aug"]),
                   "geometry": dict(dr["geometry"]),
                   "latency_steps": dr["latency_steps"],
                   "frame_drop": dr["frame_drop"],
                   "uncovered": list(dr["uncovered"])}
        for seed in seeds:
            record = Path(root) / cond.name / f"seed{seed}" / \
                "perception_record.json"
            if record.is_file():
                rows.append({"condition": cond.name, "seed": seed,
                             "status": "done", "aug_summary": summary,
                             "run_dir": str(record.parent)})
                continue
            if "background" in cond.groups and not background_bank_ready():
                rows.append({"condition": cond.name, "seed": seed,
                             "status": "blocked",
                             "reason": f"BG-20k bank empty or missing "
                                       f"({dr_optimization.BACKGROUND_BANK})",
                             "aug_summary": summary})
                continue
            if missing:
                rows.append({"condition": cond.name, "seed": seed,
                             "status": "blocked",
                             "reason": f"rollout dirs missing: {missing}",
                             "aug_summary": summary})
                continue
            rows.append({"condition": cond.name, "seed": seed,
                         "status": "planned", "aug_summary": summary,
                         "run_dir": str(Path(root) / cond.name /
                                        f"seed{seed}"),
                         "train_set": list(train_set),
                         "holdout_set": list(holdout_set),
                         "epochs": EPOCHS})
    return rows


def run_perception_matrix(*, conditions: tuple[dr_optimization.Condition, ...]
                          | None = None, seeds: tuple[int, ...]
                          = dr_optimization.SEEDS, root: str,
                          epochs: int = EPOCHS, smoke: bool = False,
                          dry_run: bool = True,
                          device: str | None = None) -> list[dict]:
    """Train (or resume) every observation condition x seed, keeping a ledger.

    The supervised twin of :func:`experiments.dr_optimization.run_matrix`:
    finished cells are skipped via their record, every outcome appends to
    ``<root>/dr_perception_ledger.jsonl``.

    Args:
        conditions: Defaults to :func:`perception_matrix`.
        seeds: The seed tuple.
        root: Runs root.
        epochs: Epochs per run.
        smoke: Tiny CPU pass; plumbing checks, not science.
        dry_run: True returns :func:`plan_matrix` without training.
        device: Torch device string for the trainings.

    Returns:
        One outcome dict per cell: planned/done/skipped/blocked.
    """
    if dry_run:
        return plan_matrix(conditions=conditions, seeds=seeds, root=root)
    conditions = conditions or perception_matrix()
    ledger = Path(root) / "dr_perception_ledger.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    outcomes = []
    for cond in conditions:
        for seed in seeds:
            out = train_condition(cond, seed, root=root, epochs=epochs,
                                  smoke=smoke, device=device)
            with open(ledger, "a") as f:
                f.write(json.dumps(out, default=str) + "\n")
            outcomes.append(out)
    return outcomes
