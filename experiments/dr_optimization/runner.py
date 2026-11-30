"""Launch (or dry-run) the condition x seed grid: plans and ledgers.

Nothing here computes metrics semantics; it walks the matrix from
:mod:`.conditions`, gates blocked cells, resumes finished runs and
records every outcome. Training only starts when ``dry_run=False``.
"""

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from deepracer_genesis.experiment import ExperimentSpec

from .conditions import Condition, _applicable, condition_matrix
from .metrics import _holdout_completions, _track_completions
from .settings import SEEDS, _pkg_attr

if TYPE_CHECKING:
    from deepracer_genesis.experiment.rsl_backend import EvalRecord

__all__ = ["plan_rows", "run_matrix"]


def plan_rows(builder: Callable[..., ExperimentSpec], *,
              conditions: tuple[Condition, ...], seeds: tuple[int, ...],
              steps: int, eval_every: int, camera: bool) -> list[dict]:
    """Dry-run plan: one row per condition x seed with its spec id.

    Args:
        builder: The notebook's ``spec_for(condition, seed, ...)``.
        conditions: The matrix from :func:`condition_matrix`.
        seeds: The seed tuple.
        steps: Total env-steps per run.
        eval_every: Periodic-eval cadence in env-steps.
        camera: Whether the variant is a camera modality.

    Returns:
        JSON-able rows; inapplicable conditions carry ``status="n/a"`` and
        specs that fail validation carry ``status="blocked"`` with the error.
    """
    rows = []
    bank = _pkg_attr("BACKGROUND_BANK")
    for cond in conditions:
        for seed in seeds:
            if not _applicable(cond, camera):
                rows.append({"condition": cond.name, "seed": seed,
                             "status": "n/a", "reason": cond.rationale})
                continue
            if ("background" in cond.groups
                    and not any(Path(bank).glob("*.jpg"))):
                rows.append({"condition": cond.name, "seed": seed,
                             "status": "blocked",
                             "reason": "BG-20k bank empty or missing "
                             f"({bank}); set DR_BACKGROUND_BANK "
                             "to the leaf dir holding the images"})
                continue
            try:
                spec = builder(cond, seed, steps=steps, eval_every=eval_every)
                rows.append({"condition": cond.name, "seed": seed,
                             "status": "planned", "spec_id": spec.id(),
                             "run_dir": spec.run_dir("runs"), "steps": steps})
            except Exception as e:  # noqa: BLE001 - surfaced in the plan
                rows.append({"condition": cond.name, "seed": seed,
                             "status": "blocked",
                             "reason": f"{type(e).__name__}: {str(e)[:300]}"})
    return rows


def _finished(run_dir: str) -> bool:
    """Whether a run dir already holds a finished training + eval record."""
    return (os.path.isfile(os.path.join(run_dir, "model.pt"))
            and os.path.isfile(os.path.join(run_dir, "eval_record.json")))


def run_matrix(builder: Callable[..., ExperimentSpec], *,
               run_fn: Callable[..., "EvalRecord"], root: str,
               conditions: tuple[Condition, ...] | None = None,
               seeds: tuple[int, ...] = SEEDS, steps: int,
               eval_every: int, camera: bool, dry_run: bool = True) -> list[dict]:
    """Train (or resume) every applicable condition x seed, keeping a ledger.

    Args:
        builder: The notebook's ``spec_for(condition, seed, ...)``.
        run_fn: ``run(spec, root=...)`` or a run_distill partial.
        root: Runs root directory.
        conditions: The matrix; defaults to the full six-group matrix.
        seeds: The seed tuple.
        steps: Total env-steps per run.
        eval_every: Periodic-eval cadence in env-steps.
        camera: Whether the variant is a camera modality.
        dry_run: True returns the plan without launching anything.

    Returns:
        One outcome dict per cell: done / skipped / n/a / blocked / error.
    """
    conditions = conditions or condition_matrix()
    if dry_run:
        return plan_rows(builder, conditions=conditions, seeds=seeds,
                         steps=steps, eval_every=eval_every, camera=camera)
    bank = _pkg_attr("BACKGROUND_BANK")
    ledger_path = os.path.join(root, "dr_matrix_ledger.jsonl")
    os.makedirs(root, exist_ok=True)
    outcomes = []
    for cond in conditions:
        for seed in seeds:
            if not _applicable(cond, camera):
                outcomes.append({"condition": cond.name, "seed": seed,
                                 "status": "n/a"})
                continue
            if ("background" in cond.groups
                    and not any(Path(bank).glob("*.jpg"))):
                out = {"condition": cond.name, "seed": seed,
                       "status": "blocked",
                       "reason": "BG-20k bank empty or missing "
                       f"({bank}); set DR_BACKGROUND_BANK "
                       "to the leaf dir holding the images"}
                with open(ledger_path, "a") as f:
                    f.write(json.dumps(out) + "\n")
                outcomes.append(out)
                continue
            try:
                spec = builder(cond, seed, steps=steps, eval_every=eval_every)
            except Exception as e:  # noqa: BLE001 - logged, run continues
                out = {"condition": cond.name, "seed": seed,
                       "status": "blocked", "error": str(e)[:2000]}
                with open(ledger_path, "a") as f:
                    f.write(json.dumps(out) + "\n")
                outcomes.append(out)
                continue
            run_dir = spec.run_dir(root)
            if _finished(run_dir):
                outcomes.append({"condition": cond.name, "seed": seed,
                                 "status": "skipped", "run_dir": run_dir})
                continue
            try:
                record = run_fn(spec, root=root)
                comps = _track_completions(
                    getattr(record, "holdout", None) or {})
                gate_vals, gate_basis = _holdout_completions(
                    getattr(record, "holdout", None) or {})
                out = {
                    "condition": cond.name, "seed": seed, "status": "done",
                    "run_dir": run_dir,
                    "completion": record.metrics.get("completion_rate"),
                    "holdout_completion": (
                        sum(comps) / len(comps)) if comps else None,
                    "holdout_gate_completion": (
                        sum(gate_vals) / len(gate_vals)) if gate_vals else None,
                    "holdout_gate_basis": gate_basis,
                    "progress_m": record.metrics.get("mean_progress_m")}
            except Exception as e:  # recorded, then re-raised to the cell
                out = {"condition": cond.name, "seed": seed,
                       "status": type(e).__name__, "run_dir": run_dir,
                       "error": str(e)[:2000]}
                with open(ledger_path, "a") as f:
                    f.write(json.dumps(out) + "\n")
                raise
            with open(ledger_path, "a") as f:
                f.write(json.dumps(out) + "\n")
            outcomes.append(out)
    return outcomes
