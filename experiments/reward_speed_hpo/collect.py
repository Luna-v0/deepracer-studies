"""Collect every worker's cells into one durable results file.

The HPO writes a per-cell ``results.jsonl`` under each worker root; this merges
them into ``<ROOT>/results.jsonl`` (one row per worker/trial/seed, newest wins)
plus ``<ROOT>/study_summary.json`` with the study-level trial counts and the
winning trial. Run it after the workers finish, before the machine is released:
the files it writes are small enough to commit.

Usage:
    ``python collect.py [root]``
"""

from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import constants as C  # noqa: E402


def load_cells(root: str) -> list[dict]:
    """Load every worker's per-cell rows, newest row per worker/trial/seed.

    Args:
        root: Study root holding ``w*/results.jsonl`` (or the legacy
            ``trials.jsonl`` when a run predates the per-cell ledger).

    Returns:
        Cell rows sorted by objective, highest first.
    """
    rows: dict[tuple[int, int, int], dict] = {}
    for path in sorted(glob.glob(os.path.join(root, "w*", "results.jsonl"))):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                rows[(int(row["worker"]), int(row["trial"]),
                      int(row["seed"]))] = row
    return sorted(rows.values(), key=lambda r: -float(r["objective"]))


def study_summary(root: str) -> dict:
    """Summarise the Optuna studies under ``root`` (trial counts, best value).

    Args:
        root: Study root holding one ``study.db`` per worker.

    Returns:
        ``{"workers": {...}, "trials": int, "best": {...}}``; empty when
        Optuna or the stores are unavailable.
    """
    try:
        import optuna
    except ImportError:
        return {}
    workers: dict[str, dict] = {}
    total = 0
    best: dict | None = None
    for path in sorted(glob.glob(os.path.join(root, "w*", "study.db"))):
        worker = Path(path).parent.name
        try:
            study = optuna.load_study(study_name=C.DR_NAME,
                                      storage=f"sqlite:///{path}")
        except KeyError:
            workers[worker] = {"trials": 0, "best_value": None}
            continue
        done = [t for t in study.trials if t.value is not None]
        total += len(done)
        row = {"trials": len(done), "states": {},
               "best_value": max((t.value for t in done), default=None),
               "best_trial": None, "seeded_patch":
                   study.user_attrs.get("seeded_patch")}
        for trial in study.trials:
            row["states"][trial.state.name] = (
                row["states"].get(trial.state.name, 0) + 1)
        if done:
            top = max(done, key=lambda t: t.value)
            row["best_trial"] = top.number
            if best is None or top.value > best["value"]:
                best = {"worker": worker, "trial": top.number,
                        "value": float(top.value),
                        "params": dict(top.params),
                        "reward_params": top.user_attrs.get("reward_params"),
                        "per_track": top.user_attrs.get("per_track")}
        workers[worker] = row
    return {"workers": workers, "trials": total, "best": best}


def main(argv: list[str] | None = None) -> int:
    """Write ``results.jsonl`` and ``study_summary.json`` under the study root.

    Args:
        argv: ``[root]``; defaults to :data:`constants.ROOT`.

    Returns:
        0 on success, 1 when no cell has finished yet.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    root = argv[0] if argv else C.ROOT
    cells = load_cells(root)
    if not cells:
        print(f"no finished cells under {root}")
        return 1
    out = Path(root) / "results.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for row in reversed(cells):          # chronological: oldest cell first
            f.write(json.dumps(row) + "\n")
    summary = study_summary(root)
    (Path(root) / "study_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    print(f"wrote {out} ({len(cells)} cells)")
    print(f"wrote {Path(root) / 'study_summary.json'} "
          f"({summary.get('trials', 0)} finished trials)")
    if cells:
        top = cells[0]
        print(f"best cell: w{top['worker']}.{top['trial']} seed {top['seed']} "
              f"objective={top['objective']:.4f} steps={top['steps']:,} "
              f"wall={top['wall_s']:,.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
