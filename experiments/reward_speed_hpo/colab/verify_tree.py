"""Report a run tree's counts and sizes, and open its study DBs.

Run it on the host before packing and again on the local copy after
extracting, then compare the two outputs line by line: the numbers here are
the ones the transfer is verified against.

Usage:
    ``python colab/verify_tree.py [run_root]``

Prints JSON with: file count and total bytes, per-category bytes, counts of
``eval_record.json`` / ``.parquet`` / ``model*.pt`` / ``study.db``, and — for
every study DB — its trial count and best value.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path

DEFAULT_ROOT = Path("/content/runs/reward_speed_hpo")


def _category(path: Path) -> str:
    """Classify a file the same way ``pack.py`` does.

    Args:
        path: File inside the run tree.

    Returns:
        Category label.
    """
    name = path.name
    if name.endswith(".parquet"):
        return "telemetry_parquet"
    if name.startswith("model") and name.endswith(".pt"):
        return "checkpoint"
    if name.endswith(".db"):
        return "study_db"
    if name == "eval_record.json":
        return "eval_record"
    if "tfevents" in name:
        return "events"
    if name.endswith(".log") or name.endswith(".jsonl"):
        return "log"
    if path.parent.name == "telemetry":
        return "telemetry_other"
    return "other"


def _study_rows(db: Path) -> dict:
    """Read one Optuna study's trial count and best value straight from SQLite.

    Args:
        db: Path to ``study.db``.

    Returns:
        ``{"trials": int, "complete": int, "best": float | None}``.
    """
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=10)
        try:
            studies = con.execute(
                "select study_id, study_name from studies").fetchall()
            out = {}
            for study_id, name in studies:
                trials = con.execute(
                    "select trial_id, state, value from trials "
                    "where study_id = ?", (study_id,)).fetchall()
                done = [v for _t, state, v in trials
                        if state == "COMPLETE" and v is not None]
                out[name] = {"trials": len(trials), "complete": len(done),
                             "best": max(done) if done else None}
            return out
        finally:
            con.close()
    except Exception as exc:                      # a DB mid-write can lock
        return {"error": str(exc)[:200]}


def main(argv: list[str] | None = None) -> int:
    """Print the tree's inventory as JSON.

    Args:
        argv: ``[run_root]``.

    Returns:
        0 when the tree exists, 1 otherwise.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    root = Path(argv[0]) if argv else DEFAULT_ROOT
    if not root.exists():
        print(json.dumps({"root": str(root), "exists": False}))
        return 1
    files = sorted(p for p in root.rglob("*") if p.is_file())
    total = 0
    by_cat: dict[str, dict[str, int]] = {}
    for path in files:
        size = path.stat().st_size
        total += size
        cat = _category(path)
        entry = by_cat.setdefault(cat, {"files": 0, "bytes": 0})
        entry["files"] += 1
        entry["bytes"] += size
    studies = {}
    for db in sorted(root.rglob("study.db")):
        studies[str(db.relative_to(root))] = _study_rows(db)
    info = {
        "root": str(root),
        "exists": True,
        "files": len(files),
        "bytes": total,
        "gb": round(total / 1e9, 3),
        "by_category": dict(sorted(by_cat.items())),
        "counts": {
            "eval_record.json": sum(1 for p in files if p.name == "eval_record.json"),
            "parquet": sum(1 for p in files if p.suffix == ".parquet"),
            "model_pt": sum(1 for p in files if p.name.startswith("model")
                            and p.suffix == ".pt"),
            "study_db": len(studies),
            "results_jsonl_rows": sum(
                len(p.read_text().splitlines()) for p in root.rglob("results.jsonl")),
        },
        "studies": studies,
        "host": os.uname().nodename,
    }
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
