"""Compare the campaign baseline, the default-parameter cell and the search winner.

The three-way table the owner reads: campaign baseline (same fold, same
protocol), the owner's default `speed_band` parameters trained alone, and the
best search trial (two seeds). Only the headline tracks are shown; means are
over all twelve validation tracks.

Usage:
    ``python compare.py [default_run_dir]``

The default cell defaults to ``runs/reward_speed_hpo_default15m``.
"""

from __future__ import annotations

import glob
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import constants as C  # noqa: E402
import report  # noqa: E402

#: Tracks the comparison leads with: the failing set, then the two easy ones.
HEADLINE: tuple[str, ...] = C.FAILING_TRACKS + ("Singapore", "2022_may_open",
                                                "2022_may_pro")


def _cell_metrics(run_dir: str) -> dict[str, dict]:
    """Average one cell's per-track holdout metrics (a single run here).

    Args:
        run_dir: The cell's run directory.

    Returns:
        Track name to its holdout metrics.
    """
    with open(Path(run_dir) / "eval_record.json") as handle:
        return json.load(handle).get("holdout") or {}


def _find_default_run(root: Path) -> Path | None:
    """Return the newest run directory under the default-cell root.

    Args:
        root: Root holding ``reward_speed_hpo/feature/*`` run dirs.

    Returns:
        The newest run directory, or None when the cell has not produced one.
    """
    dirs = [Path(p) for p in glob.glob(str(root / "**" / "feature" / "*"),
                                      recursive=True)
            if (Path(p) / "eval_record.json").exists()]
    return max(dirs, key=lambda p: p.stat().st_mtime) if dirs else None


def main(argv: list[str] | None = None) -> int:
    """Print the three-way per-track table.

    Args:
        argv: ``[default_run_dir]``.

    Returns:
        0 on success, 1 when a source is missing.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    root = Path(argv[0]) if argv else Path(C.ROOT).parent / "reward_speed_hpo_default15m"
    default_dir = Path(root) if (Path(root) / "eval_record.json").exists() else _find_default_run(Path(root))
    trials = report.load_trials()
    if not trials:
        print(f"no finished trials under {C.ROOT}")
        return 1
    baseline = report.campaign_baseline()
    winner = report.best_trial_record(trials[0])
    defaults = _cell_metrics(str(default_dir)) if default_dir else {}
    print(f"# baseline vs defaults vs tuned\n")
    print(f"- campaign baseline: {baseline['_runs']['n']} runs, "
          f"{C.CAMPAIGN_ROOT}")
    print(f"- defaults: {default_dir}")
    print(f"- tuned:    {'/'.join(trials[0]['run_dirs'])} (trial "
          f"{trials[0]['worker']}.{trials[0]['trial']})\n")
    print("| track | baseline | defaults | tuned | Δ tuned-baseline | Δ tuned-defaults |")
    print("|---|---|---|---|---|---|")
    for track in HEADLINE:
        b = (baseline.get(track) or {}).get("clean_completion_rate")
        d = (defaults.get(track) or {}).get("clean_completion_rate")
        w = (winner.get(track) or {}).get("clean_completion_rate")
        cells = [f"{b:.3f}" if b is not None else "—",
                 f"{d:.3f}" if d is not None else "—",
                 f"{w:.3f}" if w is not None else "—"]
        dw = f"{w - b:+.3f}" if b is not None and w is not None else "—"
        dd = f"{w - d:+.3f}" if d is not None and w is not None else "—"
        print(f"| {track} | {' | '.join(cells)} | {dw} | {dd} |")
    for label, source in (("baseline", baseline), ("defaults", defaults),
                          ("tuned", winner)):
        vals = [v["clean_completion_rate"] for t, v in source.items()
                if t in C.FOLD_TRACKS and isinstance(v, dict)
                and "clean_completion_rate" in v]
        print(f"| **mean ({label})** | {statistics.fmean(vals):.3f} | | | | |"
              if vals else f"| **mean ({label})** | — | | | | |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
