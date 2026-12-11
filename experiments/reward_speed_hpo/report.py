"""Report the reward/speed-envelope search: trials, per-track, boundaries.

Reads the workers' JSONL ledgers and Optuna stores plus the campaign's finished
runs (read-only), then prints and writes the study tables: every trial, the
winner's per-track clean completion against the campaign baseline, and whether
the optimum sits on a bound of the search space.
"""

from __future__ import annotations

import csv
import glob
import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import constants as C  # noqa: E402

#: Axis short names, in report order.
AXES: tuple[str, ...] = (
    "reward_scale.progress", "reward_scale.speed", "reward_scale.centered",
    "reward_scale.heading", "reward_scale.action_rate", "reward_scale.off_track",
    "target_speed", "speed_cap")
#: Tracks every table reports first: the failing set, then the easy set.
HEADLINE_TRACKS: tuple[str, ...] = C.FAILING_TRACKS + C.EASY_TRACKS


def load_trials() -> list[dict]:
    """Load every worker's trial ledger, keeping the newest row per worker+trial.

    Returns:
        Trial rows sorted by objective, highest first.
    """
    rows: dict[tuple[int, int], dict] = {}
    for path in sorted(glob.glob(os.path.join(C.ROOT, "w*", "trials.jsonl"))):
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                key = (int(row.get("worker", -1)), int(row["trial"]))
                rows[key] = row
    return sorted(rows.values(), key=lambda r: -float(r["value"]))


def load_study_trials() -> list[dict]:
    """Load the same trials from the Optuna stores, for values TPE never logged.

    Returns:
        One row per finished trial with its sampled params and value.
    """
    try:
        import optuna
    except ImportError:
        return []
    out = []
    for path in sorted(glob.glob(os.path.join(C.ROOT, "w*", "study.db"))):
        worker = int(Path(path).parent.name.lstrip("w"))
        try:
            study = optuna.load_study(
                study_name=C.DR_NAME, storage=f"sqlite:///{path}")
        except KeyError:
            continue
        for trial in study.trials:
            if trial.value is None:
                continue
            out.append({"worker": worker, "trial": trial.number,
                        "value": float(trial.value), "params": trial.params,
                        "state": trial.state.name,
                        "per_track": trial.user_attrs.get("per_track")})
    return out


def _clean_from_record(path: str) -> dict[str, dict]:
    """Return per-track holdout metrics from one finished cell.

    Args:
        path: Path to the cell's ``eval_record.json``.

    Returns:
        Track name to its holdout metrics mapping.
    """
    with open(path) as f:
        return json.load(f).get("holdout") or {}


def campaign_baseline() -> dict:
    """Find the campaign's best-config runs and average their per-track metrics.

    The baseline is the campaign trial whose PPO and reward weights equal the
    frozen block in :mod:`constants` — trial 0 of this study, trained by the
    campaign itself, so the comparison is same-config, same-PPO, three seeds.

    Returns:
        Per-track metrics averaged over the matching campaign runs, plus a
        ``_runs`` key listing the run directories used.
    """
    want_scales = {k: round(v, 9) for k, v in C.BASELINE_SCALES.items()}
    want_ppo = {k: round(v, 9) for k, v in C.PPO_BEST.items()}
    pattern = os.path.join(C.CAMPAIGN_ROOT, "w*", *C.CAMPAIGN_GROUP.split("/"),
                           "*", "eval_record.json")
    acc: dict[str, list[dict]] = {t: [] for t in C.FOLD_TRACKS}
    used: list[str] = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            record = json.load(f)
        spec = record.get("spec") or {}
        scales = {k: round(float(v), 9)
                  for k, v in (spec.get("env") or {}).get("reward_scales", {}).items()
                  if k in want_scales}
        ppo = {k: round(float(v), 9)
               for k, v in ((spec.get("algorithm") or {}).get("ppo") or {}).items()
               if k in want_ppo}
        if scales != want_scales or ppo != want_ppo:
            continue
        holdout = record.get("holdout") or {}
        if not all(t in holdout for t in C.FOLD_TRACKS):
            continue
        used.append(os.path.dirname(path))
        for track in C.FOLD_TRACKS:
            acc[track].append(holdout[track])
    out: dict[str, dict[str, float]] = {"_runs": {"n": len(used),
                                                  "dirs": used}}
    for track, metrics in acc.items():
        if not metrics:
            continue
        out[track] = {key: float(statistics.fmean(m[key] for m in metrics))
                      for key in ("clean_completion_rate", "mean_speed_mps",
                                  "term_timeout", "term_off_track",
                                  "completion_rate")}
        out[track]["n"] = len(metrics)
    return out


def best_trial_record(trial: dict) -> dict[str, dict[str, float]]:
    """Average the best trial's per-track holdout metrics over its cells.

    Args:
        trial: A ledger row with ``run_dirs``.

    Returns:
        Track name to averaged metrics (plus ``n`` cells).
    """
    per_track: dict[str, list[dict]] = {t: [] for t in C.FOLD_TRACKS}
    for run_dir in trial["run_dirs"]:
        holdout = _clean_from_record(os.path.join(run_dir, "eval_record.json"))
        for track in C.FOLD_TRACKS:
            per_track[track].append(holdout[track])
    out: dict[str, dict[str, float]] = {}
    for track, metrics in per_track.items():
        out[track] = {key: float(statistics.fmean(m[key] for m in metrics))
                      for key in ("clean_completion_rate", "mean_speed_mps",
                                  "term_timeout", "term_off_track",
                                  "completion_rate")}
        out[track]["n"] = len(metrics)
    return out


def trial_row(trial: dict) -> dict:
    """Flatten one ledger row into the report's trial-table columns.

    Args:
        trial: A ledger row.

    Returns:
        A flat dict: axes, the speed/progress ratio and the objective.
    """
    hp = trial["hp"]
    row = {"worker": trial.get("worker"), "trial": trial["trial"],
           "value": float(trial["value"]),
           "ratio": float(hp["reward_scale.speed"]) / float(hp["reward_scale.progress"])}
    for axis in AXES:
        row[axis] = float(hp[axis])
    row["per_seed"] = "/".join(f"{float(v):.3f}"
                               for v in trial.get("per_seed", {}).values())
    row["wall_s"] = float(trial.get("wall_s") or 0.0)
    row["steps"] = sum(int(s) for s in trial.get("steps", []))
    return row


def boundary_report(rows: list[dict]) -> list[dict]:
    """Measure how close the winner sits to each axis bound.

    Args:
        rows: Trial-table rows, sorted by objective descending.

    Returns:
        One dict per axis: bounds, the winner's value, its normalised position
        in [0, 1], and whether it is within 2 % of a bound.
    """
    best = rows[0]
    out = []
    for axis in AXES:
        low, high = C.SPACE[axis]["low"], C.SPACE[axis]["high"]
        value = best[axis]
        pos = (value - low) / (high - low)
        out.append({"axis": axis, "low": low, "high": high, "value": value,
                    "position": pos,
                    "boundary": "low" if pos <= 0.02 else
                                ("high" if pos >= 0.98 else "interior")})
    return out


def _fmt(value: float, digits: int = 3) -> str:
    """Format a float for a markdown table."""
    return f"{value:.{digits}f}"


def markdown(rows: list[dict], baseline: dict, winner: dict) -> str:
    """Build the full markdown report.

    Args:
        rows: Trial-table rows, sorted by objective descending.
        baseline: Campaign baseline per-track metrics.
        winner: Winner's per-track metrics.

    Returns:
        The report body as markdown.
    """
    lines: list[str] = []
    add = lines.append
    add(f"# reward_speed_hpo — {len(rows)} trials, fold {C.FOLD_INDEX}, "
        f"seeds {list(C.SEEDS)}")
    add("")
    add(f"Objective: `{C.OBJECTIVE}` — mean clean completion over the "
        f"{len(C.FOLD_TRACKS)} validation tracks, averaged over the two seeds.")
    add("")
    add("## Trials (sorted by objective)")
    add("")
    head = ("| # | w_prog | w_speed | s/p | w_cent | w_head | w_arate | w_off "
            "| target | cap | objective | seeds | steps |")
    add(head)
    add("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for row in rows:
        add(f"| {row['worker']}.{row['trial']} | {row['reward_scale.progress']:.2f} "
            f"| {row['reward_scale.speed']:.2f} | {row['ratio']:.2f} "
            f"| {row['reward_scale.centered']:.2f} "
            f"| {row['reward_scale.heading']:.2f} "
            f"| {row['reward_scale.action_rate']:.3f} "
            f"| {row['reward_scale.off_track']:.2f} "
            f"| {row['target_speed']:.2f} | {row['speed_cap']:.2f} "
            f"| **{row['value']:.4f}** | {row['per_seed']} | {row['steps']:,} |")
    add("")
    add("## Winner: per-track clean completion vs the campaign baseline")
    add("")
    add("| track | group | baseline clean | winner clean | Δ | baseline m/s "
        "| winner m/s | winner timeout | winner offtrack |")
    add("|---|---|---|---|---|---|---|---|---|")
    for track in C.FOLD_TRACKS:
        b = baseline.get(track) or {}
        w = winner.get(track) or {}
        group = ("failing" if track in C.FAILING_TRACKS else
                 ("easy" if track in C.EASY_TRACKS else "other"))
        if not b or not w:
            add(f"| {track} | {group} | — | — | — | — | — | — | — |")
            continue
        add(f"| {track} | {group} | {_fmt(b['clean_completion_rate'])} "
            f"| {_fmt(w['clean_completion_rate'])} "
            f"| {w['clean_completion_rate'] - b['clean_completion_rate']:+.3f} "
            f"| {_fmt(b['mean_speed_mps'], 2)} | {_fmt(w['mean_speed_mps'], 2)} "
            f"| {_fmt(w['term_timeout'], 2)} | {_fmt(w['term_off_track'], 2)} |")
    means = [t for t in C.FOLD_TRACKS if t in baseline and t in winner]
    if means:
        bm = statistics.fmean(baseline[t]["clean_completion_rate"] for t in means)
        wm = statistics.fmean(winner[t]["clean_completion_rate"] for t in means)
        bw = min(means, key=lambda t: winner[t]["clean_completion_rate"])
        add(f"| **mean** |  | **{_fmt(bm)}** | **{_fmt(wm)}** | "
            f"**{wm - bm:+.3f}** |  |  |  |  |")
        add("")
        add(f"Worst track for the winner: **{bw}** "
            f"({_fmt(winner[bw]['clean_completion_rate'])}).")
        for label, group in (("failing", C.FAILING_TRACKS), ("easy", C.EASY_TRACKS)):
            gm_b = statistics.fmean(baseline[t]["clean_completion_rate"]
                                    for t in group if t in baseline)
            gm_w = statistics.fmean(winner[t]["clean_completion_rate"]
                                    for t in group if t in winner)
            add(f"{label.capitalize()} tracks: baseline {_fmt(gm_b)} → winner "
                f"{_fmt(gm_w)} ({gm_w - gm_b:+.3f}).")
    add("")
    add("## Boundary diagnosis")
    add("")
    add("| axis | low | high | winner | position | verdict |")
    add("|---|---|---|---|---|---|")
    for entry in boundary_report(rows):
        add(f"| {entry['axis']} | {entry['low']:.3g} | {entry['high']:.3g} "
            f"| {entry['value']:.3g} | {entry['position']:.2f} "
            f"| {entry['boundary']} |")
    add("")
    add("Position is ``(value - low) / (high - low)``; below 0.02 counts as on "
        "the low bound, above 0.98 on the high bound.")
    add("")
    return "\n".join(lines)


def regime_table(rows: list[dict]) -> str:
    """Compare trials whose speed weight exceeds the progress weight to the rest.

    Args:
        rows: Trial-table rows, sorted by objective descending.

    Returns:
        A markdown block with the two regime means.
    """
    fast = [r for r in rows if r["ratio"] > 1.0]
    slow = [r for r in rows if r["ratio"] <= 1.0]
    lines = ["## Reward-ratio regime", "",
             "The per-step reward rises with speed unless the speed-error weight "
             "exceeds the progress weight, so `speed/progress > 1` is the "
             "structural precondition for a target-speed equilibrium.", ""]
    for label, group in (("ratio > 1", fast), ("ratio <= 1", slow)):
        if not group:
            lines.append(f"- {label}: no trials.")
            continue
        values = [r["value"] for r in group]
        lines.append(f"- {label}: n={len(group)}, mean objective "
                     f"{statistics.fmean(values):.4f}, best {max(values):.4f}, "
                     f"worst {min(values):.4f}.")
    lines.append("")
    return "\n".join(lines)


def write_csvs(rows: list[dict], baseline: dict, winner: dict) -> None:
    """Write the trial and per-track tables next to this script.

    Args:
        rows: Trial-table rows.
        baseline: Campaign baseline per-track metrics.
        winner: Winner's per-track metrics.
    """
    here = Path(__file__).resolve().parent
    with open(here / "trials.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["worker", "trial", "value",
                                               "ratio", *AXES, "per_seed",
                                               "steps", "wall_s"])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in writer.fieldnames})
    with open(here / "per_track.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["track", "group", "baseline_clean", "winner_clean",
                         "delta", "baseline_speed", "winner_speed",
                         "winner_timeout", "winner_offtrack"])
        for track in C.FOLD_TRACKS:
            b = baseline.get(track) or {}
            w = winner.get(track) or {}
            writer.writerow([
                track,
                "failing" if track in C.FAILING_TRACKS else
                ("easy" if track in C.EASY_TRACKS else "other"),
                f"{b.get('clean_completion_rate', float('nan')):.4f}",
                f"{w.get('clean_completion_rate', float('nan')):.4f}",
                f"{w.get('clean_completion_rate', 0) - b.get('clean_completion_rate', 0):+.4f}",
                f"{b.get('mean_speed_mps', float('nan')):.3f}",
                f"{w.get('mean_speed_mps', float('nan')):.3f}",
                f"{w.get('term_timeout', float('nan')):.3f}",
                f"{w.get('term_offtrack', float('nan')):.3f}"])


def main() -> int:
    """Print and write the report.

    Returns:
        0 on success, 1 when no trial has finished yet.
    """
    trials = load_trials()
    if not trials:
        print(f"no finished trials under {C.ROOT}")
        return 1
    rows = [trial_row(t) for t in trials]
    winner = best_trial_record(trials[0])
    baseline = campaign_baseline()
    body = "\n".join([markdown(rows, baseline, winner), regime_table(rows),
                      "## Caveat", "",
                      "The winner and the reported table are the same twelve "
                      "tracks the search selected on, so both the ranking and "
                      "the per-track numbers are optimistic (selection on the "
                      "evaluation set). The reserved printed tracks are the "
                      "honest final check.",
                      ""])
    print(body)
    here = Path(__file__).resolve().parent
    (here / "report.md").write_text(body)
    write_csvs(rows, baseline, winner)
    print(f"wrote {here / 'report.md'}, trials.csv, per_track.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
