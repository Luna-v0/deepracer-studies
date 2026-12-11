"""Run discovery and per-track holdout outcomes for the arch comparison.

Every number here is recomputed from the holdout telemetry parquets, then
checked against the run's ``eval_record.json`` (they must agree exactly).
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.arch_comparison.analysis import config as C

#: Telemetry columns one per-track read needs.
_COLUMNS: tuple[str, ...] = (
    "env", "episode", "step", "done", "progress_delta", "progress_m",
    "track_len", "dt", "speed", "term_reason", "dir_sign",
)

#: Terminations that count as a halt (the study's clean-lap rule).
_HALT_REASONS: tuple[str, ...] = ("off_track", "flipped")


@dataclass(frozen=True)
class Run:
    """One finished training run, with its in-loop and holdout summaries.

    Attributes:
        campaign: Campaign root name under ``runs/arch_comparison``.
        protocol: Holdout protocol (``nominal`` or ``keepdr``).
        worker: Worker directory the run was launched by (``w0``/``w1``).
        run_dir: Absolute run directory holding ``eval_record.json``.
        spec_id: Spec hash that names the run directory.
        seed: Training seed.
        created_at: Record timestamp.
        steps: Env steps actually trained.
        early_stopped: Whether the plateau rule ended training.
        inloop_clean: Final in-loop clean completion, pooled over train tracks.
        inloop_completion: Final in-loop completion rate (halts allowed).
        inloop_speed: Final in-loop mean speed.
        holdout_clean: Mean holdout clean completion over the eval tracks.
        holdout: Per-track holdout metrics as the record wrote them.
        hp: Hyper-parameters that make the trial unique within its campaign.
    """

    campaign: str
    protocol: str
    worker: str
    run_dir: Path
    telemetry_dir: Path
    spec_id: str
    seed: int
    created_at: str
    steps: int
    early_stopped: bool
    inloop_clean: float
    inloop_completion: float
    inloop_speed: float
    holdout_clean: float
    holdout: dict = field(repr=False)
    hp: tuple = field(default=(), repr=False)

    @property
    def key(self) -> tuple[str, str, int]:
        """Identity of the trained policy: campaign, spec hash, seed."""
        return (self.campaign, self.spec_id, self.seed)

    @property
    def policy_key(self) -> tuple:
        """Identity of the trained weights: seed, recipe and steps trained."""
        return (self.seed, self.hp, self.steps)

    @property
    def label(self) -> str:
        """Short label used in tables and figure legends."""
        return f"{self.campaign}/{self.spec_id}/s{self.seed % 100000}"


def _hp_key(spec: dict) -> tuple:
    """Flatten the searched hyper-parameters of one spec into a hashable key.

    Args:
        spec: The record's ``spec`` block.

    Returns:
        Sorted ``(key, value)`` pairs of the PPO block and the reward scales,
        flattened to a tuple; two runs with equal keys trained the same recipe.
    """
    items: list[tuple[str, object]] = []

    def _walk(prefix: str, value) -> None:
        if isinstance(value, dict):
            for k in sorted(value):
                _walk(f"{prefix}.{k}", value[k])
        elif isinstance(value, (list, tuple)):
            items.append((prefix, tuple(value)))
        else:
            items.append((prefix, value))

    _walk("ppo", spec.get("algorithm", {}).get("ppo", {}))
    _walk("reward", spec.get("env", {}).get("reward_scales", {}))
    return tuple(items)


def _read_record(path: Path) -> Run | None:
    """Parse one ``eval_record.json`` into a :class:`Run`.

    A keep-dr rescore record carries only the holdout; its training metrics
    come from the sibling record of the same run.

    Args:
        path: Path to the record.

    Returns:
        The run, or None when no holdout and no training block can be found.
    """
    record = json.loads(path.read_text())
    holdout = record.get("holdout") or {}
    rescored = Path(path).name == C.RESCORE_RECORD
    if rescored and ("train" not in record or "metrics" not in record):
        sibling = path.parent / "eval_record.json"
        if sibling.exists():
            base = json.loads(sibling.read_text())
            record.setdefault("train", base.get("train"))
            record.setdefault("metrics", base.get("metrics"))
    if not holdout or "train" not in record or "metrics" not in record:
        return None
    if record["train"] is None or record["metrics"] is None:
        return None
    run_dir = path.parent
    metrics = record["metrics"]
    policy = ((record.get("eval_conditions") or {}).get("holdout") or {}).get("policy")
    if policy is None:
        policy = "condition-aware" if record["spec"]["eval"].get("keep_dr") else "nominal"
    return Run(
        campaign=run_dir.parent.parent.parent.parent.name,
        protocol="keepdr" if policy == "condition-aware" else "nominal",
        worker=run_dir.parent.parent.parent.name,
        run_dir=run_dir,
        telemetry_dir=run_dir / ("telemetry_keepdr" if rescored else "telemetry"),
        spec_id=record["spec_id"],
        seed=int(record["seed"]),
        created_at=str(record.get("created_at", "")),
        steps=int(record["train"]["total_env_steps"]),
        early_stopped=bool(record["train"].get("early_stopped", False)),
        inloop_clean=float(metrics["clean_completion_rate"]),
        inloop_completion=float(metrics["completion_rate"]),
        inloop_speed=float(metrics["mean_speed_mps"]),
        holdout_clean=float(np.mean([m["clean_completion_rate"]
                                     for m in holdout.values()])),
        holdout=holdout,
        hp=_hp_key(record["spec"]),
    )


def discover_runs(campaigns: tuple[str, ...] = C.CAMPAIGNS,
                  with_rescore: bool = True) -> list[Run]:
    """Find every finished run in the given campaign roots.

    Args:
        campaigns: Campaign names under ``runs/arch_comparison``.
        with_rescore: Also read the keep-dr rescore records of finished runs.

    Returns:
        Runs sorted by campaign, creation time and spec hash.
    """
    runs: list[Run] = []
    for campaign in campaigns:
        root = C.REPO_ROOT / "runs" / "arch_comparison" / campaign
        for path in sorted(root.glob("w*/arch_comparison/*/*/eval_record.json")):
            run = _read_record(path)
            if run is not None:
                runs.append(run)
            rescored = path.parent / C.RESCORE_RECORD
            if with_rescore and rescored.exists():
                extra = _read_record(rescored)
                if extra is not None:
                    runs.append(extra)
    return sorted(runs, key=lambda r: (r.campaign, r.protocol, r.created_at,
                                       r.spec_id, r.seed))


def unique_runs(runs: list[Run]) -> list[Run]:
    """Drop repeated records of the same trained policy, keeping the first.

    Args:
        runs: Runs as :func:`discover_runs` returns them.

    Returns:
        One run per trained policy; a re-run of the same recipe and seed keeps
        only its first record.
    """
    seen: dict[tuple, Run] = {}
    for run in runs:
        seen.setdefault(run.policy_key, run)
    return list(seen.values())


def protocol_panel(runs: list[Run], protocol: str) -> list[Run]:
    """Keep only the runs of one holdout protocol, one per trained policy.

    Args:
        runs: Candidate runs.
        protocol: ``nominal`` (all DR stripped) or ``keepdr`` (direction kept).

    Returns:
        The subset, deduplicated on the trained weights.
    """
    kept: dict[tuple, Run] = {}
    for run in runs:
        if run.protocol == protocol:
            kept.setdefault(run.policy_key, run)
    return list(kept.values())


def track_outcomes(path: Path) -> dict:
    """Per-track outcome summary recomputed from one holdout parquet.

    Args:
        path: A ``holdout_<track>.parquet`` written by the evaluator.

    Returns:
        Episode counts, clean/completion rates, exit and timeout rates, mean
        speed, exits per 100 m driven, and the per-direction split.
    """
    frame = pd.read_parquet(path, columns=list(_COLUMNS))
    frame = frame.sort_values(["env", "step"], kind="stable")
    keys = ["env", "episode"]
    grouped = frame.groupby(keys, sort=False)
    per = pd.DataFrame({
        "steps": grouped.size(),
        "progress_m": grouped["progress_delta"].sum(),
        "speed": grouped["speed"].mean(),
        "done": grouped["done"].max(),
        "track_len": grouped["track_len"].first(),
    })
    terminal = frame[frame["done"].astype(bool)]
    per["term_reason"] = (terminal.groupby(keys, sort=False)["term_reason"]
                          .last().reindex(per.index).fillna("unfinished"))
    per["dir_sign"] = grouped["dir_sign"].first()
    per["exits"] = per["term_reason"].isin(_HALT_REASONS)
    per["timeouts"] = per["term_reason"].eq("timeout")
    per["completed"] = per["progress_m"] >= per["track_len"]
    per["clean"] = per["completed"] & ~per["exits"]
    ended = per[per["done"].astype(bool)]
    distance = float(ended["progress_m"].sum())
    out = {
        "episodes": int(len(ended)),
        "unfinished": int((~per["done"].astype(bool)).sum()),
        "clean": float(ended["clean"].mean()),
        "completion": float(ended["completed"].mean()),
        "exit_rate": float(ended["exits"].mean()),
        "timeout_rate": float(ended["timeouts"].mean()),
        "speed": float(ended["speed"].mean()),
        "progress_m": float(ended["progress_m"].mean()),
        "track_len": float(per["track_len"].iloc[0]),
        "distance_m": distance,
        "exits_per_100m": float(100.0 * ended["exits"].sum() / max(distance, 1e-9)),
        "neg_frac": float((ended["dir_sign"] < 0).mean()),
    }
    for sign, tag in ((1.0, "fwd"), (-1.0, "rev")):
        side = ended[ended["dir_sign"] == sign]
        out[f"n_{tag}"] = int(len(side))
        out[f"exit_rate_{tag}"] = (float(side["exits"].mean()) if len(side)
                                   else float("nan"))
        out[f"clean_{tag}"] = (float(side["clean"].mean()) if len(side)
                               else float("nan"))
    return out


def outcome_panel(runs: list[Run], protocol: str) -> pd.DataFrame:
    """Long table of per-track outcomes, one row per (run, track).

    Args:
        runs: Candidate runs (any protocol; only ``protocol`` is kept).
        protocol: Holdout protocol to read (``nominal`` or ``keepdr``).

    Returns:
        Columns: campaign, spec_id, seed, protocol, run, track, inloop_clean,
        holdout_clean plus every :func:`track_outcomes` field.
    """
    rows = []
    for run in protocol_panel(runs, protocol):
        for track in sorted(run.holdout):
            path = run.telemetry_dir / f"holdout_{track}.parquet"
            stats = track_outcomes(path)
            recorded: dict[str, float] = run.holdout[track]
            exits = (recorded["off_track_rate"] if "off_track_rate" in recorded
                     else recorded["offtrack_rate"])
            _check(stats["clean"], recorded["clean_completion_rate"], path, "clean")
            _check(stats["exit_rate"], exits, path, "exit_rate")
            rows.append({
                "campaign": run.campaign, "protocol": run.protocol,
                "worker": run.worker, "spec_id": run.spec_id, "seed": run.seed,
                "run": run.label, "track": track,
                "inloop_clean": run.inloop_clean,
                "holdout_clean": run.holdout_clean,
                "episodes": stats["episodes"], **stats,
            })
    return pd.DataFrame(rows)


def _check(computed: float, recorded: float, path: Path, metric: str) -> None:
    """Raise when a recomputed rate disagrees with the stored record.

    Args:
        computed: Rate recomputed from the parquet.
        recorded: Same rate as ``eval_record`` stored it.
        path: Parquet the rate came from (named in the error).
        metric: Metric name (named in the error).

    Raises:
        ValueError: If the two differ by more than 1e-6.
    """
    if not np.isclose(computed, recorded, atol=1e-6, rtol=0):
        raise ValueError(f"{path}: recomputed {metric}={computed:.9f} "
                         f"!= record {recorded:.9f}")


def track_summary(panel: pd.DataFrame, by: str = "track") -> pd.DataFrame:
    """Average every outcome over runs, grouped by track (or another key).

    Args:
        panel: Output of :func:`outcome_panel`.
        by: Grouping column.

    Returns:
        One row per group with mean outcomes, plus the run count.
    """
    numeric = [c for c in panel.columns
               if panel[c].dtype.kind in "fi" and c not in ("seed",)]
    out = panel.groupby(by, sort=True)[numeric].mean()
    out["runs"] = panel.groupby(by, sort=True).size()
    return out
