"""Result frames, seed aggregation and the frozen H2/RQ2 decision rules.

Reads eval records into a DataFrame (in-loop self-DR metrics plus the
DR-stripped per-track holdout), aggregates per condition with the E19
mean/worst rule, and applies the proposal's decision thresholds from
:mod:`.settings` on the clean-first gate column.
"""

import json
from pathlib import Path
from typing import TYPE_CHECKING

from .metrics import (
    CLEAN_COMPLETION_KEY,
    _holdout_completions,
    _metric,
    _track_completions,
    _track_means,
)
from .settings import E19_THRESHOLD, RQ2_MARGIN_PP

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["HOLDOUT_DECISION_COL", "HOLDOUT_GATE_DECISION_COL",
           "SELF_DR_DECISION_COL", "aggregate", "decisions", "load_results"]


def load_results(root: str) -> "pd.DataFrame":
    """Collect every finished run's eval record under root into a DataFrame.

    Reads both metric families per run: the in-loop ``metrics`` (training
    tracks with the run's DR ON — learnability under self-DR) and the
    DR-stripped per-track ``holdout`` (Part N.3 transfer eval). The
    decision gate reads the clean-first ``holdout_gate_*`` values
    (:func:`metrics._holdout_completions`); the plain
    ``holdout_completion`` columns stay the descriptive laps-counted-with-late-halts family.

    Args:
        root: Runs root holding ``<group>/<variant>/eval_record.json``.

    Returns:
        A pandas DataFrame with condition, seed, the in-loop columns
        (completion_rate, mean_progress_m, off_track_frac), the holdout
        columns (holdout_completion, holdout_completion_min,
        holdout_progress_mean, holdout_offtrack_rate, holdout_n_tracks,
        plus one holdout_completion_<track> and one
        holdout_clean_completion_<track> column per holdout track), and
        the gate columns (holdout_gate_completion, holdout_gate_basis,
        holdout_uses_clean, holdout_mixed_basis); holdout columns are
        None for records written before Part N.3.
    """
    import pandas as pd

    rows = []
    for path in sorted(Path(root).rglob("eval_record.json")):
        rec = json.loads(path.read_text())
        metrics = rec.get("metrics", rec)
        holdout = rec.get("holdout") or {}
        comps = _track_completions(holdout)
        gate_vals, gate_basis = _holdout_completions(holdout)
        row = {
            "run_dir": str(path.parent),
            "condition": rec.get("variant", path.parent.name),
            "seed": rec.get("seed", -1),
            "completion_rate": _metric(metrics, "completion_rate"),
            "mean_progress_m": _metric(metrics, "mean_progress_m"),
            "off_track_frac": _metric(metrics, "offtrack_rate",
                                      "off_track_frac"),
            "holdout_completion": (sum(comps) / len(comps)) if comps else None,
            "holdout_completion_min": min(comps) if comps else None,
            "holdout_gate_completion": (
                sum(gate_vals) / len(gate_vals)) if gate_vals else None,
            "holdout_gate_basis": gate_basis,
            "holdout_uses_clean": gate_basis == CLEAN_COMPLETION_KEY,
            "holdout_mixed_basis": gate_basis == "mixed",
            "holdout_progress_mean": (
                sum(_track_means(holdout, "mean_progress_m"))
                / len(_track_means(holdout, "mean_progress_m"))
                if holdout and _track_means(holdout, "mean_progress_m")
                else None),
            "holdout_offtrack_rate": (
                sum(_track_means(holdout, "offtrack_rate"))
                / len(_track_means(holdout, "offtrack_rate"))
                if holdout and _track_means(holdout, "offtrack_rate")
                else None),
            "holdout_n_tracks": len(holdout),
        }
        for track, m in holdout.items():
            slug = "".join(c if c.isalnum() else "_" for c in track)
            row[f"holdout_completion_{slug}"] = (
                m.get("completion_rate") if isinstance(m, dict) else None)
            row[f"holdout_clean_completion_{slug}"] = (
                m.get(CLEAN_COMPLETION_KEY) if isinstance(m, dict) else None)
        rows.append(row)
    return pd.DataFrame(rows)

#: Column feeding the H2/RQ2 decision rules: the DR-stripped holdout
#: completion gated CLEAN-FIRST — ``clean_completion_rate`` (lap driven
#: without a halt, the proposal's E19 semantics) where the evaluator
#: wrote it, plain ``completion_rate`` (laps counted even when the
#: episode halts afterwards, evaluator.py:299-306) for legacy records.
#: :func:`decisions` reports which basis actually fed the gate.
HOLDOUT_GATE_DECISION_COL = "holdout_gate_completion_mean"
#: Legacy pooled-holdout column (completion_rate family), for frames
#: aggregated before the clean gate existed.
HOLDOUT_DECISION_COL = "holdout_completion_mean"
#: In-loop self-DR column: kept as the secondary learnability readout.
SELF_DR_DECISION_COL = "completion_mean"


def _decision_column(agg: "pd.DataFrame") -> str:
    """Column the decision rules should read: gate, then holdout, then self-DR.

    Args:
        agg: The frame from :func:`aggregate`.

    Returns:
        The clean-first gate column when the frame carries non-null gate
        means, else the legacy pooled-holdout column when it carries
        non-null holdout means, else the in-loop
        ``SELF_DR_DECISION_COL`` (records predating the holdout eval).
    """
    for col in (HOLDOUT_GATE_DECISION_COL, HOLDOUT_DECISION_COL):
        if col in agg.columns and agg[col].notna().any():
            return col
    return SELF_DR_DECISION_COL


def aggregate(df: "pd.DataFrame") -> "pd.DataFrame":
    """Per-condition seed means/worst for both metric families (E19 rule).

    Args:
        df: The frame from :func:`load_results`.

    Returns:
        One row per condition: n_seeds; in-loop (self-DR learnability)
        completion_mean/completion_worst/progress_mean plus the
        learnability_completion_mean alias; holdout (transfer)
        holdout_completion_mean/holdout_completion_worst/
        holdout_progress_mean, the clean-first gate columns
        holdout_gate_completion_mean/holdout_gate_completion_worst,
        holdout_gate_clean_frac and holdout_gate_mixed_frac (added when
        the frame carries the gate column).
    """
    spec: dict = {
        "n_seeds": ("seed", "nunique"),
        "completion_mean": ("completion_rate", "mean"),
        "completion_worst": ("completion_rate", "min"),
        "progress_mean": ("mean_progress_m", "mean"),
        "holdout_completion_mean": ("holdout_completion", "mean"),
        "holdout_completion_worst": ("holdout_completion", "min"),
        "holdout_progress_mean": ("holdout_progress_mean", "mean")}
    gated = "holdout_gate_completion" in df.columns
    if gated:
        spec["holdout_gate_completion_mean"] = ("holdout_gate_completion",
                                                "mean")
        spec["holdout_gate_completion_worst"] = ("holdout_gate_completion",
                                                 "min")
    out = df.groupby("condition").agg(**spec).reset_index()
    if gated:
        # Shares of gated holdout runs per basis; decisions() turns them
        # into the reported completion metric (clean / mixed / legacy).
        g = df[df["holdout_gate_completion"].notna()]
        gc = g.groupby("condition")
        out["holdout_gate_clean_frac"] = out["condition"].map(
            gc["holdout_uses_clean"].mean())
        out["holdout_gate_mixed_frac"] = out["condition"].map(
            gc["holdout_mixed_basis"].mean())
    # The in-loop columns measure learnability under self-DR; alias them
    # explicitly so reports read unambiguously next to the holdout columns.
    out["learnability_completion_mean"] = out["completion_mean"]
    return out


def decisions(agg: "pd.DataFrame") -> dict:
    """Apply the proposal's H2 and RQ2 decision rules to the aggregation.

    The rules score the DR-stripped HOLDOUT completion (transfer to the
    real tracks), gated CLEAN-FIRST: the evaluator's
    ``clean_completion_rate`` (a lap completed without a halt, the E19
    semantics of proposal.typ :1418/:1869) when present, falling back to
    plain ``completion_rate`` for legacy records — the basis actually
    used is reported as ``holdout_completion_metric``. The in-loop
    self-DR numbers are reported alongside as secondary learnability
    keys and only drive the rules when the frame holds no holdout data
    at all (records predating Part N.3).

    Args:
        agg: The frame from :func:`aggregate`.

    Returns:
        Dict with ``decision_basis`` ("holdout" or "self_dr"),
        ``decision_metric_column`` (the column the rules read) and
        ``holdout_completion_metric`` (which completion metric fed the
        gate: "clean_completion_rate", "completion_rate", "mixed", or
        None on the self-DR basis), the count of alone-groups at/above
        E19_THRESHOLD (H2 predicts at most three of six) and the
        full-vs-best-alone margin in percentage points (RQ2 predicts
        within 10), plus ``learnability_*`` mirrors of both computed on
        the in-loop self-DR column.
    """

    def rule(col: str) -> tuple[int, float]:
        """(alone-groups at threshold, RQ2 margin pp) for one column."""
        if col not in agg.columns:
            return 0, 0.0
        alone = agg[agg["condition"].str.startswith("alone_")][col].dropna()
        full = agg[agg["condition"] == "full"][col].dropna()
        n_pass = int((alone >= E19_THRESHOLD).sum())
        best_alone = float(alone.max()) if len(alone) else 0.0
        full_mean = float(full.iloc[0]) if len(full) else 0.0
        return n_pass, round((best_alone - full_mean) * 100.0, 1)

    col = _decision_column(agg)
    n_pass, margin = rule(col)
    n_learn, margin_learn = rule(SELF_DR_DECISION_COL)
    holdout_metric: str | None = None
    if col == HOLDOUT_DECISION_COL:
        holdout_metric = "completion_rate"  # legacy pooled-holdout frame
    elif col == HOLDOUT_GATE_DECISION_COL:
        holdout_metric = "completion_rate"  # gate all-legacy by default
        if "holdout_gate_clean_frac" in agg.columns:
            fr = agg["holdout_gate_clean_frac"].dropna()
            clean_f = float(fr.mean()) if len(fr) else 0.0
            mx = agg.get("holdout_gate_mixed_frac")
            mixed_f = float(mx.dropna().mean()) if mx is not None else 0.0
            holdout_metric = ("clean_completion_rate" if clean_f >= 1.0 else
                              "mixed" if clean_f > 0.0 or mixed_f > 0.0
                              else "completion_rate")
    return {
        "decision_basis": "self_dr" if col == SELF_DR_DECISION_COL
                          else "holdout",
        "decision_metric_column": col,
        "holdout_completion_metric": holdout_metric,
        "h2_groups_at_threshold": n_pass,
        "h2_prediction": "at most 3 of 6",
        "rq2_margin_pp": margin,
        "rq2_prediction": f"within {RQ2_MARGIN_PP} pp",
        "learnability_h2_groups_at_threshold": n_learn,
        "learnability_rq2_margin_pp": margin_learn,
    }
