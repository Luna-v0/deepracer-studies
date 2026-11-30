"""Reading the round: holdout gates, record loading, and RMSE tables.

The gate rules prefer ``clean_completion_rate`` with a plain fallback
(missing data stays missing, never a zero); the loaders shape
perception records into the frame contract ``dr_optimization.decisions``
reads.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from experiments import dr_optimization

from .augment import offline_aug_config
from .config import RENDER_FOV_DEG

if TYPE_CHECKING:
    import pandas as pd


def pick_completion(track_metrics: dict) -> float | None:
    """The holdout gate value for one track: clean lap, else plain.

    Args:
        track_metrics: One track's metrics dict from a holdout eval.

    Returns:
        ``clean_completion_rate`` when present, else ``completion_rate``,
        else None (missing data stays missing, never a zero).
    """
    if not isinstance(track_metrics, dict):
        return None
    for key in ("clean_completion_rate", "completion_rate"):
        if track_metrics.get(key) is not None:
            return float(track_metrics[key])
    return None


def _track_values(holdout: dict, key: str) -> list[float]:
    """Collect one per-track metric across a holdout dict, skipping nulls.

    Args:
        holdout: ``{track: metrics}`` from a perception record.
        key: Metric name; ``"__completion__"`` routes through
            :func:`pick_completion` (clean-lap with plain fallback).

    Returns:
        The values the tracks reported.
    """
    out = []
    for m in holdout.values():
        v = (pick_completion(m) if key == "__completion__"
             else (m.get(key) if isinstance(m, dict) else None))
        if v is not None:
            out.append(float(v))
    return out


def _gate_values(holdout: dict) -> tuple[list[float], str | None]:
    """Clean-first gate values for one run's holdout, plus the basis label.

    Same fallback contract as :func:`pick_completion` (and
    ``dr_optimization._holdout_completions``): ``clean_completion_rate``
    where present, plain ``completion_rate`` otherwise.

    Args:
        holdout: ``{track: metrics}`` from a perception record.

    Returns:
        ``(values, basis)`` with basis ``"clean_completion_rate"``,
        ``"completion_rate"``, ``"mixed"``, or None when no track
        reported a completion.
    """
    vals: list[float] = []
    n_clean = n_total = 0
    for m in holdout.values():
        if not isinstance(m, dict):
            continue
        clean = m.get("clean_completion_rate")
        comp = m.get("completion_rate")
        v = clean if clean is not None else comp
        if v is None:
            continue
        vals.append(float(v))
        n_total += 1
        if clean is not None:
            n_clean += 1
    if not vals:
        return [], None
    if n_clean == n_total:
        return vals, "clean_completion_rate"
    if n_clean == 0:
        return vals, "completion_rate"
    return vals, "mixed"


def load_perception_results(root: str) -> pd.DataFrame:
    """Collect every perception record under root into a dr_optimization frame.

    The frame carries the columns :func:`experiments.dr_optimization.aggregate`
    / :func:`~experiments.dr_optimization.decisions` /
    :func:`~experiments.dr_optimization.plot_conditions` read — including the
    clean-first ``holdout_gate_*`` family — so the observation half plugs
    into the round's frozen decision code; the RMSE columns ride along
    for the perception-only reading.

    Args:
        root: Runs root holding ``<condition>/seed<seed>/`` records.

    Returns:
        One row per (condition, seed); in-loop completion/progress are
        None (supervised runs have no RL in-loop eval), the gate/holdout
        columns come from the merged closed-loop eval, preferring each
        track's ``clean_completion_rate`` and falling back to
        ``completion_rate`` (basis reported per run).
    """
    import pandas as pd

    rows = []
    for path in sorted(Path(root).rglob("perception_record.json")):
        rec = json.loads(path.read_text())
        holdout = rec.get("holdout") or {}
        comps = _track_values(holdout, "__completion__")
        gate_vals, gate_basis = _gate_values(holdout)
        prog = _track_values(holdout, "mean_progress_m")
        offs = _track_values(holdout, "offtrack_rate")
        row = {
            "run_dir": str(path.parent),
            "condition": rec.get("condition", rec.get("variant",
                                                      path.parent.parent.name)),
            "seed": rec.get("seed", -1),
            "completion_rate": None, "mean_progress_m": None,
            "off_track_frac": None,
            "holdout_completion": (sum(comps) / len(comps)) if comps else None,
            "holdout_completion_min": min(comps) if comps else None,
            "holdout_gate_completion": (
                sum(gate_vals) / len(gate_vals)) if gate_vals else None,
            "holdout_gate_basis": gate_basis,
            "holdout_uses_clean": gate_basis == "clean_completion_rate",
            "holdout_mixed_basis": gate_basis == "mixed",
            "holdout_progress_mean": (sum(prog) / len(prog)) if prog else None,
            "holdout_offtrack_rate": (sum(offs) / len(offs)) if offs else None,
            "holdout_n_tracks": len(holdout),
            "rmse_mean": rec.get("rmse_mean"),
            "normalized_mse": rec.get("normalized_mse"),
            "status": rec.get("status"),
        }
        for track, m in holdout.items():
            slug = "".join(c if c.isalnum() else "_" for c in track)
            ok = isinstance(m, dict)
            row[f"holdout_completion_{slug}"] = (
                m.get("completion_rate") if ok else None)
            row[f"holdout_clean_completion_{slug}"] = (
                m.get("clean_completion_rate") if ok else None)
            row[f"holdout_gate_completion_{slug}"] = pick_completion(m)
        rows.append(row)
    return pd.DataFrame(rows)


def rmse_table(root: str) -> pd.DataFrame:
    """Per-condition seed-mean RMSE columns for the supervised reading.

    Args:
        root: The round's runs root.

    Returns:
        One row per condition: n_seeds, rmse_mean, normalized_mse
        (1.0 = the stock network's holdout error).
    """

    df = load_perception_results(root)
    if df.empty:
        return df
    return (df.groupby("condition")
              .agg(n_seeds=("seed", "nunique"),
                   rmse_mean=("rmse_mean", "mean"),
                   normalized_mse=("normalized_mse", "mean"))
              .reset_index())


def e19_track_rule(holdout: dict) -> dict:
    """Apply E19's per-track reading to one run's closed-loop holdout.

    Args:
        holdout: ``{track: metrics}`` with clean/plain completion values.

    Returns:
        ``{"tracks_at_threshold": int, "passes_e19": bool,
        "per_track": {track: completion or None}}`` — pass = at least two
        tracks at :data:`dr_optimization.E19_THRESHOLD` (proposal :1869).
    """
    per_track = {t: pick_completion(m) for t, m in holdout.items()}
    at = sum(1 for v in per_track.values()
             if v is not None and v >= dr_optimization.E19_THRESHOLD)
    return {"tracks_at_threshold": at, "passes_e19": at >= 2,
            "per_track": per_track}


def combined_conditions_frame(roots: Sequence[str] = ("runs/dr_feature",),
                              perception_root: str = "runs/dr_perception",
                              ) -> pd.DataFrame:
    """Stack this round's records on the policy round's for the 6-group read.

    Proposal :108 makes the decoupled round two-sided and non-overlapping
    (each group reaches one network only), so the six alone-groups'
    numbers live half in ``runs/dr_feature`` and half here; decisions()
    then counts across all six as intended.

    Args:
        roots: Policy-side runs roots from :func:`load_results`.
        perception_root: This round's runs root.

    Returns:
        The concatenated frame (empty halves simply contribute nothing).
    """
    import pandas as pd

    frames = [load_perception_results(perception_root)]
    for r in roots:
        if Path(r).is_dir():
            frames.append(dr_optimization.load_results(r))
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames \
        else pd.DataFrame()


def pixel_shift_note(cond: dr_optimization.Condition) -> str:
    """Human-readable geometry mapping for one condition's plan row.

    Args:
        cond: Any condition from :func:`perception_matrix`.

    Returns:
        One line naming the crop fraction and the max vertical shift in
        degrees for the condition's camera_geometry group.
    """
    geo = offline_aug_config(cond)["geometry"]
    if not geo:
        return "no geometry jitter"
    crop = geo.get("crop", 0.0)
    shift_deg = geo.get("shift_frac", 0.0) * RENDER_FOV_DEG
    return (f"crop<= {crop:.1%} of the frame, vertical shift <= "
            f"{shift_deg:.1f} deg of the {RENDER_FOV_DEG:.0f} deg render")
