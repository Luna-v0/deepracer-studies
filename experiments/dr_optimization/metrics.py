"""Per-track holdout metric readers shared by the runner and results.

Completion values are extracted clean-first (the proposal's E19 lap
semantics) with a plain-completion fallback for legacy records; nothing
here aggregates across seeds.
"""

__all__ = ["CLEAN_COMPLETION_KEY"]

#: Per-track metric the evaluator adds alongside ``completion_rate``:
#: episodes that completed a lap AND never halted — the proposal's
#: clean-lap semantics for E19 (proposal.typ :1418, :1869). Records
#: written before the key exist without it; the gate then falls back.
CLEAN_COMPLETION_KEY = "clean_completion_rate"


def _track_completions(holdout: dict) -> list[float]:
    """Completion rates across the per-track holdout metric dicts.

    Args:
        holdout: ``{track: metrics}`` as stored in ``EvalRecord.holdout``
            (empty dicts / tracks without a finished episode are skipped).

    Returns:
        One completion rate per track that reported one.
    """
    return [float(m["completion_rate"]) for m in holdout.values()
            if isinstance(m, dict) and m.get("completion_rate") is not None]


def _holdout_completions(holdout: dict) -> tuple[list[float], str | None]:
    """Per-track completion values for the decision gate, plus the basis.

    Prefers ``clean_completion_rate`` (lap completed without a halt, the
    E19 semantics) and falls back to ``completion_rate`` for records the
    evaluator wrote before that key existed, so legacy runs stay usable.
    A record where only some tracks carry the key uses the clean value
    where present and is labelled ``"mixed"``.

    Args:
        holdout: ``{track: metrics}`` as stored in ``EvalRecord.holdout``.

    Returns:
        ``(values, basis)``: one float per track that reported either
        key, and the basis as :data:`CLEAN_COMPLETION_KEY`,
        ``"completion_rate"``, ``"mixed"``, or ``None`` when no track
        reported a completion at all.
    """
    vals: list[float] = []
    n_clean = n_total = 0
    for m in holdout.values():
        if not isinstance(m, dict):
            continue
        clean = m.get(CLEAN_COMPLETION_KEY)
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
        return vals, CLEAN_COMPLETION_KEY
    if n_clean == 0:
        return vals, "completion_rate"
    return vals, "mixed"


def _track_means(holdout: dict, key: str) -> list[float]:
    """Values of one metric key across the per-track holdout dicts.

    Args:
        holdout: ``{track: metrics}`` as stored in ``EvalRecord.holdout``.
        key: Metric name to read from each track's dict.

    Returns:
        The values from tracks that reported the key.
    """
    return [float(m[key]) for m in holdout.values()
            if isinstance(m, dict) and m.get(key) is not None]


def _metric(metrics: dict, *keys: str) -> float | None:
    """First present value among ``keys`` in a metrics dict (legacy aliases).

    Args:
        metrics: Metrics dict from an eval record.
        keys: Candidate key names, best first.

    Returns:
        The first non-None value, or None when no key is present.
    """
    for k in keys:
        if metrics.get(k) is not None:
            return metrics[k]
    return None
