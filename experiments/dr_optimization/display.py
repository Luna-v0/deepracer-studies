"""Code-rendered previews of what a round will run (presentation only).

Builds DataFrames from the live Condition objects and the car-calibrated
group settings so a notebook can display the exact plan and DR feature
values at the top, instead of describing them in markdown. Nothing here
launches training or mutates state.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import pandas as pd

from .conditions import Condition
from .settings import GROUPS, Group, group_settings


def _fmt(value: object) -> str:
    """Render one DR setting value as a compact single line.

    Args:
        value: A knob value: scalar, range tuple, or nested dict.

    Returns:
        A short string; floats use ``%g`` so 0.05 stays 0.05, ranges read
        as ``[lo, hi]`` and dicts as ``{k=v, ...}``.
    """
    if isinstance(value, tuple):
        return "[" + ", ".join(_fmt(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}={_fmt(v)}" for k, v in value.items()) + "}"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def conditions_frame(
    conditions: Sequence[Condition],
    groups: Sequence[Group] = GROUPS,
) -> pd.DataFrame:
    """Condition x group matrix showing which DR groups each cell enables.

    Args:
        conditions: The round's cells, e.g. ``ablation_conditions()``.
        groups: Group columns to show; defaults to all six. Pass
            ``FEATURE_GROUPS`` for the feature front so off-side groups
            are not listed.

    Returns:
        DataFrame indexed by condition name, one column per group; ``on``
        where the group is active in that cell, ``-`` otherwise.
    """
    rows = []
    for cond in conditions:
        row = {"condition": cond.name}
        for group in groups:
            row[group] = "on" if group in cond.groups else "-"
        rows.append(row)
    return pd.DataFrame(rows).set_index("condition")


def _stage_summary(stage: object) -> str:
    """Compact parameter digest of an appended DR stage.

    Args:
        stage: A genesis ``Stage`` (action DR, track appearance, background).

    Returns:
        ``{k=v, ...}`` of its non-empty parameters when introspectable,
        else the class name; never raises on an opaque stage.
    """
    try:
        if dataclasses.is_dataclass(stage) and not isinstance(stage, type):
            params = dataclasses.asdict(stage)
        elif hasattr(stage, "__dict__"):
            params = vars(stage)
        else:
            return type(stage).__name__
        kept = {k: v for k, v in params.items()
                if v not in (None, (), {}, [], 0, 0.0, False)}
        return _fmt(kept) if kept else type(stage).__name__
    except Exception:
        return type(stage).__name__


def settings_frame(groups: Sequence[Group] = GROUPS) -> pd.DataFrame:
    """Long-form catalog of the actual DR feature values per group.

    Args:
        groups: Groups to show; defaults to all six.

    Returns:
        DataFrame with columns ``group`` / ``channel`` / ``setting`` /
        ``value``, one row per knob, rendered from :func:`group_settings`
        (the live car-calibrated ranges). ``channel`` is camera, physics
        or stage; the features are shown by code rather than restated in
        prose.
    """
    settings = group_settings()
    rows = []
    for group in groups:
        dr = settings[group]
        for key, value in dr.camera.items():
            rows.append({"group": group, "channel": "camera",
                         "setting": key, "value": _fmt(value)})
        for key, value in dr.rand.items():
            rows.append({"group": group, "channel": "physics",
                         "setting": key, "value": _fmt(value)})
        for stage in dr.extra:
            rows.append({"group": group, "channel": "stage",
                         "setting": type(stage).__name__,
                         "value": _stage_summary(stage)})
    return pd.DataFrame(rows)
