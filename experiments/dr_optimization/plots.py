"""The conditions bar chart: mean with the worst-seed marker and the gate.

Plots the same column :func:`.results.decisions` scores so the figure
always matches the H2/RQ2 verdict; report-order rows come from the
condition matrix in :mod:`.conditions`.
"""

from typing import TYPE_CHECKING

from .conditions import condition_matrix
from .results import HOLDOUT_DECISION_COL, HOLDOUT_GATE_DECISION_COL, _decision_column
from .settings import E19_THRESHOLD

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["plot_conditions"]


def plot_conditions(agg: "pd.DataFrame", path: str,
                    col: str | None = None) -> str:
    """Bar chart of per-condition completion with the worst-seed marker.

    Defaults to the same column :func:`decisions` scores (the clean-first
    holdout gate when present, else the legacy holdout column, else the
    in-loop self-DR column), so the figure matches the H2/RQ2 verdicts;
    pass ``col`` to plot the other family.

    Args:
        agg: The frame from :func:`~.results.aggregate`.
        path: Output PNG path.
        col: Column to plot; None picks the decision column.

    Returns:
        The path written.
    """
    import matplotlib.pyplot as plt

    col = col or _decision_column(agg)
    worst_col = col.replace("_mean", "_worst")
    if worst_col not in agg.columns:
        worst_col = "completion_worst"
    matrix_order = [c.name for c in condition_matrix()]
    present = list(agg["condition"])
    # Matrix order first; conditions outside the matrix (e.g. the camera
    # notebooks' "selected") keep their frame order at the end.
    order = [c for c in matrix_order if c in set(present)]
    order += [c for c in present if c not in matrix_order]
    plot_df = agg.set_index("condition").reindex(order).reset_index()
    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = range(len(plot_df))
    ax.bar(x, plot_df[col], color="#2f7de1", alpha=0.85,
           label="mean over seeds")
    ax.scatter(x, plot_df[worst_col], color="#1c1c1e", zorder=3,
               label="worst seed")
    ax.axhline(E19_THRESHOLD, color="#6b6b70", linestyle="--", linewidth=1,
               label=f"E19 threshold {E19_THRESHOLD:.0%}")
    ax.set_xticks(list(x))
    ax.set_xticklabels(plot_df["condition"], rotation=45, ha="right",
                       fontsize=8)
    ax.set_ylabel("clean-lap completion (holdout, DR-stripped)"
                  if col in (HOLDOUT_GATE_DECISION_COL, HOLDOUT_DECISION_COL)
                  else "clean-lap completion (in-loop self-DR)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
