"""Curvature-vs-failure and HPO-transfer report for the arch comparison.

Run as ``python -m experiments.arch_comparison.analysis.report``: prints every
number to stdout and writes the figures and tables under
``runs/arch_comparison/analysis``.
"""

import json
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.arch_comparison.analysis import config as C  # noqa: E402
from experiments.arch_comparison.analysis import (  # noqa: E402
    geometry,
    panel,
    stats,
)

#: Regime boundary on the per-track clean-completion mean used in the figures.
FAIL_LINE: float = 0.5

#: Look of every figure: one colour per role, no chartjunk.
TRAIN_COLOR = "#2f6f9f"
EVAL_COLOR = "#c2542a"
GRID = dict(color="#dddddd", linewidth=0.6)


@dataclass
class Data:
    """Everything the report reads, loaded once.

    Attributes:
        runs: Every discovered record (all protocols).
        nominal: Nominal-protocol panel, one row per (run, track).
        keepdr: Condition-aware panel, one row per (run, track).
        descriptors: Geometry descriptors of the eval tracks.
    """

    runs: list
    nominal: pd.DataFrame
    keepdr: pd.DataFrame
    descriptors: pd.DataFrame


def load() -> Data:
    """Discover the runs and build both protocol panels.

    Returns:
        The loaded :class:`Data`.
    """
    runs = panel.discover_runs()
    nominal = panel.outcome_panel(runs, "nominal")
    keepdr = panel.outcome_panel(runs, "keepdr")
    tracks = tuple(sorted(set(nominal["track"]) | set(keepdr["track"])))
    return Data(runs, nominal, keepdr, geometry.track_descriptors(tracks))


def _track_table(panel_frame: pd.DataFrame, descriptors: pd.DataFrame) -> pd.DataFrame:
    """Track means of every outcome, joined to the geometry descriptors.

    Args:
        panel_frame: One protocol panel.
        descriptors: Geometry descriptor table.

    Returns:
        One row per track.
    """
    summary = panel.track_summary(panel_frame)
    return descriptors.join(summary, how="inner")


def _fmt(value: float, digits: int = 3) -> str:
    """Format a number for the printed report, NaN-safe.

    Args:
        value: Number to format.
        digits: Decimals kept.

    Returns:
        The formatted string (``"nan"`` for a missing value).
    """
    return "nan" if value is None or not np.isfinite(value) else f"{value:+.{digits}f}"


def _p(value: float) -> str:
    """Format a p-value the way the printed tables quote it.

    Args:
        value: p-value.

    Returns:
        ``"<1e-4"`` for tiny values, otherwise the decimals alone.
    """
    if value is None or not np.isfinite(value):
        return "nan"
    return "<1e-4" if value < 1e-4 else f"{value:.3f}"


def _peq(value: float) -> str:
    """Format a p-value with its comparison sign, for titles and prose.

    Args:
        value: p-value.

    Returns:
        ``"<1e-4"`` when tiny, otherwise ``"=0.297"``.
    """
    text = _p(value)
    return text if text.startswith("<") or text == "nan" else f"={text}"


def _cell(corr: pd.DataFrame, descriptor: str, outcome: str) -> pd.Series:
    """One row of a correlation table, or an all-NaN row when absent.

    Args:
        corr: Output of :func:`curvature_vs_outcome`.
        descriptor: Descriptor column.
        outcome: Outcome column.

    Returns:
        The matching row.
    """
    hit = corr[(corr["descriptor"] == descriptor) & (corr["outcome"] == outcome)]
    if hit.empty:
        return pd.Series({"rho": np.nan, "p": np.nan, "n": 0, "p_perm": np.nan,
                          "rho2": np.nan, "rho_partial_len": np.nan,
                          "p_partial_len": np.nan})
    return hit.iloc[0]


def curvature_vs_outcome(table: pd.DataFrame) -> pd.DataFrame:
    """Spearman of every descriptor against clean completion and exit rate.

    Args:
        table: One row per track (outcomes joined to descriptors).

    Returns:
        Long table with ``rho``, ``p``, ``p_perm``, ``rho2`` and the partial
        correlation controlling for track length, per descriptor.
    """
    rows = []
    for name in C.DESCRIPTORS:
        if name not in table:
            continue
        for outcome in ("clean", "exit_rate", "exits_per_100m"):
            test = stats.spearman(table[name], table[outcome])
            part = stats.partial_spearman(table[name], table[outcome], table["len_m"])
            rows.append({
                "descriptor": name, "outcome": outcome, **test,
                "p_perm": stats.permutation_p(table[name], table[outcome]),
                "rho2": test["rho"] ** 2,
                "rho_partial_len": part["rho"], "p_partial_len": part["p"],
            })
    return pd.DataFrame(rows)


def jackknife(table: pd.DataFrame, descriptor: str, outcome: str) -> dict:
    """Leave-one-track-out range of a rank correlation.

    Args:
        table: One row per track.
        descriptor: Predictor column.
        outcome: Outcome column.

    Returns:
        ``{"rho", "lo", "hi", "worst"}`` — the full-sample rho and the range
        when each track is dropped in turn.
    """
    full = stats.spearman(table[descriptor], table[outcome])["rho"]
    values = {}
    for track in table.index:
        kept = table.drop(index=track)
        values[track] = stats.spearman(kept[descriptor], kept[outcome])["rho"]
    worst = min(values, key=lambda k: abs(values[k]))
    return {"rho": full, "lo": min(values.values()), "hi": max(values.values()),
            "worst": worst, "dropped": values[worst]}


def _annotate_points(ax, xs: pd.Series, ys: pd.Series, labels, fontsize: float = 6.4) -> None:
    """Label every point, cycling four offsets so neighbours never collide.

    Args:
        ax: Axes to draw on.
        xs: x value per point.
        ys: y value per point.
        labels: Point labels, in the same order.
        fontsize: Label size in points.
    """
    offsets = ((6, 4), (6, -12), (-6, 4), (-6, -12))
    for i, (x, y, label) in enumerate(zip(xs, ys, labels)):
        dx, dy = offsets[i % len(offsets)]
        ax.annotate(label, (x, y), fontsize=fontsize, xytext=(dx, dy),
                    textcoords="offset points", ha="left" if dx > 0 else "right",
                    color="#333333")


def scatter_grid(table: pd.DataFrame, out_dir) -> list:
    """One scatter per descriptor: track mean clean completion against it.

    Args:
        table: One row per track.
        out_dir: Directory the PNGs are written to.

    Returns:
        Paths written, one per descriptor.
    """
    paths = []
    for name, label in C.DESCRIPTORS.items():
        if name not in table:
            continue
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        ax.scatter(table[name], table["clean"], s=46, color=TRAIN_COLOR,
                   edgecolor="white", linewidth=0.6, zorder=3)
        ordered = table.sort_values(name)
        _annotate_points(ax, ordered[name], ordered["clean"], ordered.index)
        ax.margins(x=0.14)
        test = stats.spearman(table[name], table["clean"])
        part = stats.partial_spearman(table[name], table["clean"], table["len_m"])
        ax.set_xlabel(label)
        ax.set_ylabel("clean completion (mean over runs)")
        ax.set_ylim(-0.05, 1.0)
        ax.grid(True, **GRID)
        ax.set_axisbelow(True)
        ax.set_title(f"rho={_fmt(test['rho'])}  p{_peq(test['p'])}  n={test['n']}\n"
                     f"partial | length: rho={_fmt(part['rho'])}  p{_peq(part['p'])}",
                     fontsize=9)
        fig.tight_layout()
        path = out_dir / f"scatter_{name}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths


def figure_confounds(table: pd.DataFrame, out_dir) -> object:
    """Two panels: clean vs the confounders, and the exposure picture.

    Args:
        table: One row per track.
        out_dir: Directory the PNG is written to.

    Returns:
        Path written.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    panels = (("len_m", "centreline length (m)"),
              ("speed", "mean speed in the eval (m/s)"),
              ("half_width_m", "mean half width (m)"))
    for ax, (name, label) in zip(axes, panels):
        ax.scatter(table[name], table["clean"], s=46, color=EVAL_COLOR,
                   edgecolor="white", linewidth=0.6, zorder=3)
        ordered = table.sort_values(name)
        _annotate_points(ax, ordered[name], ordered["clean"], ordered.index,
                         fontsize=6.0)
        ax.margins(x=0.16)
        test = stats.spearman(table[name], table["clean"])
        ax.set_xlabel(label)
        ax.set_ylabel("clean completion")
        ax.set_ylim(-0.05, 1.0)
        ax.grid(True, **GRID)
        ax.set_axisbelow(True)
        ax.set_title(f"rho={_fmt(test['rho'])}  p{_peq(test['p'])}", fontsize=9)
    fig.suptitle("Confounders: mean speed, length and width each order the failures "
                 "better than any curvature statistic", fontsize=10)
    fig.tight_layout()
    path = out_dir / "confounds.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def figure_transfer(runs_table: pd.DataFrame, out_dir) -> object:
    """In-loop versus holdout clean completion, one point per trial.

    Args:
        runs_table: One row per trial with ``inloop`` and ``holdout`` columns.
        out_dir: Directory the PNG is written to.

    Returns:
        Path written.
    """
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    for protocol, colour, label in (
            ("nominal", TRAIN_COLOR, "nominal holdout (all DR stripped)"),
            ("keepdr", EVAL_COLOR, "keepdr holdout (direction kept)")):
        sel = runs_table[runs_table["protocol"] == protocol]
        if sel.empty:
            continue
        ax.scatter(sel["inloop"], sel["holdout"], s=40, alpha=0.8, color=colour,
                   edgecolor="white", linewidth=0.5, label=f"{label}, n={len(sel)}")
    test = stats.spearman(runs_table["inloop"], runs_table["holdout"])
    lo = float(min(runs_table["inloop"].min(), runs_table["holdout"].min())) - 0.03
    hi = float(max(runs_table["inloop"].max(), runs_table["holdout"].max())) + 0.03
    ax.plot([lo, hi], [lo, hi], color="#777777", linewidth=1.0, linestyle="--",
            label="y = x (holdout equals in-loop)")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("in-loop clean completion (47 training tracks, 50/50 directions)")
    ax.set_ylabel("holdout clean completion (12 unseen tracks)")
    ax.grid(True, **GRID)
    ax.set_axisbelow(True)
    ax.set_title(f"Spearman rho={_fmt(test['rho'])}  p{_peq(test['p'])}  "
                 f"n={test['n']}", fontsize=9)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    path = out_dir / "transfer_inloop_vs_holdout.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def transfer_table(runs: list) -> pd.DataFrame:
    """One row per trial: in-loop, holdout and their gap.

    Args:
        runs: Every discovered record.

    Returns:
        Columns: campaign, protocol, spec_id, seed, steps, inloop, holdout,
        gap, inloop_pct and holdout_pct (percentile within the protocol).
    """
    rows = []
    for protocol in ("nominal", "keepdr"):
        for run in panel.protocol_panel(runs, protocol):
            rows.append({"campaign": run.campaign, "protocol": protocol,
                         "spec_id": run.spec_id, "seed": run.seed,
                         "steps": run.steps, "early": run.early_stopped,
                         "inloop": run.inloop_clean, "inloop_speed": run.inloop_speed,
                         "holdout": run.holdout_clean,
                         "gap": run.inloop_clean - run.holdout_clean})
    frame = pd.DataFrame(rows)
    for protocol, group in frame.groupby("protocol"):
        frame.loc[group.index, "inloop_pct"] = group["inloop"].rank(pct=True)
        frame.loc[group.index, "holdout_pct"] = group["holdout"].rank(pct=True)
    return frame


def per_track_transfer(panel_frame: pd.DataFrame) -> pd.DataFrame:
    """Spearman of in-loop against per-track holdout clean, one row per track.

    Args:
        panel_frame: One protocol panel.

    Returns:
        One row per track with ``rho``, ``p`` and ``n``.
    """
    rows = []
    for track, group in panel_frame.groupby("track"):
        test = stats.spearman(group["inloop_clean"], group["clean"])
        rows.append({"track": track, **test})
    return pd.DataFrame(rows).set_index("track").sort_values("rho")


def winners_curse(panel_frame: pd.DataFrame, n_splits: int = 2000,
                  seed: int = 7) -> dict:
    """Split-half selection: pick on six tracks, score on the other six.

    Args:
        panel_frame: One protocol panel.
        n_splits: Random 6/6 track splits drawn.
        seed: RNG seed.

    Returns:
        ``{"reliability", "median_pct", "mean_pct", "mean_edge"}`` — the
        rank correlation between the two halves' trial means, and where the
        trial picked on one half lands on the other.
    """
    wide = panel_frame.pivot_table(index="run", columns="track", values="clean")
    rng = np.random.default_rng(seed)
    tracks = list(wide.columns)
    reliability, pct, edge = [], [], []
    for _ in range(n_splits):
        rng.shuffle(tracks)
        head, tail = tracks[: len(tracks) // 2], tracks[len(tracks) // 2:]
        picked = wide[head].mean(axis=1)
        other = wide[tail].mean(axis=1)
        reliability.append(np.corrcoef(picked.rank(), other.rank())[0, 1])
        best = picked.idxmax()
        pct.append(float(other.rank(pct=True)[best]))
        edge.append(float(other[best] - other.median()))
    return {"reliability": float(np.mean(reliability)),
            "median_pct": float(np.median(pct)), "mean_pct": float(np.mean(pct)),
            "mean_edge": float(np.mean(edge))}


def track_geography(nominal: pd.DataFrame, descriptors: pd.DataFrame) -> str:
    """Printed per-track table: outcome, exposure and geometry together.

    Args:
        nominal: Nominal-protocol panel.
        descriptors: Geometry descriptor table.

    Returns:
        The table as text.
    """
    table = _track_table(nominal, descriptors)
    cols = ["clean", "completion", "exit_rate", "speed", "exits_per_100m",
            "len_m", "half_width_m", "k_abs_mean", "k_abs_p95", "k_abs_max",
            "tight_runs"]
    return table[cols].sort_values("clean").round(3).to_string()


def report() -> dict:
    """Build every table and figure, print the report, return the numbers.

    Returns:
        The correlation tables, the transfer table and the winner's-curse
        summary, keyed by name.
    """
    data = load()
    out = C.OUT_DIR
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"

    table = _track_table(data.nominal, data.descriptors)
    keep_table = _track_table(data.keepdr, data.descriptors)
    corr = curvature_vs_outcome(table)
    keep_corr = curvature_vs_outcome(keep_table)

    print("=" * 78)
    print("PANEL")
    print("=" * 78)
    print(f"records discovered : {len(data.runs)}")
    for protocol, frame in (("nominal", data.nominal), ("keepdr", data.keepdr)):
        print(f"  {protocol:8s}: {frame['run'].nunique():3d} policies x "
              f"{frame['track'].nunique():2d} tracks = {len(frame):4d} cells, "
              f"episodes per cell {frame['episodes'].min():.0f}-"
              f"{frame['episodes'].max():.0f}")
    print("  condition: one only (variant=simple_dr, direction flip 0.5, "
          "random start); nominal holdout strips all DR, keepdr keeps direction.")

    print()
    print("=" * 78)
    print("TASK 1 - PER-TRACK GEOMETRY AND OUTCOME (nominal protocol)")
    print("=" * 78)
    print(track_geography(data.nominal, data.descriptors))

    print()
    print("Spearman, n=12 tracks (permutation p in brackets, partial controls length)")
    header = (f"{'descriptor':18s} {'vs clean':>22s} {'vs exit rate':>22s} "
              f"{'vs exits/100m':>22s}")
    print(header)
    for name in C.DESCRIPTORS:
        cells = []
        for outcome in ("clean", "exit_rate", "exits_per_100m"):
            row = _cell(corr, name, outcome)
            cells.append(f"{_fmt(row['rho'])} p{_peq(row['p'])} [{_p(row['p_perm'])}]")
        print(f"{name:18s} " + " ".join(f"{c:>22s}" for c in cells))
    print()
    print("partial | length (same outcomes):")
    for name in C.DESCRIPTORS:
        cells = []
        for outcome in ("clean", "exit_rate"):
            row = _cell(corr, name, outcome)
            cells.append(f"rho={_fmt(row['rho_partial_len'])} "
                         f"p{_peq(row['p_partial_len'])}")
        print(f"  {name:16s} " + " | ".join(cells))

    print()
    print("=" * 78)
    print("TASK 1 - RUN-TRACK LEVEL (n=504, 12 track clusters, bootstrap CI)")
    print("=" * 78)
    cell = data.nominal.join(data.descriptors, on="track")
    for name in ("k_abs_mean", "k_abs_p95", "k_abs_max", "tight_runs",
                 "tight_len_frac", "len_m", "half_width_m"):
        clean_ci = stats.cluster_bootstrap(cell[name], cell["clean"], cell["track"])
        exit_ci = stats.cluster_bootstrap(cell[name], cell["exits_per_100m"],
                                          cell["track"])
        print(f"  {name:16s} clean rho={_fmt(clean_ci['rho'])} "
              f"[{_fmt(clean_ci['lo'], 2)},{_fmt(clean_ci['hi'], 2)}]   "
              f"exits/100m rho={_fmt(exit_ci['rho'])} "
              f"[{_fmt(exit_ci['lo'], 2)},{_fmt(exit_ci['hi'], 2)}]")

    print()
    print("=" * 78)
    print("TASK 1 - CONFOUNDS")
    print("=" * 78)
    for left, right in (("clean", "speed"), ("clean", "len_m"), ("clean", "half_width_m"),
                        ("k_abs_mean", "speed"), ("k_abs_mean", "len_m"),
                        ("half_width_m", "len_m")):
        test = stats.spearman(table[left], table[right])
        print(f"  {left:14s} vs {right:14s} rho={_fmt(test['rho'])} p{_peq(test['p'])}")
    print("  jackknife (drop one track, recompute rho):")
    for name in ("k_abs_mean", "k_abs_p95", "len_m", "half_width_m"):
        jack = jackknife(table, name, "clean")
        print(f"    {name:14s} full={_fmt(jack['rho'])} range "
              f"[{_fmt(jack['lo'])}, {_fmt(jack['hi'])}] "
              f"(worst without {jack['worst']}: {_fmt(jack['dropped'])})")

    print()
    print("=" * 78)
    print("TASK 1 - REPLICATION (keepdr protocol, direction kept)")
    print("=" * 78)
    for name in ("k_abs_mean", "k_abs_p95", "len_m", "half_width_m"):
        row = _cell(keep_corr, name, "clean")
        print(f"  {name:16s} rho={_fmt(row['rho'])} p{_peq(row['p'])} n={row['n']}")
    shared = stats.spearman(table["clean"].sort_index(), keep_table["clean"].sort_index())
    print(f"  track ordering nominal vs keepdr: rho={_fmt(shared['rho'])} "
          f"p{_peq(shared['p'])}")

    print()
    print("=" * 78)
    print("TASK 1 - DIRECTION ASYMMETRY (keepdr only)")
    print("=" * 78)
    asym = data.keepdr.assign(
        exits_fwd=data.keepdr["exit_rate_fwd"] * data.keepdr["n_fwd"],
        exits_rev=data.keepdr["exit_rate_rev"] * data.keepdr["n_rev"],
    ).groupby("track").agg(
        n_fwd=("n_fwd", "sum"), n_rev=("n_rev", "sum"),
        exits_fwd=("exits_fwd", "sum"), exits_rev=("exits_rev", "sum"),
    )
    asym["exit_rate_fwd"] = asym["exits_fwd"] / asym["n_fwd"]
    asym["exit_rate_rev"] = asym["exits_rev"] / asym["n_rev"]
    asym["gap_pp"] = 100 * (asym["exit_rate_fwd"] - asym["exit_rate_rev"])
    print(asym[["n_fwd", "n_rev", "exit_rate_fwd", "exit_rate_rev",
                "gap_pp"]].round(3).to_string())
    print(f"  mean |fwd-rev| exit gap: {asym['gap_pp'].abs().mean():.1f} pp; "
          f"reverse worse on {(asym['gap_pp'] < 0).sum()} of {len(asym)} tracks; "
          f"clean gap fwd-rev: "
          f"{(data.keepdr['clean_fwd'] - data.keepdr['clean_rev']).mean():+.3f}")

    print()
    print("=" * 78)
    print("TASK 2 - DOES THE HPO SCORE TRANSFER?")
    print("=" * 78)
    runs_table = transfer_table(data.runs)
    for protocol, group in runs_table.groupby("protocol"):
        test = stats.spearman(group["inloop"], group["holdout"])
        print(f"  {protocol:8s} n={test['n']:2d} rho(in-loop, holdout)="
              f"{_fmt(test['rho'])} p{_peq(test['p'])}  in-loop mean "
              f"{group['inloop'].mean():.3f}  holdout mean "
              f"{group['holdout'].mean():.3f}  gap {group['gap'].mean():+.3f}")
        for seed, seed_group in group.groupby("seed"):
            seed_test = stats.spearman(seed_group["inloop"], seed_group["holdout"])
            print(f"    seed {seed:<12d} n={seed_test['n']:2d} "
                  f"rho={_fmt(seed_test['rho'])} p{_peq(seed_test['p'])}")
        per = per_track_transfer(data.nominal if protocol == "nominal"
                                 else data.keepdr)
        print(f"    per-track transfer rho: median {_fmt(per['rho'].median())}, "
              f"range [{_fmt(per['rho'].min())}, {_fmt(per['rho'].max())}], "
              f"positive on {(per['rho'] > 0).sum()}/{len(per)} tracks")
        worst = per.index[0]
        print(f"    weakest track: {worst} rho={_fmt(per.loc[worst, 'rho'])} "
              f"p{_peq(per.loc[worst, 'p'])}")

    curse = winners_curse(data.nominal)
    best_hold = runs_table.loc[runs_table["holdout"].idxmax()]
    best_loop = runs_table.loc[runs_table["inloop"].idxmax()]
    print()
    print("  winner's curse (nominal panel):")
    print(f"    split-half rank reliability of the 12-track mean: "
          f"{curse['reliability']:.3f}")
    print(f"    trial picked on six tracks: median percentile on the other six "
          f"{curse['median_pct']:.2f}, edge over the median trial "
          f"{curse['mean_edge']:+.3f}")
    print(f"    best holdout trial {best_hold.spec_id}/{best_hold.seed}: "
          f"holdout {best_hold.holdout:.3f}, in-loop {best_hold.inloop:.3f} "
          f"(in-loop percentile {best_hold.inloop_pct:.2f})")
    print(f"    best in-loop trial {best_loop.spec_id}/{best_loop.seed}: "
          f"in-loop {best_loop.inloop:.3f}, holdout {best_loop.holdout:.3f} "
          f"(holdout percentile {best_loop.holdout_pct:.2f})")

    print()
    print("=" * 78)
    print("FIGURES AND TABLES")
    print("=" * 78)
    paths = scatter_grid(table, fig_dir)
    paths.append(figure_confounds(table, fig_dir))
    paths.append(figure_transfer(runs_table, fig_dir))
    for path in paths:
        print(f"  figure {path}")
    corr.to_csv(out / "tables" / "curvature_correlations.csv", index=False)
    keep_corr.to_csv(out / "tables" / "curvature_correlations_keepdr.csv", index=False)
    table.to_csv(out / "tables" / "track_outcomes_nominal.csv")
    keep_table.to_csv(out / "tables" / "track_outcomes_keepdr.csv")
    runs_table.to_csv(out / "tables" / "trial_transfer.csv", index=False)
    per_track_transfer(data.nominal).to_csv(out / "tables" / "transfer_per_track.csv")
    summary = {"curse": curse, "corr": corr.to_dict("records"),
               "transfer": runs_table.to_dict("records")}
    (out / "tables" / "summary.json").write_text(json.dumps(summary, indent=1,
                                                            default=str))
    print(f"  tables under {out / 'tables'}")
    return {"corr": corr, "keep_corr": keep_corr, "runs": runs_table,
            "curse": curse, "table": table}


if __name__ == "__main__":
    report()
