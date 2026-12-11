"""Rank statistics the curvature and transfer tests need, with honest n.

Every test here is a rank test: with 12 tracks and a bounded rate as the
outcome, Spearman plus a permutation p-value is what the data support.
"""

import numpy as np
import pandas as pd
from scipy import stats

from experiments.arch_comparison.analysis import config as C


def spearman(x: np.ndarray, y: np.ndarray) -> dict:
    """Spearman rank correlation with its asymptotic two-sided p-value.

    Args:
        x: Predictor values.
        y: Outcome values.

    Returns:
        ``{"rho", "p", "n"}``; ``rho`` and ``p`` are NaN when a side is
        constant or shorter than three points.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"rho": float("nan"), "p": float("nan"), "n": int(len(x))}
    result = stats.spearmanr(x, y)
    return {"rho": float(result.statistic), "p": float(result.pvalue),
            "n": int(len(x))}


def permutation_p(x: np.ndarray, y: np.ndarray, n_draws: int = C.N_DRAWS,
                  seed: int = C.SEED) -> float:
    """Two-sided permutation p-value for a rank correlation.

    Args:
        x: Predictor values.
        y: Outcome values.
        n_draws: Permutations drawn.
        seed: RNG seed, so the reported p is reproducible.

    Returns:
        Share of permutations with ``|rho|`` at least the observed one.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    observed = abs(spearman(x, y)["rho"])
    if not np.isfinite(observed):
        return float("nan")
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    rx /= np.linalg.norm(rx)
    ry /= np.linalg.norm(ry)
    rng = np.random.default_rng(seed)
    draw = np.array([rng.permutation(ry) for _ in range(n_draws)])
    null = np.abs(draw @ rx)
    return float((np.sum(null >= observed - 1e-12) + 1) / (n_draws + 1))


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> dict:
    """Spearman correlation of x and y after removing a control z.

    Args:
        x: Predictor values.
        y: Outcome values.
        z: Control variable (e.g. track length).

    Returns:
        ``{"rho", "p", "n"}`` where ``rho`` is the Pearson correlation of the
        rank residuals and ``p`` comes from the t approximation with ``n-3``
        degrees of freedom.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    n = len(x)
    rz, rx, ry = (stats.rankdata(v) for v in (z, x, y))

    def residual(v: np.ndarray) -> np.ndarray:
        design = np.column_stack([np.ones_like(rz), rz])
        beta, *_ = np.linalg.lstsq(design, v, rcond=None)
        return v - design @ beta

    ex, ey = residual(rx), residual(ry)
    denom = np.sqrt((ex @ ex) * (ey @ ey))
    if denom <= 0 or n < 4:
        return {"rho": float("nan"), "p": float("nan"), "n": int(n)}
    rho = float(ex @ ey / denom)
    dof = n - 3
    with np.errstate(divide="ignore"):
        t = rho * np.sqrt(dof / max(1.0 - rho * rho, 1e-12))
    return {"rho": rho, "p": float(2 * stats.t.sf(abs(t), dof)), "n": int(n)}


def cluster_bootstrap(x: np.ndarray, y: np.ndarray, clusters: np.ndarray,
                     n_draws: int = C.BOOT_DRAWS, seed: int = C.SEED) -> dict:
    """Cluster bootstrap CI for a rank correlation.

    Args:
        x: Predictor values, one per row.
        y: Outcome values, one per row.
        clusters: Cluster label per row (e.g. the track name).
        n_draws: Resamples drawn.
        seed: RNG seed.

    Returns:
        ``{"rho", "lo", "hi"}`` — point estimate and the 2.5/97.5 percentiles
        of the resampled distribution.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    labels = np.asarray(clusters)
    unique = np.unique(labels)
    index = {name: np.flatnonzero(labels == name) for name in unique}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_draws):
        pick = rng.choice(unique, size=len(unique), replace=True)
        rows = np.concatenate([index[name] for name in pick])
        rho = spearman(x[rows], y[rows])["rho"]
        if np.isfinite(rho):
            draws.append(rho)
    point = spearman(x, y)["rho"]
    if not draws:
        return {"rho": point, "lo": float("nan"), "hi": float("nan")}
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"rho": point, "lo": float(lo), "hi": float(hi)}


def bootstrap_mean(values: np.ndarray, n_draws: int = C.BOOT_DRAWS,
                   seed: int = C.SEED) -> dict:
    """Mean with a percentile bootstrap CI.

    Args:
        values: Observations.
        n_draws: Resamples drawn.
        seed: RNG seed.

    Returns:
        ``{"mean", "lo", "hi", "n"}``.
    """
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(n_draws, len(values)), replace=True).mean(1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"mean": float(values.mean()), "lo": float(lo), "hi": float(hi),
            "n": int(len(values))}


def correlation_table(frame: pd.DataFrame, x_cols: list[str], y_cols: list[str],
                      control: str | None = None) -> pd.DataFrame:
    """Spearman table of every descriptor against every outcome.

    Args:
        frame: One row per unit (track, or run-track cell).
        x_cols: Descriptor columns.
        y_cols: Outcome columns.
        control: Optional column partialled out of both sides.

    Returns:
        One row per descriptor x outcome with ``rho``, ``p``, ``p_perm``,
        ``n`` and — when a control is given — ``rho_partial`` and
        ``p_partial``.
    """
    rows = []
    for x in x_cols:
        for y in y_cols:
            test = spearman(frame[x], frame[y])
            row = {"descriptor": x, "outcome": y, **test,
                   "p_perm": permutation_p(frame[x], frame[y])}
            if control is not None:
                row.update({f"{k}_partial": v for k, v in
                            partial_spearman(frame[x], frame[y],
                                             frame[control]).items()
                            if k != "n"})
                row["control"] = control
            rows.append(row)
    return pd.DataFrame(rows)
