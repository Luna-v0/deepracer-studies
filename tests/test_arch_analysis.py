"""Tests for the arch-comparison curvature and HPO-transfer analysis.

Covers the waypoint curvature definition, the circular run counter, the
per-track descriptor table, and the parquet->outcome aggregation against the
evaluator's own clean-lap rule.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from deepracer_genesis.datasets import ORIGINAL_TRACKS

from experiments.arch_comparison.analysis import geometry, panel


def _circle_route(radius: float, points: int = 360) -> np.ndarray:
    """A closed circular route of the given radius, six columns like a route."""
    angle = np.linspace(0.0, 2 * np.pi, points, endpoint=False)
    centre = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)
    normal = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    width = 0.1 * normal
    return np.hstack([centre, centre - width, centre + width]).astype(np.float32)


def test_route_curvature_of_a_circle_is_the_inverse_radius():
    radius = 2.0
    curvature, seg_len = geometry.route_curvature(_circle_route(radius))

    assert np.allclose(np.abs(curvature), 1.0 / radius, atol=1e-3)
    assert math.isclose(float(seg_len.sum()), 2 * math.pi * radius, rel_tol=1e-3)


def test_circular_runs_counts_a_wrapping_run_once():
    flags = np.array([True, True, False, False, False, False])
    assert geometry._circular_runs(flags) == 1
    assert geometry._circular_runs(np.zeros(6, dtype=bool)) == 0
    assert geometry._circular_runs(np.ones(6, dtype=bool)) == 1


def test_track_descriptors_are_consistent():
    name = "Aragon"
    assert name in ORIGINAL_TRACKS
    row = geometry.route_descriptors(name)

    assert row["len_m"] > 40.0
    assert 0.0 < row["k_abs_mean"] <= row["k_abs_p95"] <= row["k_abs_max"]
    assert row["r_min_m"] == pytest.approx(1.0 / row["k_abs_max"])
    assert row["tight_wps"] <= row["corner_wps"] <= row["wps"]
    assert row["tight_len_frac"] <= row["corner_len_frac"] <= 1.0


def _episode_rows(track: str, laps: list[float], halted: set[int]) -> list[dict]:
    """Four-step episodes whose cumulative progress is ``laps * track_len``."""
    rows = []
    step = 0
    for episode, laps_done in enumerate(laps):
        for k in range(4):
            last = k == 3
            exit_now = last and episode in halted
            rows.append(
                {
                    "step": step,
                    "env": 0,
                    "episode": episode,
                    "track": track,
                    "x": float(k),
                    "y": 0.0,
                    "speed": 2.0,
                    "progress_delta": laps_done * 10.0 / 4.0,
                    "progress_m": 0.0,
                    "track_len": 10.0,
                    "dt": 0.05,
                    "done": last,
                    "off_track": exit_now,
                    "term_reason": "off_track" if exit_now else "timeout",
                    "dir_sign": 1.0 if episode % 2 == 0 else -1.0,
                }
            )
            step += 1
    return rows


def test_track_outcomes_follow_the_evaluator_rule(tmp_path):
    path = tmp_path / "holdout_demo.parquet"
    rows = _episode_rows("demo", [1.0, 1.0, 0.5, 0.5], halted={1})
    pd.DataFrame(rows).to_parquet(path)

    out = panel.track_outcomes(path)

    assert out["episodes"] == 4
    assert out["completion"] == pytest.approx(0.5)   # two laps reached
    assert out["clean"] == pytest.approx(0.25)       # and only one without a halt
    assert out["exit_rate"] == pytest.approx(0.25)
    assert out["timeout_rate"] == pytest.approx(0.75)
    assert out["n_fwd"] + out["n_rev"] == out["episodes"]
    assert out["exits_per_100m"] == pytest.approx(100.0 * 1 / 30.0)
