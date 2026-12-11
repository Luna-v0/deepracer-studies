# Curvature and HPO-transfer analysis

Answers two questions over the finished `arch_comparison` feature runs:

1. **Does sharp curvature explain the per-track failures?** Waypoint geometry
   (`geometry.py`, the env's own signed `d(yaw)/ds`) is joined to per-track
   holdout outcomes recomputed from the telemetry parquets (`panel.py`), and
   every descriptor is ranked against clean completion, exit rate and exits per
   100 m (`stats.py`), with permutation p-values, a partial correlation
   controlling length, and a leave-one-track-out jackknife.
2. **Does the HPO score transfer from training to holdout?** For every trial,
   the in-loop clean completion (record `metrics`, pooled over the 47 training
   tracks, same final checkpoint) is ranked against the holdout mean of the 12
   unseen tracks — the quantity the study optimises — with a split-half
   winner's-curse check.

```
uv run python -m experiments.arch_comparison.analysis.report
```

Prints the whole report and writes, under `runs/arch_comparison/analysis/`:

- `figures/scatter_<descriptor>.png` — one scatter per geometry descriptor
- `figures/confounds.png` — length, mean speed and width against clean completion
- `figures/transfer_inloop_vs_holdout.png` — the trial-level transfer scatter
- `tables/*.csv` — the correlation tables, both protocol panels, the trial table

## What the data support

Two holdout protocols exist and both are reported: `nominal` (all DR stripped,
one direction) from the `feature` campaign, and `keepdr` (direction kept) from
the `feature_keepdr` campaign plus the rescore pass. Every number is one
condition — `simple_dr`, a 50/50 direction flip with random start — so nothing
here separates condition from architecture.

Clean completion is a 30 s-episode survival rate: an episode counts when it
completes a lap and never leaves the corridor before the cap. Tracks where the
car drives faster and further therefore *reduce* the metric, which is why
`exits per 100 m` is computed alongside it. The curvature tests are reported
against both, and the length/speed confound is stated rather than removed.
