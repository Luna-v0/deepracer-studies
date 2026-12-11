# reward_speed_hpo — the trapezoid speed-band reward

A 20-trial HPO on **one fold** over the constants of the owner's final reward
design, `speed_band`, held against the campaign baseline on the same fold.

## Question

The feature policy fails as a bang-bang full-throttle driver: the campaign's
per-step reward rises monotonically with speed, so the optimum sits at full
throttle. The demonstrated fix so far was an evaluation-side speed cap. This
study searches **the shape of the reward itself** instead: does a flat-top speed
band — plus corner-entry grip, a per-clean-lap bonus and a terminal off-track
charge — hold the failing tracks while the easy ones stay clean?

## The reward (`deepracer_genesis.envs.rewards.speed_band`)

```
r_t =  w_prog  * min(ds / (v_ref*dt), 1)                 # per-metre progress, capped
     + w_band  * r_speed(v)                              # trapezoid band
     + w_centre* exp(-(e_y / half_width)^2)              # track-relative centring
     - w_grip  * max(0, v^2 * |kappa| / a_max - 1)       # corner-entry grip excess
     - w_rate  * |a_t - a_{t-1}|                         # smoothness
     + w_lap   * 1[lap completed clean]                  # per clean lap
     - w_off   * 1[off-track]                            # terminal

r_speed(v) = band_floor * min(v/v_lo, 1)                          v < v_lo
           = 1.0                                                  v_lo <= v <= v_hi
           = band_floor + (1-band_floor)*(v_cap-v)/(v_cap-v_hi)   v_hi < v <= v_cap
           = 0.0                                                  v > v_cap
```

It is a **verbatim** reward: it returns the (N,) step reward itself, every
weight and edge comes from `reward_params` (so it is searched through
`reward_params`, not `reward_scales`), and the spec sets `crash_penalty=0` so an
off-track exit is charged once (`w_off`) instead of twice.

## Design

| item | value |
|---|---|
| condition | `simple_dr` — per-episode 50/50 CW/CCW flip (`direction`), random start, every other DR axis nominal |
| fold | fold 0 of the canonical five-fold split (`seed=0`, `n_splits=5`): 47 training tracks, **12 validation tracks** |
| seeds | 2 — `503057950`, `2015481703`, the campaign's first two derived seeds (`default_rng(1802)`) |
| trials | 20, split 5 per worker over 4 independent workers (separate root, separate Optuna study) |
| objective | `clean_completion_rate.v1` — mean clean completion over the 12 validation tracks, averaged over the 2 seeds |
| envs / steps | 1024 / 15M, eval every 1.5M |
| early stop | `clean_completion_rate`, patience 3, min 3M steps, `min_delta=0` |
| charts | off (output only; the campaign measured it as pure overhead) |
| eval condition | `keep_dr=('direction',)` — the holdout keeps the study's own direction flip |
| MLP | 256 × 2 ReLU, fixed |
| PPO | the campaign's best trial, frozen: `lr=2.49e-4`, `entropy=4.61e-3`, `epochs=6`, `minibatches=8`, `clip=0.217`, `horizon_s=5.61`, `lam_horizon_s=0.31` |

Cells: 20 trials × 1 fold × 2 seeds = **40**.

### Searched axes (all `reward_params`)

| axis | low | high |
|---|---|---|
| `w_band` | 0.25 | 2.0 |
| `w_grip` | 0.5 | 3.0 |
| `w_off` | 5.0 | 20.0 |
| `w_lap` | 5.0 | 20.0 |
| `w_centre` | 0.1 | 0.6 |
| `w_prog` | 0.5 | 2.0 |
| `v_lo` | 1.2 | 1.8 |
| `v_hi` | 2.2 | 2.8 |
| `v_cap` | 2.8 | 3.5 |

Fixed on purpose: `w_rate=0.05`, `a_max=9.81`, `v_ref=2.0`, `band_floor=0.3`.

The ranges keep `v_lo < v_hi` by construction; `v_hi` and `v_cap` can meet at
2.8, which the preset rejects, so the objective projects that boundary sample
onto `v_cap = v_hi + 0.1` and records the effective parameters in the trial's
`reward_params` attribute and in `results.jsonl`.

### Seeded points (one per worker, evaluated before TPE)

| id | worker | config | what it isolates |
|---|---|---|---|
| A | 0 | the owner's defaults | the design as specified |
| B | 1 | narrow band 1.6–2.2, `v_cap=2.8`, `w_band=1.0`, `w_grip=2.0` | a demanding plateau with a hard top |
| C | 2 | wide band 1.2–2.8, `v_cap=3.5`, `w_band=0.25`, `w_grip=0.5` | a permissive envelope |
| D | 3 | `w_lap=w_off=20`, `w_centre=0.6`, `w_prog=2.0` | lap/cleanliness dominance |

Each worker's TPE sampler then runs its remaining draws (`n_startup_trials=3`,
distinct sampler seeds). Independent chains were chosen over one shared study on
purpose: four processes racing on one sqlite store serialize their writes, and
the owner's launch rule for this study is one process, one root, one study.

## Reproduce

```sh
# from the studies repo root, in the studies venv (.venv) with PYTHONPATH cleared
env -u PYTHONPATH MPLBACKEND=Agg .venv/bin/python experiments/reward_speed_hpo/run_hpo.py check
env -u PYTHONPATH MPLBACKEND=Agg .venv/bin/python experiments/reward_speed_hpo/hpo.py smoke
sh experiments/reward_speed_hpo/launch_workers.sh 4 5
env -u PYTHONPATH .venv/bin/python experiments/reward_speed_hpo/collect.py
env -u PYTHONPATH .venv/bin/python experiments/reward_speed_hpo/report.py
```

On a rented host, measure first and let the probe decide the worker count:

```sh
python experiments/reward_speed_hpo/bench.py 200000 1024
RSH_ROOT=/content/runs/reward_speed_hpo sh experiments/reward_speed_hpo/launch_workers.sh 4 5
```

## Files

| file | role |
|---|---|
| `constants.py` | fold, seeds, budget, frozen PPO/MLP, the searched space and the controls — the only place a number is set |
| `hpo.py` | spec builder, cell runner, `SingleFoldHPO` (one study per worker), `check`/`smoke`/`worker` modes |
| `run_hpo.py` | thin entry point |
| `bench.py` | one timed cell: this host's real `steps/s` for the study's own pipeline |
| `collect.py` | merges every worker's per-cell `results.jsonl` and writes `study_summary.json` |
| `report.py` | per-trial table, per-track table against the campaign baseline, boundary diagnosis, band-width regime; writes `report.md`, `trials.csv`, `per_track.csv` |
| `launch_workers.sh` | starts N workers, one root and one study each |
| `runs/reward_speed_hpo/w{0..3}/` | `study.db`, `trials.jsonl`, `results.jsonl`, run dirs per worker (dashboard-readable) |

## Caveat

The winner is selected on the same 12 tracks it is reported on, so both the
ranking and the per-track numbers are optimistic: the search picked the trial
that happened to be best on this fold, and with two seeds per trial the difference
between neighbouring trials is inside the seed spread. The reserved **printed
tracks** (`reinvent_base`, `Oval_track`, `di_track`) are never trained or
validated on and are the honest final check. Treat the result as a direction
(which axes move, and whether the optimum sits on a bound), not as a score.
