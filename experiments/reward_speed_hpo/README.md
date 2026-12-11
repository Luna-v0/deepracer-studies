# reward_speed_hpo — reward weights and the speed envelope

A 20-trial HPO on **one fold** over the axes that decide *how fast the car chooses
to drive*, not over the architecture. The finding it tests: the feature policy is
a bang-bang full-throttle driver because the per-step reward rises monotonically
with speed, so the demonstrated fix — capping the top speed at 2.44 m/s — has to
be bought with a reward that is willing to trade time for staying on the track.

## Question

In all 20 trials of the `arch_comparison` feature campaign, the progress weight
(5–20) exceeded the speed-error weight (0.1–2.0), so the reward's maximum sat at
full throttle and no amount of PPO tuning could produce a driver that lifts. The
same checkpoints reach 0.985 clean on Canada when the top speed is capped at
2.44 m/s (`throttle_scale=0.60`) and the easy tracks stay at 1.000, i.e. the
failure is a reward/envelope problem, not a capacity problem.

This study searches that dimension directly: **do the reward weights, the target
speed and a spec-level speed cap hold Canada and the other failing tracks without
sacrificing the easy ones?**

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

### Searched axes

| axis | spec field | low | high | scale |
|---|---|---|---|---|
| `reward_scale.progress` | `env.reward_scales.progress` | 0.5 | 20.0 | log |
| `reward_scale.speed` | `env.reward_scales.speed` | 0.5 | 40.0 | log |
| `reward_scale.centered` | `env.reward_scales.centered` | 0.2 | 3.0 | linear |
| `reward_scale.heading` | `env.reward_scales.heading` | 0.05 | 2.0 | log |
| `reward_scale.action_rate` | `env.reward_scales.action_rate` | 0.01 | 0.5 | log |
| `reward_scale.off_track` | `env.reward_scales.off_track` | 0.5 | 8.0 | linear |
| `target_speed` | `env.reward_params.target_speed` | 1.4 | 3.0 | linear |
| `speed_cap` | `env.max_speed` | 2.2 | 4.0 | linear |

Three notes on the ranges:

- **The ratio has to be able to cross 1.** The reward fn is `speed_target`: the
  speed term is `-|v - target|·dt`, so the per-step reward still grows with speed
  at `v < target` (the progress term gains `w_p·v·dt`). A target-speed equilibrium
  exists only while `w_speed > w_progress`. The campaign searched 5–20 against
  0.1–2.0, a ratio that never exceeded 0.4 — the search could not express the
  mechanism it needed. Here `speed` runs to 40 and `progress` down to 0.5, so the
  ratio spans ~0.025–80.
- **`speed_cap` is a spec constant, not a DR draw.** It is `EnvSpec.max_speed`,
  which the env's linear action map reads as the top of `[0.1, cap]` m/s. No
  catalogue knob targets it and nothing resamples it per episode. The 4.0 top is
  the physics default and is recorded as `None`, so control A reproduces the
  campaign's spec hash exactly. The 2.2 m/s floor is physical, not a guess: the
  60 m tracks cannot complete a lap inside the 30 s episode below ~2.0 m/s
  average, so a lower cap would score a timeout, not a policy.
- **`throttle_scale=0.60` was the diagnostic, not the training knob.** It caps
  the same 2.44 m/s but through the stock quadratic throttle law, which also
  compresses the low end of the command range; `max_speed` lowers the ceiling
  while leaving the map linear, which is the cleaner thing to *train* against.

### Seeded controls (one per worker, evaluated before TPE)

| id | worker | config | what it isolates |
|---|---|---|---|
| A | 0 | campaign-best weights, target 1.6, no cap | the campaign itself, retrained here |
| B | 1 | A + `speed_cap=2.44` only | does the cap alone fix the failing tracks? |
| C | 2 | `progress=3, speed=12, target=2.2, cap=2.44` | cap + a reward that prefers the target |
| D | 3 | `progress=2, speed=20, target=1.8`, no cap | the same reward idea with no authority cap |

Each worker's TPE sampler then runs four draws (`n_startup_trials=3`, distinct
sampler seeds). Independent chains were chosen over one shared study on purpose:
four processes racing on one sqlite store serialize their writes, and the owner's
launch rule for this study is one process, one root, one study.

## Reproduce

```sh
# from the studies repo root, in the studies venv (.venv) with PYTHONPATH cleared
env -u PYTHONPATH MPLBACKEND=Agg .venv/bin/python experiments/reward_speed_hpo/run_hpo.py check
env -u PYTHONPATH MPLBACKEND=Agg .venv/bin/python experiments/reward_speed_hpo/run_hpo.py smoke
for w in 0 1 2 3; do
  env -u PYTHONPATH MPLBACKEND=Agg .venv/bin/python \
    experiments/reward_speed_hpo/run_hpo.py worker "$w" 5 > runs/reward_speed_hpo/w$w.log 2>&1 &
done
env -u PYTHONPATH .venv/bin/python experiments/reward_speed_hpo/report.py
```

On a rented host, bootstrap the library first:
`sh scripts/host_bootstrap.sh --python 3.12 --extras hpo` (creates `.host-venv`,
sets `MPLBACKEND=Agg`), then use `.host-venv/bin/python` for the commands above.

## Files

| file | role |
|---|---|
| `constants.py` | fold, seeds, budget, frozen PPO/MLP, the searched space and the controls — the only place a number is set |
| `hpo.py` | spec builder, cell runner, `SingleFoldHPO` (one study per worker), `check`/`smoke`/`worker` modes |
| `run_hpo.py` | thin entry point |
| `report.py` | per-trial table, per-track table against the campaign baseline, boundary diagnosis, ratio regime; writes `report.md`, `trials.csv`, `per_track.csv` |
| `runs/reward_speed_hpo/w{0..3}/` | `study.db`, `trials.jsonl`, run dirs per worker (dashboard-readable) |

## Caveat

The winner is selected on the same 12 tracks it is reported on, so both the
ranking and the per-track numbers are optimistic: the search picked the trial
that happened to be best on this fold, and with two seeds per trial the difference
between neighbouring trials is inside the seed spread. The reserved **printed
tracks** (`reinvent_base`, `Oval_track`, `di_track`) are never trained or
validated on and are the honest final check. Treat the result as a direction
(which axes move, and whether the optimum sits on a bound), not as a score.
