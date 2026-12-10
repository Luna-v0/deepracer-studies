# Architecture comparison under a simple randomised condition

Four pipelines, one randomised condition, one protocol. The observation encoder
is the architectural variable; the distillation pipeline reuses the e2e student
trunk and changes only how it is trained. Everything else — the condition, the
folds, the seeds, the reward preset, the budget and the HPO budget — is shared
through `constants.py`, so the comparison answers one question: **which
architecture learns the most from the same simple DR?**

| pipeline | notebook | observation | fixed architecture | trainable parameters |
|---|---|---|---|---|
| feature | `feature.ipynb` | state vector, 28 channels | MLP 28→256→256→2 (actor), 28→256→256→1 (critic), ReLU | 73,732 actor + 73,473 critic |
| e2e | `e2e.ipynb` | camera 160×120, 4 stacked frames | CNN 16/32/64, kernels 8/4/3, strides 4/2/1 (39,024) + MLP 11,264→256→256→2 (actor) / 11,292→256→256→1 (critic) | 2,989,172 actor + 2,996,081 critic (CNN shared) |
| perception | `perception.ipynb` | camera → frozen PerceptionCNN → 29-channel state | PerceptionCNN 32/64/64/64, kernels 5/3/3/3, strides 2/2/2/2, head 128 (496,231, frozen) + MLP 29→256→256→2 / 1 | 73,988 actor + 73,729 critic (147,717 trainable; the encoder is frozen) |
| distill | `distill.ipynb` | camera 160×120, 4 stacked frames | student = e2e actor: CNN 16/32/64 + MLP 256×2, trained by DAgger | 2,989,172 student (teacher external) |

Counts include the Gaussian std parameter (2) in actors. The CNN is shared
between actor and critic in the camera policies (`share_cnn_encoders=True`), so
the e2e row's unique trainable total is 5,946,229, not the sum of the two
networks. The perception encoder is frozen; only its 29-channel estimate and
the onboard features reach the MLP.

The decision head (256×2 ReLU) is identical in every pipeline, so the
comparison isolates the observation encoder: none (feature), a learned camera
trunk (e2e), a frozen perception trunk (perception), or the e2e trunk trained
by imitation instead of PPO (distill).

## The shared randomised condition: `simple_dr`

| axis | spec field | value | note |
|---|---|---|---|
| direction | `env.random_direction` | `0.5` | catalogue `direction` knob at its wide value: a 50/50 CW/CCW flip per episode |
| random start | `env.random_start` | `True` | default spawn: random waypoint plus lateral/yaw jitter per episode |
| latency, jitter, drop | `action_dr.*` | off | nominal |
| action noise, steering asymmetry | `action_dr.*` | off | nominal |
| friction, mass, COM, gains, track width | `obs_dr.physics.*` | off | no physics DR stage |
| image, camera geometry, background | `obs_dr.image_aug`, `camera_jitter`, `appearance` | off | no camera DR stage |

The condition is built in every notebook from the library catalogue:

```python
DR_ARM = replace(arm_for(BY_NAME["direction"]), name="simple_dr")
```

so `env.random_direction` is the catalogue's own wide value (`0.5`), not a
hand-typed duplicate. `env.random_start=True` is passed explicitly to every
environment stage so the spec records it.

Recorded in each spec: `env.random_direction`, `env.random_start`, an empty
`obs_dr` block and a default `action_dr` block. `active_knobs(spec)` returns
exactly `["direction"]` for all four pipelines; the notebook table displays
this from the built spec.

Evaluation is condition-aware: every `Evaluation(...)` stage passes
`keep_dr=(C.DR_KNOB,)`, so the holdout keeps the `direction` knob active (the
same 50/50 CW/CCW flip the arm trains under) while `strip_dr` clears every other
DR slice. `random_start` is spawn policy, not DR, so holdout episodes still
spawn at a random waypoint. This is identical for every pipeline, and each run
records the resolved holdout in `eval_record.json` (`eval_conditions.holdout`).

## What is held constant

- **Folds.** Pool = the curated originals minus the three printed car tracks
  (59 tracks). `build_folds(pool, 5, seed=0)` uses sklearn `KFold` with a
  seeded shuffle; fold sizes are `[12, 12, 12, 12, 11]` and every pipeline uses
  the exact same tuples. Each track is validated exactly once.
- **Test tracks.** `reinvent_base`, `Oval_track`, `di_track` are never in the
  pool or a fold: they are reserved out of the CV split and are not read by
  this study.
- **Seeds.** Five training seeds derived once from
  `np.random.default_rng(1802)`: `503057950, 2015481703, 1717718458,
  1007241542, 1468631855`. Folds split tracks; seeds split training runs.
- **Budget.** 15,000,000 env steps per cell, eval every 1,500,000, plateau
  stop on `clean_completion_rate` (patience 3, floor 3M steps). The same
  numbers feed `run_rsl` and `run_distill`.
- **Search budget.** 20 Optuna trials per study, all 5 folds per trial and all
  5 seeds per fold (`OPTUNA_TRIAL_SEEDS` is `SEEDS`), so one condition is
  20 × 5 × 5 = 500 training cells at the full 15M-step ceiling. The study's
  best trial is the model: `best_value` is already the fold/seed mean, with no
  separate winner stage. Four pipelines mean 2,000 cells. `ARCH_HPO_TRIALS`
  overrides the trial count for a smoke run.
- **Environment.** 128 envs, 0.07 s control period, 160×120 camera, FOV 52°,
  tilt 12.3°, 4-frame stack, 10 look-ahead waypoints, speed target 1.6 m/s.
- **Reward.** The same `speed_target` preset (8 terms) in all pipelines; the
  searched reward weights are the same axes.
- **Objective.** `clean_completion_rate.v1`, recorded in every spec and refused
  as an HPO axis.

## Compute split: local vs rented G4

The protocol spans two hosts. The split is fixed by the measured memory limits
below and is recorded here so the result reads as an architecture comparison,
not a hardware one:

| workload | host | why |
|---|---|---|
| feature PPO | local | state-vector MLP; no camera frames in the rollout buffer |
| perception PPO | local | frozen PerceptionCNN encoder feeding a 29-channel MLP |
| perception data collection | local | 1024 envs, measured 32.7k env-steps/s at 6.1 GiB VRAM |
| e2e PPO | rented G4 | camera trunk with a 4-frame stack is GPU-bound |
| distill (DAgger) | rented G4 | same camera student as e2e, trained by imitation |

The measured limits behind the split:

- Perception data collection runs locally at **1024 envs**: **32.7k
  env-steps/s** and **6.1 GiB VRAM**.
- Local PPO at `frame_stack=4` tops out around **200 envs**: the rollout
  buffer needs **~21 GiB per camera copy**, so the camera policies (e2e and
  distill) are trained on a rented G4 instead.

`feature` and `perception` stay local because their policies consume state
vectors, not stacked camera frames; `e2e` and `distill` share the camera trunk
and therefore the same rollout-buffer cost.

## HPO space

Searched in `feature`, `e2e` and `perception` (13 axes, `constants.HPO_SPACE`):

| group | axes |
|---|---|
| PPO | `lr`, `entropy_coef`, `epochs`, `minibatches`, `clip`, `horizon_s` (gamma in seconds), `lam_horizon_s` (GAE in seconds) |
| reward | `reward_scale.progress`, `speed`, `centered`, `heading`, `action_rate`, `off_track` |

`horizon_s` and `lam_horizon_s` are the ADR 0005 form of gamma/lambda: the
discount is searched independently of the 0.07 s decision period. The searched
reward weights are also entries in `base_hp`, so the library's baseline enqueue
(the study's trial 0) is exactly the frozen preset rather than a sampled
reward vector.

Never searched, by construction:

- **Architecture** — `mlp_width`, `mlp_depth`, `mlp_activation`, the CNN
  trunk, the perception encoder. Fixed in `constants.py` and recorded in the
  spec.
- **DR** — `direction`, `random_start`, latency, action noise, friction, mass,
  track width, image/camera/background.
- **Budget and objective** — `steps`, `eval_every`, the objective version.

The distillation pipeline searches its own four runner-consumed axes
(`constants.DISTILL_HPO_SPACE`): `lr`, `epochs`, `init_std`,
`gradient_length`. PPO-only axes never reach `distill_train_cfg` and reward
weights are unused by DAgger, so putting them in the distill space would be
silent no-ops. The trial count, folds, seeds and budget are identical to the
other three pipelines; only the axis list follows the algorithm.

## Decision metric

- **Primary:** the study's `best_value` — the mean clean-lap completion rate
  over the five shared folds and the five seeds, at the best sampled config.
  Every track is validated exactly once, so no track is double-counted.
- **Secondary:** the per-fold spread of that best trial (Optuna's reported
  fold means) and the steps actually trained (early stop may fire before 15M).
- The best trial is the model: its config is frozen as-is and its fold/seed
  mean is the comparison number. No further training pass is run.

Compare pipelines on the primary metric at equal budget. A higher primary with
a wider fold/seed spread is a selection-variance warning, not a win.

## Running

From this folder, open each notebook with the studies virtualenv's kernel and
run all cells; the last cell is the launch and is intentionally the only cell
that trains.

- `feature`, `e2e`: self-contained apart from the studies environment.
- `perception`: needs a trained PerceptionCNN checkpoint at
  `runs/cnn/perception_jittered.pt` (override with `ARCH_PERCEPTION_CKPT`).
  The checkpoint must read 12 channels (4 stacked frames) and, if it records a
  frame interval, that interval must be 0.07 s. Building and planning the spec
  works without the file; training does not.
- `distill`: needs a feature-policy PPO teacher (default:
  `runs/safe_recipe_20261111/ckpt/stage1/safe_wide_s4/model_008978432.pt`,
  override with `ARCH_TEACHER_CKPT`). The teacher's state width must match the
  28-channel feature vector. Building and planning works without the file.

Run roots are `runs/arch_comparison/<pipeline>`; each study is
`<root>/study.db`, the ledger is `<root>/cv_ledger.jsonl`, and the dashboard
reads a root with
`python -m deepracer_genesis.dash.app --root runs/arch_comparison/<pipeline>`.

## Library notes

- `default_hyperspace("feature"/"e2e")` includes the MLP architecture axes and
  no reward/clip/horizon axes, so it cannot express "fixed architecture, PPO +
  reward search". The notebooks declare explicit spaces instead; no library
  code was changed.
- `FrozenCNNToFeatureVector` is not supported by the rsl-rl backend. The
  decoupled-perception pipeline uses the supported `CNNPerceptionFeatures`
  route: a frozen supervised CNN estimates 7 of the 29 state channels.
- `strip_dr` does not clear `random_start` (see above); the holdout evaluator
  therefore keeps the default random spawn while dropping direction flips.
- `HPOSearch`'s baseline enqueue only covers axes present in `base_hp`; the
  searched reward weights are placed there deliberately so trial 0 is the
  frozen preset.
