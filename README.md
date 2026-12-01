# deepracer-studies

Experiment front suite over [deepracer-genesis](https://github.com/Luna-v0/deepracer-genesis).
This repo holds the studies themselves — the five domain-randomisation ablation
fronts, the pipeline scripts that drive them, and their tests. It contains no
simulator, environment, renderer or training-backend code: all of that lives in
genesis and is consumed as a dependency.

If you are looking for the simulator, that is the other repo. If you want to
reproduce a DR ablation on GPU, the entry points are below.

**Part of the DeepRacer stack** — the simulator, training loop and ONNX export
are documented at <https://luna-v0.github.io/deepracer-genesis/>, and the map of
the four repositories (genesis, these studies, the on-car node, the run
dashboard) is at <https://luna-v0.github.io/deepracer-genesis/ecosystem/>.

## Install

Needs `uv`, Python `>=3.10,<3.13`, and an NVIDIA GPU — every camera front renders
through Madrona or Nyx, and PPO runs on CUDA.

The default `[tool.uv.sources]` consumes `deepracer-genesis` as an **editable
sibling checkout**, so clone the two side by side:

```bash
git clone -b dev https://github.com/Luna-v0/deepracer-genesis   # next to this repo
git clone https://github.com/Luna-v0/deepracer-studies
cd deepracer-studies
uv sync                 # base deps already carry the genesis extras the fronts need
uv run pytest tests/ -q # ~15 min: the notebook suites execute cells with stubbed trainers
```

The base dependency is `deepracer-genesis[analysis,export,hpo,nyx,tracking,vision]`.
Subset installs forward one extra at a time: `uv sync --extra hpo`,
`--extra tracking`, `--extra vision`, `--extra analysis`, `--extra nyx`.

Without a sibling checkout, comment the path line in `pyproject.toml` and
uncomment the git-URL line written right below it, then `uv lock && uv sync`.

Use `uv` for everything: never `pip`, never bare `python`, never activate a venv
by hand.

### Why genesis is pinned to a working tree, not a version

The five fronts import the simulated training API (`deepracer_genesis.experiment`
— stage DSL, `KFoldExperiment`, algorithms — plus `datasets`), and that API moves
on genesis' `dev` branch between releases; a version pin would lag the notebooks
by weeks. So the default source is the editable sibling checkout, and `uv sync`
always sees genesis as it is on disk right now.

That convenience has a cost, and it is the reason the freeze ritual exists. Before
a run whose numbers are going into the dissertation, pin the commit that was
actually used — `rev = "<sha>"` in `[tool.uv.sources]`, not `branch = "dev"` —
then `uv lock --upgrade-package deepracer-genesis && uv sync`, and write the sha
into the run's notes. Re-locking against a branch silently upgrades the simulator
underneath a finished study: two arms that were meant to differ only in domain
randomisation would then differ in the simulator as well.

## Data and checkpoints

Every filesystem constant resolves **env override first, repo-relative second** —
no machine-specific path is baked into the code, and `tests/test_portability.py`
enforces it against the source. Two variables matter for a first run:

| Env var | What it points at | Default when unset |
|---|---|---|
| `DR_TEACHER_CKPT` | the pre-registered distill teacher checkpoint (`.pt`) | `runs/safe_recipe_20261111/ckpt/stage1/safe_wide_s4/model_008978432.pt` |
| `DR_BACKGROUND_BANK` | the BG-20k photo bank's leaf directory (the one holding the jpgs) | `data/bg20k` |

The defaults are **repo-relative**, which means they exist only if you put the
file there. Neither is committed: the teacher checkpoint is a gitignored `runs/`
artifact and the bank is a downloaded photo set, so a fresh clone has to supply
both — `export DR_TEACHER_CKPT=/path/to/model_008978432.pt`,
`export DR_BACKGROUND_BANK=/path/to/bg20k/testval`.

The two fail differently, on purpose. A missing teacher raises at spec-build time
through `require_path`, and the message names `DR_TEACHER_CKPT` — the distill front
cannot build a spec without it. A missing bank blocks only the `background`
group's plan rows, with a reason naming `DR_BACKGROUND_BANK`; the other groups plan
and run untouched. The bank directory must be the leaf that holds the images:
`image_aug` globs it non-recursively.

Two optional variables exist for the HPO pipeline: `DR_NOTIFY_SCRIPT` (a phone
hook; unset and missing both degrade to log-only) and `DR_FEATURE_EVAL_DIR` (a
car-timing eval checkout; the phase skips with a log line when its `run_all.py`
is absent).

## Directory map

```
experiments/
├── dr_optimization/
│   ├── dr_ablation_l1/    the five fronts — e2e.ipynb, feature.ipynb,
│   │                      distill.ipynb, frozen_cnn.ipynb, perception.ipynb —
│   │                      plus constants.py, the only file they share
│   ├── kfold.py           the package's K-fold + HPO engine (fold guards,
│   │                      Optuna search, ablation driver); tests/test_dr_kfold.py
│   │                      pins it, the fronts drive genesis' experiment.cv
│   ├── settings.py        paths and study-level constants for the package
│   ├── runner.py          matrix/plan execution and ledger writes
│   ├── metrics.py         per-track metrics read back from eval_record.json
│   ├── plots.py           the shared figures
│   ├── results.py         study/record aggregation
│   ├── conditions.py      condition-matrix helpers
│   └── display.py         dataframe display helpers
├── scripts/               the pipeline, importable as experiments.scripts.*
│   ├── dr_distill/        DAgger distillation (spec, runner, CLI)
│   ├── dr_perception/     perception-chain training and matrix driver
│   ├── hpo_prelim.py      preliminary HPO driver (dry-run/trial/retrain/pipeline/status)
│   ├── distill_camera.py  distilled-camera student (smoke/run)
│   ├── car_timing_retrain.py  the car-timing recipe reproductions
│   ├── live_std.py, obs_capture.py, memory_probe.py, rewards.py, validate_shpo.py
│   └── baselines/camera.py    genesis' examples/camera.py, copied (see below)
├── notebooks/             dr_hpo.ipynb (the HPO front, still RUN = False) and
│                          the earlier dr_* drafts those fronts superseded
├── data/                  small committed rollout parquets and meta.json
├── archive/               retired artifacts (see archive/README.md)
runs/                      generated; almost entirely gitignored
tests/                     pytest suite, including the executed-notebook suites
```

## Running the notebooks

```bash
uv run jupyter lab          # from the repo root
```

Then open a front under `experiments/dr_optimization/dr_ablation_l1/` and work
down the cells. Each front is self-contained and imports `constants` as a bare
module, so the kernel's working directory must be that directory — JupyterLab
sets it per notebook by default, and a kernel started anywhere else fails with
`ModuleNotFoundError: constants`. The drafts in `experiments/notebooks/` instead
put `experiments/scripts/` on `sys.path` in their first cell.

Read this before pressing Run All. Four of the five fronts have **no review
gate**: the "Launch" cell runs the ablation for real — one Optuna study per
condition (trials × 5 folds × 1 seed per trial), then a 5-seed refit of the
winner read once on the holdout — which is GPU-hours per condition. The fifth,
`frozen_cnn.ipynb`, is **blocked by design**: the rsl-rl backend has no
frozen-encoder path, so its spec builder is kept as the specification, the
dry-run plan as its footprint, and `RUN_FN` raises instead of launching. The
older `dr_hpo.ipynb` draft is still gated by `RUN = False` and prints a refusal.

Running a notebook under a per-notebook working directory from elsewhere (or a
JupyterLab server started in a subdirectory) resolves `runs/` to
`experiments/runs/`, misses every cached record and silently retrains from zero.

## Running the pipeline

The studies also have plain CLI entry points, all run from the repo root:

```bash
uv run python -m experiments.scripts.hpo_prelim status          # counts, best trials, GPU hours
uv run python -m experiments.scripts.hpo_prelim dry-run         # build both specs, print the VRAM table
uv run python -m experiments.scripts.distill_camera smoke       # tiny distillation + loss read
uv run python -m experiments.scripts.distill_camera run --seeds 0
```

`hpo_prelim` also has `pipeline`, `trial` and `retrain` subcommands; the detached
launch recipe (systemd unit) is in the module docstring. An `Experiment` subclass
is referenced through genesis' own CLI, by `module:Class` path:

```bash
uv run python -m deepracer_genesis.experiment \
    experiments.scripts.baselines.camera:CameraMadronaDr --steps 100000
```

There is no name registry: an experiment is a class, and `--report`, `--seed`,
`--steps`, `--set key=value` and `--video` are the genesis CLI's own flags.

## Tests

```bash
uv run pytest tests/ -q
```

CPU-only, and slow: on the workstation these studies were written on the full
suite takes about 15 minutes (241 passed, 1 skipped), because the notebook suites
execute every cell of the `feature`, `e2e` and `perception` fronts in-process
with stubbed trainers that write synthetic records — which is what keeps the
plans, fold splits and result readers honest without a GPU.
`tests/test_portability.py` fails on any machine-specific path in source and
checks that each env override wins and that an unset variable restores the
repo-relative default. Run a single file while iterating —
`uv run pytest tests/test_dr_ablation_l1_notebooks.py -q`.

## runs/

The checkpoints, telemetry and video of the original runs (87 GB) stayed on the
machine that produced them. What is committed is each study's Optuna `study.db`
and its `logs/*.result.json` step cache. **A run directory without both
`model.pt` and `eval_record.json` is not an error and not a warning**:
`_finished()` returns False and the cell retrains, turning a replay into hours of
GPU. `study.db` is also the only place a study's winning hyperparameters exist —
it is the one file you cannot regenerate cheaply.

Only `model.pt`, `eval_record.json` and `telemetry/{final,holdout_*}.parquet` are
read back. Runs written before genesis ADR 0004 also hold periodic `model_NNNN.pt`
checkpoints, which is what made those directories multi-gigabyte; newer runs keep
`model.pt` + `model_best.pt` and record periodic telemetry for a 64-env subset
(`Evaluation(keep_checkpoints=..., telemetry_envs=...)`).

## experiments/scripts/baselines/camera.py

Copied from genesis `examples/camera.py`, because the genesis wheel packages only
`deepracer_genesis*` — the repo-root `examples/` is not importable from a git
install. Two edits: the docstring records provenance, and `group = "examples"`
became `"baselines"`. There is no sync mechanism; re-copy by hand if upstream
changes.

`CONVENTIONS.md` is binding for Python written here.
