# deepracer-studies

Studies run against [deepracer-genesis](https://github.com/Luna-v0/deepracer-genesis),
split out so the simulator repo stays lean. `Experiment` subclasses and notebooks that
compose the simulator's stage DSL, train policies, and analyze results — no simulator,
environment, renderer, or training-backend code. That lives upstream and is consumed as a
git dependency.

## Install

Needs `uv`, Python `>=3.10,<3.13`, and an NVIDIA GPU — every camera study renders through
Madrona or Nyx.

The default `[tool.uv.sources]` consumes `deepracer-genesis` as an **editable sibling
checkout** (the dev loop: studies never lags genesis), so clone the two side by side:

```bash
git clone -b dev https://github.com/Luna-v0/deepracer-genesis   # dev carries analysis
git clone https://github.com/Luna-v0/deepracer-studies
cd deepracer-studies
uv sync                     # base deps carry the genesis extras the notebooks need:
                            # analysis, export, hpo, nyx, tracking (mlflow), vision
uv run pytest tests/ -q     # CPU-only; the executed-notebook suites dominate (~25 min)
```

Subset installs forward the genesis extras individually: `uv sync --extra hpo`,
`--extra tracking`, `--extra vision`, `--extra analysis`. Without a sibling checkout,
comment the path source in `pyproject.toml` and use the git-URL line written right below
it (the freeze ritual before dissertation runs), then `uv lock && uv sync`.

Use `uv` for everything: never `pip`, never bare `python`, never activate a venv by hand.

### Data and checkpoint locations

Every filesystem constant resolves **env override first, repo-relative second** — no
machine-specific paths are baked into the code, and `tests/test_portability.py` enforces
it. Set the env vars when your data lives elsewhere:

| Env var | What it points at | Default when unset |
|---|---|---|
| `DR_TEACHER_CKPT` | pre-registered distill teacher | `runs/safe_recipe_20261111/ckpt/stage1/safe_wide_s4/model_008978432.pt` (gitignored — bring your own copy) |
| `DR_BACKGROUND_BANK` | BG-20k background-photo leaf dir | `data/bg20k` |
| `DR_NOTIFY_SCRIPT` | optional phone-notify hook (`hpo_prelim`) | `tools/notify.sh` (absent → log-only) |
| `DR_FEATURE_EVAL_DIR` | car-timing eval battery checkout | `~/.cache/claude-agent-scratch/car-timing-eval/feature_hpo` |

A missing teacher fails loudly at spec-build time: `spec_for` raises through
`require_path` with a message naming `DR_TEACHER_CKPT`. A missing bank blocks only the
background group's plan rows, with a reason naming `DR_BACKGROUND_BANK` — the other
groups are untouched. On the original machine the BG-20k bank lives at
`/mnt/hd/data/bg20k/testval` (62 jpgs, testval split), exported via `DR_BACKGROUND_BANK`.

## Layout

```
experiments/
├── scripts/                  importable pipeline modules (dr_*, hpo_*, …)
│   ├── dr_optimization/      shared protocol package for the dr_* notebooks
│   └── baselines/camera.py   copied from genesis examples/ (see below)
├── notebooks/                dr_*.ipynb static study drafts (RUN=False, unexecuted)
├── archive/                  retired artifacts (see archive/README.md)
runs/                         generated; almost entirely gitignored
```

## Running

Run from the repo root — `ROOT = "runs/<study>"` and every artifact path is relative to
the CWD. An experiment is referenced by its class; there is no name registry.

```bash
uv run python -m deepracer_genesis.experiment experiments.scripts.my_run:MyRun
uv run python -m experiments.scripts.hpo_prelim status    # study CLIs likewise
```

Or `MyRun().run()` / `run(MyRun)` from a notebook. `uv sync` installs this project
editable, so `experiments.scripts.*` resolves however a file is launched. The
`dr_*.ipynb` drafts in `experiments/notebooks/` put `experiments/scripts/` on
`sys.path` themselves (first cell), so their bare `import dr_optimization` works.

Opening a notebook in JupyterLab with a per-notebook working directory resolves `runs/`
to `experiments/runs/`, misses every cached record, and silently starts training from
scratch.

## The studies

The historical camera rounds, `proof_*`/`analysis_*` notebooks, and the standalone demo
scripts that used to be listed here have been retired and deleted (see
`experiments/archive/README.md`); their committed `runs/` records stay behind for
provenance. The active studies are the `dr_*` notebooks in `experiments/notebooks/`,
driven by the `experiments/dr_optimization/` package and `dr_perception.py`.

## runs/

87 GB of checkpoints, telemetry and video stayed behind. What is committed is each
study's optuna `study.db` and its `logs/*.result.json` step cache (~700 KB total), which
is what makes the notebooks replay in seconds. **A missing record does not raise** —
`recorded()` returns `None` and the step retrains, turning a 20-second replay into hours
of GPU. `study.db` is also the only place each study's winning hyperparameters exist.

Only `model.pt`, `eval_record.json` and `telemetry/{final,holdout_*}.parquet` are read.
Runs written before genesis ADR 0004 also hold periodic `model_NNNN.pt` checkpoints,
which is what made those dirs multi-gigabyte. Newer runs keep only `model.pt` +
`model_best.pt` and record periodic telemetry for a 64-env subset
(`Evaluation(keep_checkpoints=..., telemetry_envs=...)`).

## experiments/scripts/baselines/camera.py

Copied from genesis `examples/camera.py`, because the genesis wheel packages only
`deepracer_genesis*` — the repo-root `examples/` is not importable from a git install.
Two edits: the docstring records provenance, and `group = "examples"` became
`"baselines"`. No sync mechanism — re-copy by hand if upstream changes.

`CONVENTIONS.md` is binding for Python written here.
