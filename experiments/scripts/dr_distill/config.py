"""Run knobs for the distilled-camera DAgger front in one settings module.

The pre-registered teacher checkpoint, the study group/ledger paths and the
E34 training budget live here; the concern modules import them (plus the
``_facade`` seam helper) from this leaf.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import ModuleType

#: Repo root, resolved from this file (config.py lives three levels down),
#: never from the cwd.
_REPO_ROOT: Path = Path(__file__).resolve().parents[3]


def require_path(value: str | os.PathLike[str], what: str) -> Path:
    """Resolve a configured filesystem path, failing loudly when it is absent.

    Args:
        value: The path to check (env override or repo-relative default).
        what: What the path is, naming its env var, e.g.
            ``"distill teacher checkpoint (env: DR_TEACHER_CKPT)"``.

    Returns:
        ``Path(value)``, so callers can chain.

    Raises:
        FileNotFoundError: If the path does not exist; the message repeats
            ``what`` (with its env var) and the offending path.
    """
    path = Path(value)
    if not path.exists():
        raise FileNotFoundError(f"{what} does not exist: {path}")
    return path


def _facade() -> ModuleType:
    """The dr_distill package module: the live, patchable namespace.

    Internal callers resolve the patchable seams (the entry functions,
    ``run_distill``, ``car_timing_spec`` and ``LEDGER``) through it at call
    time, so patches onto the front module — the notebook's and the tests'
    target — take effect exactly as they did in the pre-split single module.

    Returns:
        The imported package module this submodule belongs to.
    """
    return sys.modules[__package__]


#: The pre-registered teacher (safe_recipe stage 1, seed 4: 99.8% no-halt on
#: the matched car). Feature/proprio MLP; loads straight into rsl_rl's teacher.
#: Env override first (DR_TEACHER_CKPT), repo-relative second — the *.pt itself
#: is gitignored, so a fresh clone must fetch it or point the env var at it.
TEACHER_CKPT = os.environ.get("DR_TEACHER_CKPT") or str(
    _REPO_ROOT
    / "runs/safe_recipe_20261111/ckpt/stage1/safe_wide_s4/model_008978432.pt"
)
ROOT = "runs/distill_camera"
GROUP = "distill_camera"
#: E34 plan: 2 seeds x 9M env-steps (~1.3 h train each at ~1,900 camera sps).
SEEDS = (0, 1)
TOTAL_STEPS = 9_000_000
EVAL_EVERY = 1_500_000
NUM_ENVS = 128
#: Student exploration std. The only genuinely new knob: DAgger quality depends
#: on how far the student wanders from the teacher's own trajectory.
INIT_STD = 0.3
DISTILL_LR = 3e-4
#: rsl-rl's default 15 does not divide genesis' 24 steps/iter.
GRADIENT_LENGTH = 24
LEDGER = os.path.join(ROOT, "ledger.jsonl")
