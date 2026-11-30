"""Portability guards: no machine-specific absolute paths in repo code.

Every filesystem constant must resolve env-override-first, repo-relative
second, and fail loudly (naming its env var) when a required path is missing.
"""

import importlib
import sys
import tokenize
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NB_DIR = REPO_ROOT / "experiments" / "dr_optimization" / "dr_ablation_l1"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

#: Machine-specific prefixes, split so this module passes its own scan.
BANNED = ("/hom" + "e/", "/mn" + "t/")

#: (dotted module, attribute, env var) for every filesystem constant.
PATH_CONSTANTS = [
    ("experiments.dr_optimization.settings", "BACKGROUND_BANK", "DR_BACKGROUND_BANK"),
    ("experiments.scripts.config", "TEACHER_CKPT", "DR_TEACHER_CKPT"),
    ("experiments.scripts.config", "BACKGROUND_BANK", "DR_BACKGROUND_BANK"),
    ("experiments.scripts.dr_distill.config", "TEACHER_CKPT", "DR_TEACHER_CKPT"),
]


def _py_files():
    """Every .py under experiments/ and tests/, bytecode caches excluded."""
    for base in ("experiments", "tests"):
        for path in sorted((REPO_ROOT / base).rglob("*.py")):
            if "__pycache__" not in path.parts:
                yield path


def _load_nb_constants():
    """Fresh-import the notebooks' constants leaf (a path module, no package)."""
    if str(NB_DIR) not in sys.path:
        sys.path.insert(0, str(NB_DIR))
    sys.modules.pop("constants", None)
    import constants as C

    return C


def test_no_machine_specific_paths_outside_comments():
    """No .py under experiments/ or tests/ hardcodes a machine path in code.

    Comments keep the provenance of the original machine's locations; every
    other token that contains a banned prefix is an offense.
    """
    offenders = []
    for path in _py_files():
        with path.open(encoding="utf-8") as fh:
            for tok in tokenize.generate_tokens(fh.readline):
                if tok.type == tokenize.COMMENT:
                    continue
                if any(b in tok.string for b in BANNED):
                    offenders.append(f"{path.relative_to(REPO_ROOT)}:{tok.start[0]}")
    assert offenders == []


@pytest.mark.parametrize("mod_name,attr,env_var", PATH_CONSTANTS)
def test_default_resolves_under_the_repo_root(mod_name, attr, env_var, monkeypatch):
    """Without the env var, the constant is repo-relative and machine-free."""
    monkeypatch.delenv(env_var, raising=False)
    mod = importlib.reload(importlib.import_module(mod_name))
    value = getattr(mod, attr)
    assert isinstance(value, str)
    resolved = Path(value)
    assert resolved.is_absolute()
    assert resolved.is_relative_to(REPO_ROOT), value


def test_nb_constants_defaults_resolve_under_the_repo_root(monkeypatch):
    """The notebooks' constants leaf follows the same repo-relative rule."""
    monkeypatch.delenv("DR_TEACHER_CKPT", raising=False)
    monkeypatch.delenv("DR_BACKGROUND_BANK", raising=False)
    C = _load_nb_constants()
    for value in (C.TEACHER_CKPT, C.BACKGROUND_BANK):
        assert Path(value).is_relative_to(REPO_ROOT), value
    assert C.TEACHER_CKPT.endswith("model_008978432.pt")


@pytest.mark.parametrize("mod_name,attr,env_var", PATH_CONSTANTS)
def test_env_override_wins_and_unset_restores(
    mod_name, attr, env_var, monkeypatch, tmp_path
):
    """Setting the env var repoints the constant; unsetting restores default."""
    custom = tmp_path / "custom_target"
    custom.touch()
    with monkeypatch.context() as m:
        m.setenv(env_var, str(custom))
        mod = importlib.reload(importlib.import_module(mod_name))
        assert getattr(mod, attr) == str(custom)
    monkeypatch.delenv(env_var, raising=False)
    mod = importlib.reload(importlib.import_module(mod_name))
    assert Path(getattr(mod, attr)).is_relative_to(REPO_ROOT)


def test_nb_constants_env_override_wins(monkeypatch, tmp_path):
    """DR_TEACHER_CKPT repoints the notebooks' leaf too; unset restores."""
    custom = tmp_path / "teacher.pt"
    custom.touch()
    monkeypatch.setenv("DR_TEACHER_CKPT", str(custom))
    assert _load_nb_constants().TEACHER_CKPT == str(custom)
    monkeypatch.delenv("DR_TEACHER_CKPT", raising=False)
    assert Path(_load_nb_constants().TEACHER_CKPT).is_relative_to(REPO_ROOT)


def test_require_path_names_the_env_var_and_the_missing_path(tmp_path):
    """require_path raises FileNotFoundError naming what, env var and path."""
    from experiments.scripts.dr_distill.config import require_path

    missing = tmp_path / "missing.pt"
    with pytest.raises(FileNotFoundError) as exc:
        require_path(str(missing), "distill teacher checkpoint (env: DR_TEACHER_CKPT)")
    message = str(exc.value)
    assert "DR_TEACHER_CKPT" in message
    assert str(missing) in message
    assert require_path(str(tmp_path), "existing dir") == tmp_path


def test_every_constants_leaf_exposes_require_path():
    """The three path-constant leaves each carry the loud-failure helper."""
    from experiments.scripts import config as cfg
    from experiments.scripts.dr_distill import config as distill_cfg

    C = _load_nb_constants()
    for mod in (cfg, distill_cfg, C):
        assert callable(getattr(mod, "require_path", None)), mod.__name__


def test_distill_spec_build_fails_loudly_without_the_teacher(monkeypatch, tmp_path):
    """spec_for raises before any build when the teacher checkpoint is absent."""
    from experiments.scripts import dr_distill

    monkeypatch.setattr(dr_distill, "TEACHER_CKPT", str(tmp_path / "none.pt"))
    with pytest.raises(FileNotFoundError, match="DR_TEACHER_CKPT"):
        dr_distill.spec_for(
            0, backend="cpu", num_envs=2, steps=24, eval_every=0, holdout=()
        )
