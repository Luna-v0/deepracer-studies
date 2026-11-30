"""The observation half of the DR groups and this round's matrix slice.

Group lookup is lazy — importing the round must never build DR stages —
and the matrix reuses ``dr_optimization``'s shared ablation builder.
"""

from __future__ import annotations

from pathlib import Path

from experiments import dr_optimization

from .config import _facade

#: The six groups' observation-side half: those that reach the camera
#: input. Derived lazily — ``group_settings()`` builds DR stages, so an
#: import must never execute it (uv.lock's pinned genesis predates the
#: actuators kwargs; GLM finding 3, drift fix is the owner's call).
#: The live cache slot sits on the package facade, so resetting
#: ``dr_perception._OBSERVATION_GROUPS`` (the test stub fixture)
#: clears it between conditions.
_OBSERVATION_GROUPS: tuple[dr_optimization.Group, ...] | None = None


def observation_groups() -> tuple[dr_optimization.Group, ...]:
    """The groups whose settings reach the camera observation (the CNN).

    Returns:
        The ``dr_optimization.GROUPS`` entries whose :class:`GroupDR` carries
        camera keys or needs camera obs — ``camera_geometry``, ``image``,
        ``background`` in proposal order.
    """
    facade = _facade()
    cached = getattr(facade, "_OBSERVATION_GROUPS", None)
    if cached is None:
        cached = tuple(
            g for g, s in dr_optimization.group_settings().items()
            if s.camera or s.needs_camera)
        facade._OBSERVATION_GROUPS = cached
    return cached


def perception_matrix() -> tuple[dr_optimization.Condition, ...]:
    """Round-1 singleton ablation slice of the observation-half matrix.

    Returns:
        ``ablation_conditions(observation_groups(), camera=True)``: none
        plus each observation group alone — 4 conditions, all camera-
        applicable. The interaction cells (full, full-minus-each) that
        ``condition_matrix`` adds are the round-2 pass, not this slice.
    """
    return dr_optimization.ablation_conditions(observation_groups(),
                                               camera=True)


def background_bank_ready() -> bool:
    """Whether the BG-20k bank has images where the loader globs them.

    Returns:
        True when ``dr_optimization.BACKGROUND_BANK`` holds at least one
        ``*.jpg`` (non-recursive, matching ``image_aug._load_bg_bank``).
    """
    return any(Path(dr_optimization.BACKGROUND_BANK).glob("*.jpg"))
