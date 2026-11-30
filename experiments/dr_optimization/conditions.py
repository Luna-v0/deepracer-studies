"""The condition matrix: which group combinations each notebook runs.

Builds Condition rows from :mod:`.settings` group definitions and marks
their modality applicability; also the camera pipelines' scoped
three-condition slice (proposal :112).
"""

from dataclasses import dataclass, replace

from deepracer_genesis.experiment import Stage

from .settings import GROUPS, Group, _pkg_attr

__all__ = ["Condition", "ablation_conditions", "camera_conditions",
           "condition_matrix"]


@dataclass(frozen=True)
class Condition:
    """One cell of the condition matrix.

    Attributes:
        name: Run-dir tag, e.g. ``alone_image`` or ``full_minus_physics``.
        group: The group this condition isolates/removes, or None.
        groups: The groups whose settings are merged into this condition.
        camera_ok: Applicable to camera modalities (track width is not).
        feature_ok: Applicable to the feature-vector modality (camera
            geometry/image/background are not).
        rationale: One line on what the condition tests.
    """

    name: str
    group: Group | None
    groups: tuple[Group, ...]
    camera_ok: bool
    feature_ok: bool
    rationale: str

    def stages(self) -> tuple[Stage, ...]:
        """Merge the selected groups into one camera + one physics stage.

        Returns:
            The DR stages to append to the variant's base pipeline; later
            groups override earlier keys on collision (none collide today).
        """
        settings = _pkg_attr("group_settings")()
        camera: dict = {}
        rand: dict = {}
        extra: list[Stage] = []
        for g in self.groups:
            camera.update(settings[g].camera)
            rand.update(settings[g].rand)
            extra.extend(settings[g].extra)
        out: list[Stage] = []
        if camera:
            out.append(_pkg_attr("DomainRandomizationCamera")(**camera))
        if rand:
            out.append(_pkg_attr("DomainRandomizationPhysics")(**rand))
        out.extend(extra)
        return tuple(out)


def _group_applicable(g: Group, camera: bool) -> bool:
    """Whether a group can affect the modality (width: feature only;
    camera/image/background: camera only)."""
    settings = _pkg_attr("group_settings")()
    if camera:
        return "track_width" not in settings[g].rand
    return not (settings[g].camera or settings[g].needs_camera)


def condition_matrix(groups: tuple[Group, ...] = GROUPS,
                     camera: bool = True) -> tuple[Condition, ...]:
    """Build the matrix: none, each group alone, full, full-minus-each.

    Args:
        groups: The DR groups in scope. The full matrix is 14 rows
            (12 of them applicable to a camera modality); the feature
            notebook runs its 8-condition slice (FEATURE_GROUPS) as the
            RQ2 round, while the camera notebooks run only the three
            conditions built by :func:`camera_conditions` (:112).
        camera: The modality the matrix is built for. ``full`` merges only
            the groups applicable to it; a full-minus row for an
            inapplicable group is kept for table fidelity but marked n/a.

    Returns:
        Conditions in report order.
    """
    def mk(name: str, group: Group | None, selected: tuple[Group, ...],
           rationale: str) -> Condition:
        settings = _pkg_attr("group_settings")()
        needs_camera = any(settings[g].camera or settings[g].needs_camera
                           for g in selected)
        width_only = any("track_width" in settings[g].rand for g in selected)
        return Condition(name, group, selected,
                         camera_ok=not width_only,
                         feature_ok=not needs_camera, rationale=rationale)

    applicable: tuple[Group, ...] = tuple(
        g for g in groups if _group_applicable(g, camera))
    out = [mk("none", None, (), "No DR: the sim-only baseline.")]
    for g in groups:
        out.append(mk(f"alone_{g}", g, (g,),
                      f"Only the {g} group: its isolated contribution."))
    out.append(mk("full", None, applicable,
                  "All applicable groups: the deployment recipe."))
    for g in groups:
        rest: tuple[Group, ...] = tuple(gg for gg in applicable if gg != g)
        in_scope = _group_applicable(g, camera)
        note = (f"Full DR without {g}: its marginal cost when removed."
                if in_scope else
                f"{g} does not apply to this modality; identical to full.")
        cond = mk(f"full_minus_{g}", g, rest, note)
        if not in_scope:
            cond = replace(cond, camera_ok=False, feature_ok=False)
        out.append(cond)
    return tuple(out)


def ablation_conditions(groups: tuple[Group, ...] = GROUPS,
                        camera: bool = True) -> tuple[Condition, ...]:
    """First-round singleton ablation: the no-DR baseline + each group alone.

    The cheap per-DR ablation run first: every group enabled on its own so its
    isolated marginal contribution is measurable, without the interaction
    cells (full / full-minus-each) that :func:`condition_matrix` adds for the
    later round. Modality applicability is unchanged, so an inapplicable
    singleton (e.g. track_width on a camera policy) plans n/a.

    Args:
        groups: The DR groups in scope (default all six).
        camera: The modality the slice is built for (sets applicability).

    Returns:
        ``(none, alone_<g0>, …, alone_<gN>)`` in report order — the first
        ``1 + len(groups)`` rows of :func:`condition_matrix`.
    """
    return condition_matrix(groups, camera)[:1 + len(groups)]


def _applicable(cond: Condition, camera: bool) -> bool:
    """Whether a condition applies to the notebook's modality."""
    return cond.camera_ok if camera else cond.feature_ok


def camera_conditions(
        confirmed_groups: tuple[Group, ...] | None = None,
) -> tuple[Condition, ...]:
    """The camera pipelines' three conditions: none, full, confirmed set.

    The proposal does not repeat the 14-condition round on the camera
    pipelines (:112, scope :2190): they run no randomization, the full
    set, and the set confirmed on the decoupled feature round. That
    third set is the round's *output*, so it can only be fixed before
    the camera trainings launch, never inferred: with
    ``confirmed_groups=None`` the ``selected`` condition is marked
    not-applicable, so its cells plan as ``n/a`` instead of silently
    duplicating ``none`` or ``full``.

    Args:
        confirmed_groups: The groups of the set confirmed on the
            decoupled round, or None while that round is still open.

    Returns:
        ``(none, full, selected)`` conditions in run order.

    Raises:
        ValueError: A name outside :data:`GROUPS` was passed.
    """
    matrix = {c.name: c for c in condition_matrix()}
    if confirmed_groups is None:
        selected = Condition(
            "selected", None, (), camera_ok=False, feature_ok=False,
            rationale="Confirmed set from the decoupled round not fixed "
                      "yet; fill CONFIRMED_GROUPS in the notebook before "
                      "launching the camera trainings.")
    else:
        sel = tuple(confirmed_groups)
        unknown = [g for g in sel if g not in GROUPS]
        if unknown:
            raise ValueError(f"unknown DR groups: {unknown}")
        settings = _pkg_attr("group_settings")()
        width_only = any("track_width" in settings[g].rand for g in sel)
        needs_camera = any(settings[g].camera or settings[g].needs_camera
                           for g in sel)
        note = ("Set confirmed on the decoupled round: the camera "
                "pipelines' third condition (proposal :112).")
        if width_only:
            note += (" track_width is feature-mode only (the rendered "
                     "mesh width is fixed), so this set cannot act on a "
                     "camera policy.")
        selected = Condition("selected", None, sel,
                             camera_ok=not width_only,
                             feature_ok=not needs_camera, rationale=note)
    return matrix["none"], matrix["full"], selected
