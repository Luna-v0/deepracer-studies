"""Group definitions, seed budget and the round's frozen constants.

One source of truth for what each DR group means (car-calibrated values),
the proposal's seeds and reserved test tracks, and the E19/RQ2 decision
thresholds. Depends on no other module of this package.
"""

import os
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from deepracer_genesis.datasets import ORIGINAL_TRACKS, PRINTED_TRACKS
from deepracer_genesis.experiment import ExperimentSpec, Stage

__all__ = [
    "ABLATION_STEPS",
    "BACKGROUND_BANK",
    "E19_THRESHOLD",
    "EARLY_STOP",
    "FEATURE_GROUPS",
    "GROUPS",
    "ORIGINAL_TRACKS",
    "RESERVED_TEST_TRACKS",
    "RQ2_MARGIN_PP",
    "SEEDS",
    "TRAIN_POOL",
    "BackgroundDR",
    "Group",
    "GroupDR",
    "group_settings",
    "round_train_tracks",
]

#: The proposal's five seeds (proposal.typ, 14 conditions x 5 seeds).
SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)

#: The six DR groups of tab:dr-groups, in proposal order.
Group = Literal[
    "camera_geometry", "image", "background",
    "actuators", "physics", "track_width",
]
GROUPS: tuple[Group, ...] = (
    "camera_geometry", "image", "background",
    "actuators", "physics", "track_width",
)
#: Groups that can affect a feature-vector policy (no camera observations):
#: the feature notebook's matrix is 1 + 3 + 1 + 3 = 8 conditions.
FEATURE_GROUPS: tuple[Group, ...] = ("actuators", "physics", "track_width")

#: The printed car tracks reserved as TEST tracks (proposal.typ :1828-1830):
#: "they are never used for training or selection". Sourced from the genesis
#: split module so the sim2real holdout stays in one place: reinvent_base,
#: Oval_track and di_track (the printed dissertation oval, ~Oval geometry).
#: The DR round is a selection procedure, so its training pool drops all three.
RESERVED_TEST_TRACKS: tuple[str, ...] = PRINTED_TRACKS


def round_train_tracks(all_tracks: Iterable[str]) -> tuple[str, ...]:
    """DR-round training pool: candidate tracks minus the reserved ones.

    Args:
        all_tracks: Candidate training tracks, e.g.
            ``car_timing_retrain.TRAIN_TRACKS``.

    Returns:
        The pool in input order with every :data:`RESERVED_TEST_TRACKS`
        member removed (proposal.typ :1828).
    """
    return tuple(t for t in all_tracks if t not in RESERVED_TEST_TRACKS)


#: The DR-round training pool: the curated leak-free original geometries
#: (genesis ORIGINAL_TRACKS, 62) minus the reserved printed tracks (3) = 59.
#: One source of truth; the notebooks read this instead of a hand-picked list.
TRAIN_POOL: tuple[str, ...] = round_train_tracks(ORIGINAL_TRACKS)

#: BG-20k photo bank for the background condition (62 jpgs downloaded before
#: the fetch stalled). ``image_aug._load_bg_bank`` globs NON-recursively, so
#: this must be the leaf directory that holds the images: on the original
#: machine the 62 jpgs live in ``/mnt/hd/data/bg20k/testval`` (2026-11-22
#: check; ``train/`` exists but is empty) — export DR_BACKGROUND_BANK to
#: retarget there, or once the real train split lands. The unset default is
#: the repo-relative ``data/bg20k``; specs validate since the background_dir
#: catalog row landed (2026-11-22), and while the resolved directory is
#: missing only the background cells plan as blocked (reason names the env
#: var) — every other group is unaffected.
BACKGROUND_BANK = os.environ.get("DR_BACKGROUND_BANK") or str(
    Path(__file__).resolve().parents[2] / "data/bg20k")

#: Clean-lap threshold of E19: mean completion >= 0.70 over the five seeds;
#: the worst seed is reported alongside the mean.
E19_THRESHOLD = 0.70
#: RQ2: full DR within 10 percentage points of the best single group.
RQ2_MARGIN_PP = 10.0

#: First-round ablation budget ceiling (env-steps), uniform across the PPO
#: fronts (Luna 2026-11-23): each cell trains up to 9M but early-stops on
#: plateau, so fast-converging feature cells stop well before the cap. 9M is
#: the budget that produced the completed camera student; 3M already
#: saturates the feature MLP (safe-recipe 3M = most robust measured).
ABLATION_STEPS = 9_000_000

#: Graceful early-stop defaults for the ablation round (additive harness
#: param, default off elsewhere): stop after `patience` periodic evals with no
#: improvement > min_delta on `metric`, never before `min_steps` frames.
EARLY_STOP = {"metric": "completion_rate", "patience": 3,
              "min_steps": 3_000_000, "min_delta": 0.0}


def _pkg_attr(name: str) -> Any:
    """Read an attribute through the package namespace at call time.

    Args:
        name: Attribute re-exported by the package ``__init__`` (a genesis
            DR class, ``group_settings`` or ``BACKGROUND_BANK``).

    Returns:
        The current package binding, so tests can stub the genesis kwargs
        the pinned uv.lock commit lacks and swap group_settings, exactly
        as the single-module protocol's flat namespace allowed; ``Any``
        because the target is a class, function or value.
    """
    return getattr(sys.modules[__package__ or __name__], name)


@dataclass(frozen=True)
class GroupDR:
    """One DR group as mergeable settings, not a stack of stages.

    The spec allows at most one camera-DR stage and one physics-DR stage,
    so conditions merge every selected group's dicts into a single stage
    of each kind instead of appending one stage per group.

    Attributes:
        camera: DomainRandomizationCamera kwargs (image_aug keys, jitter,
            mount height). Non-empty means the group needs camera obs.
        rand: DomainRandomizationPhysics kwargs. track_width here marks
            the group feature-mode only (the rendered mesh width is fixed).
        extra: Stages appended as-is (track appearance, action DR).
        needs_camera: True when the group needs camera observations even
            without image_aug keys (the background stage).
    """

    camera: dict = field(default_factory=dict)
    rand: dict = field(default_factory=dict)
    extra: tuple[Stage, ...] = ()
    needs_camera: bool = False


def group_settings() -> dict[Group, GroupDR]:
    """The DR settings defining each group, at car-calibrated values.

    Returns:
        One entry per group. Values trace to docs/reference/calibration.md
        where measured; the rest are (proposed) pending the Tuesday car
        session.
    """
    actions = _pkg_attr("DomainRandomizationActions")
    track_appearance = _pkg_attr("DomainRandomizationTrackAppearance")
    return {
        # Measured: vFOV 43.6 +/- 1 deg centre-equivalent; render at 52 and
        # crop 38-52 (calibration.md#vertical-fov). Mount height -0.025 m.
        "camera_geometry": GroupDR(camera={
            "camera_jitter": {"pitch_deg": 2.0, "pos_m": 0.01,
                              "fov_deg": (38.0, 52.0)},
            "camera_mount_height_m": (-0.03, -0.02),
        }),
        # brightness/hue/blur are the car_timing recipe values; the rest
        # are (proposed). Track appearance tint/multiplier is baked per env
        # at build time (Part P.1) and belongs to the appearance group.
        "image": GroupDR(
            camera={
                "brightness": (0.7, 1.3), "contrast": (0.8, 1.2),
                "saturation": (0.8, 1.2), "hue": 0.05, "blur": 0.3,
                "noise": 0.02, "gamma": (0.85, 1.15), "white_balance": 0.10,
                "vignette": 0.15, "shot_noise": 0.02, "cutout": 0.05,
                "frame_drop": 0.05, "latency_steps": 1,
            },
            extra=(track_appearance(strength=0.6),),
        ),
        # Route B post-render sky replacement (image_aug.py). Validates
        # since the background_dir catalog row landed (2026-11-22); blocked
        # in the plan only while the BG-20k bank is missing on disk.
        "background": GroupDR(extra=(BackgroundDR(0.5, BACKGROUND_BANK),),
                              needs_camera=True),
        # Measured: throttle curve scale 0.45, deadband 0.35, steering pull
        # ratio [1/1.7, 1.7]; trim 0.12 and latency 30-90 ms are placeholders
        # until the Evo is measured (calibration.md, ADR 0005).
        "actuators": GroupDR(extra=(actions(
            steer_noise=0.05, speed_noise=0.05,
            latency_ms=(30.0, 90.0), latency_jitter_ms=10.0,
            decision_drop=0.05,
            steer_asym_ratio_range=(1.0 / 1.7, 1.7),
            steer_asym_trim=0.12, steer_asym_symmetric_frac=0.2,
            throttle_scale=0.45, throttle_deadband=0.35,
        ),)),
        "physics": GroupDR(rand={
            "friction": (0.6, 1.4), "mass": 0.2, "com": 0.01,
            "gains": (0.8, 1.2),
        }),
        "track_width": GroupDR(rand={"track_width": (0.85, 1.15)}),
    }


@dataclass(frozen=True)
class BackgroundDR(Stage):
    """Route B background DR: per-frame sky replacement from a photo bank.

    A distinct KIND (obs_dr_background) so it does not consume the single
    obs_dr_camera slot; it merges its keys into obs_dr.image_aug, which the
    runtime already reads (image_aug.py:251). The background_dir catalog
    row landed 2026-11-22, so specs validate; the bank must exist on disk
    before a run can build.

    Attributes:
        probability: Per-env chance of a sky replacement each frame.
        bank_dir: Directory of background photos (BG-20k).
    """

    probability: float = 0.5
    bank_dir: str = BACKGROUND_BANK
    KIND = "obs_dr_background"

    def apply(self, spec: ExperimentSpec) -> ExperimentSpec:
        """Merge the background keys into the spec's image_aug dict.

        Args:
            spec: The experiment spec to rewrite.

        Returns:
            A copy whose ``obs_dr.image_aug`` carries the background keys.
        """
        aug = {**spec.obs_dr.image_aug, "background": self.probability,
               "background_dir": self.bank_dir}
        return replace(spec, obs_dr=replace(spec.obs_dr, image_aug=aug))
