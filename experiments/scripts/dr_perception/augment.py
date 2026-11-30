"""Condition-to-frame-space DR: the mapping, the dataset, and the loaders.

``offline_aug_config`` translates group settings onto offline
transforms; ``DRPerceptionDataset`` replays them per stack from a
(seed, index) stream; ``resolve_dataset_tracks`` maps the round's tracks
onto the rollout corpus on disk.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from deepracer_genesis.perception.dataset import RolloutDataset
from deepracer_genesis.randomization.image_aug import apply_image_aug
from torch.utils.data import DataLoader, Subset

from experiments.scripts import car_timing_retrain as ct
from experiments import dr_optimization

from .config import (
    BATCH,
    COLLECT_SUFFIX,
    DATASET_SUFFIX,
    RENDER_FOV_DEG,
    SMOKE_STACKS,
    STRIDE,
    TRAIN_TRACKS,
    VAL_MAX,
)


def offline_aug_config(cond: dr_optimization.Condition) -> dict:
    """Translate a condition's dr_optimization group settings to frame space.

    The CNN round cannot re-render the scene, so each group maps to the
    offline transform family that stands in for it: camera geometry
    (FOV/pitch) to a per-stack crop-and-shift, the image group's
    photometric keys straight to ``apply_image_aug``, background to the
    image_aug sky-replace keys, and the temporal keys (latency/frame_drop)
    to stack-sampling rules. ``DomainRandomizationTrackAppearance`` is
    render-side (a per-env color remap baked at scene build) and has no
    offline stand-in — the coverage caveat is recorded in the plan.

    Args:
        cond: A condition from :func:`perception_matrix`.

    Returns:
        ``{"image_aug": dict, "geometry": {"crop": float,
        "shift_frac": float}, "latency_steps": int, "frame_drop": float,
        "uncovered": tuple[str, ...]}``. Empty entries mean that family
        stays off for this condition.
    """
    settings = dr_optimization.group_settings()
    aug: dict = {}
    geometry: dict = {}
    latency = 0
    frame_drop = 0.0
    uncovered: list[str] = []
    for g in cond.groups:
        s = settings[g]
        for key, val in s.camera.items():
            if key == "camera_jitter":
                fov = val.get("fov_deg")
                if fov:
                    # render at fov_hi, crop down to fov_lo
                    geometry["crop"] = max(
                        geometry.get("crop", 0.0), 1.0 - fov[0] / fov[1])
                pitch = val.get("pitch_deg")
                if pitch:
                    geometry["shift_frac"] = max(
                        geometry.get("shift_frac", 0.0),
                        float(pitch) / RENDER_FOV_DEG)
                # pos_m is sub-pixel at the mount's working distance; the
                # crop/shift pair already models the pose jitter it causes.
            elif key == "camera_mount_height_m":
                pass  # sub-pixel vertical offset; folded into shift_frac
            elif key == "latency_steps":
                latency = max(latency, int(val))
            elif key == "frame_drop":
                frame_drop = max(frame_drop, float(val))
            else:
                aug[key] = val
        for stage in s.extra:
            if isinstance(stage, dr_optimization.BackgroundDR):
                aug["background"] = stage.probability
                aug["background_dir"] = stage.bank_dir
            else:
                uncovered.append(f"{g}:{type(stage).__name__}")
    return {"image_aug": aug, "geometry": geometry, "latency_steps": latency,
            "frame_drop": frame_drop, "uncovered": tuple(uncovered)}


def resolve_dataset_tracks() -> tuple[tuple[str, ...], tuple[str, ...],
                                      list[str]]:
    """Map the round's tracks onto rollout dataset dirs on disk.

    Prefers the existing camera-proof corpora; anything missing must be
    collected (same NoisyExpert agent) before its cell can train.

    Returns:
        ``(train_set, holdout_set, missing)`` — dataset directory names
        under ``deepracer_genesis.perception.dataset.DATA_ROOT`` and the
        subset of them whose ``meta.json`` is absent.
    """
    from deepracer_genesis.perception import dataset as ds_mod

    train_set = tuple(f"{t}{DATASET_SUFFIX}" for t in TRAIN_TRACKS)
    holdout_proofs = tuple(f"{t}{DATASET_SUFFIX}" for t in ct.HOLDOUT_TRACKS)
    holdout_drps = tuple(f"{t}{COLLECT_SUFFIX}" for t in ct.HOLDOUT_TRACKS)
    # a holdout track uses its _drp dir once collected, else _proof
    def _pick(proof: str, drp: str) -> str:
        """Return the collected variant of one holdout dataset dir."""
        return drp if (ds_mod.DATA_ROOT / drp / "meta.json").is_file() else proof

    holdout_set = tuple(_pick(p, d) for p, d in zip(holdout_proofs,
                                                    holdout_drps))
    missing = [t for t in train_set + holdout_set
               if not (ds_mod.DATA_ROOT / t / "meta.json").is_file()]
    return train_set, holdout_set, missing


class DRPerceptionDataset(RolloutDataset):
    """Rollout stacks with one condition's offline DR applied on the fly.

    Frames come from the as-rendered cache (parent jitter stays off); the
    condition's transform is sampled per stack with a stream derived from
    (seed, stack index), so a run reproduces regardless of worker order.
    Photometric/background keys are drawn per frame, matching the env,
    which applies ``image_aug`` afresh to every observation.

    Attributes:
        dr: The dict from :func:`offline_aug_config` for this condition.
    """

    def __init__(self, tracks: Sequence[str], dr: dict, *, seed: int = 0,
                 stride: int = STRIDE) -> None:
        """Build the parent cache and install the condition's DR config.

        Args:
            tracks: Dataset directory names to draw stacks from.
            dr: Output of :func:`offline_aug_config` for one condition.
            seed: Base seed; per-stack streams derive from (seed, index).
            stride: Rows between stacked frames (matches train_cnn).
        """
        super().__init__(tracks=tracks, jitter=False, seed=seed,
                         stride=stride)
        self.dr = dr or {}
        latency = int(self.dr.get("latency_steps", 0))
        if latency:
            # An observation delay L ships the stack rows [i-L .. i-L+span]
            # while the supervision target stays the current row i+span:
            # the CNN must extrapolate one car-motion ahead, as deployed.
            d = np.load(self._dir / "index.npz")
            shift = latency * self.stride
            lagged = self.index - shift
            ok = ((lagged >= 0)
                  & (d["env"][lagged] == d["env"][self.index])
                  & (d["episode"][lagged] == d["episode"][self.index])
                  & (d["track_id"][lagged] == d["track_id"][self.index])
                  & (d["step"][self.index] - d["step"][lagged] == shift))
            self.index = self.index[ok]

    def __getitem__(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one DR'd frame stack and the target of its real frame.

        Args:
            n: Index into the valid-stack list.

        Returns:
            A pair ``(frames, target)`` shaped ``(3k, H, W)``/``(C,)``.
        """
        i = int(self.index[n])
        rng = np.random.default_rng([self.seed, n])
        latency = int(self.dr.get("latency_steps", 0))
        rows = [i - latency * self.stride + o * self.stride
                for o in range(self.k)]
        if self.dr.get("frame_drop") and rng.random() < self.dr["frame_drop"]:
            rows[-1] = rows[-2]  # the env repeats the last obs on a drop
        frames = torch.cat([self._frame(r) for r in rows], dim=0)
        h, w = frames.shape[-2:]
        batch = frames.view(self.k, 3, h, w)
        if self.dr.get("image_aug"):
            # image_aug samples with the global torch RNG: fork it so the
            # per-stack draw reproduces on (seed, n) without perturbing the
            # DataLoader's shuffle stream.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed((self.seed * 1_000_003 + n) % 2**31)
                batch = apply_image_aug(batch, self.dr["image_aug"])
        geo = self.dr.get("geometry")
        if geo:
            scale, tx, ty = _sample_geometry(rng, geo)
            batch = _apply_geometry(batch, scale, tx, ty)
        return (batch.reshape(3 * self.k, h, w),
                torch.from_numpy(self.targets[i + (self.k - 1) * self.stride]
                                 .copy()))


def _sample_geometry(rng: np.random.Generator, geo: dict
                     ) -> tuple[float, float, float]:
    """Draw one per-stack geometry state: (scale, tx, ty) in grid units.

    Args:
        rng: The stack's random stream.
        geo: ``{"crop": max fractional crop, "shift_frac": max |offset|}``.

    Returns:
        ``(scale, tx, ty)`` with scale in ``[1-crop, 1]`` and offsets
        bounded so the crop window stays inside the frame.
    """
    crop = float(geo.get("crop", 0.0))
    shift = float(geo.get("shift_frac", 0.0))
    scale = 1.0 - float(rng.random()) * crop
    room = 1.0 - scale
    tx = (float(rng.random()) * 2 - 1) * min(room, shift)
    ty = (float(rng.random()) * 2 - 1) * min(room, shift)
    return scale, tx, ty


def _apply_geometry(batch: torch.Tensor, scale: float, tx: float,
                    ty: float) -> torch.Tensor:
    """Apply one fixed affine crop/shift to every frame of a stack batch.

    Mirrors ``image_aug._crop_resize`` with per-stack-fixed parameters:
    the same window for all k frames, as the env's per-episode camera.

    Args:
        batch: ``(k, 3, H, W)`` float frames in ``[0, 1]``.
        scale: Window scale in ``(0, 1]`` (1 = no crop).
        tx: Horizontal window offset in normalized grid units.
        ty: Vertical window offset in normalized grid units.

    Returns:
        The resampled batch, same shape and range.
    """
    n = batch.shape[0]
    theta = torch.zeros(n, 2, 3, device=batch.device, dtype=batch.dtype)
    theta[:, 0, 0] = scale
    theta[:, 1, 1] = scale
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = torch.nn.functional.affine_grid(theta, batch.shape,
                                           align_corners=False)
    return torch.nn.functional.grid_sample(
        batch, grid, mode="bilinear", padding_mode="border",
        align_corners=False)


def _make_loaders(cond: dr_optimization.Condition, train_set: tuple[str, ...],
                  holdout_set: tuple[str, ...], *, seed: int,
                  smoke: bool) -> tuple[DataLoader, DataLoader,
                                        DRPerceptionDataset]:
    """Build the condition's train loader and the shared val loader.

    Args:
        cond: The condition whose DR goes on the training frames.
        train_set: Dataset dirs for training.
        holdout_set: Dataset dirs for the DR-stripped validation split.
        seed: Run seed (weights init, shuffle, and the per-stack DR).
        smoke: Cap both loaders to a tiny draw for CPU smoke tests.

    Returns:
        ``(train_loader, val_loader, train_ds)``. Workers stay at 0: the
        round favors reproducibility over loader throughput.
    """
    dr = offline_aug_config(cond)
    train_ds = DRPerceptionDataset(train_set, dr, seed=seed)
    if smoke:
        train_ds.index = train_ds.index[:SMOKE_STACKS]
    val_ds = RolloutDataset(tracks=holdout_set, stride=STRIDE)
    if len(val_ds) > VAL_MAX:
        g = torch.Generator().manual_seed(seed)
        val_ds = Subset(val_ds,
                        torch.randperm(len(val_ds), generator=g)[:VAL_MAX]
                        .tolist())
    if smoke:
        val_ds = Subset(val_ds, list(range(min(len(val_ds), SMOKE_STACKS))))
    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=BATCH)
    return train_dl, val_dl, train_ds
