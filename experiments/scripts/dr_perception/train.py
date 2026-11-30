"""The supervised retrain: genesis train_cnn with a condition's DR applied.

``train_condition`` reruns the stock ``PerceptionCNN`` recipe (Adam,
cosine, MSE, best-by-val checkpoint) on a condition's offline-DR'd
frames and ``evaluate_rmse`` scores the result per channel on
DR-stripped holdout.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
from deepracer_genesis.perception.model import (
    CHANNEL_NAMES,
    SIGMA,
    PerceptionCNN,
    save_checkpoint,
)
from torch import nn
from torch.utils.data import DataLoader

from experiments import dr_optimization

from .augment import _make_loaders, offline_aug_config
from .config import BATCH, EPOCHS, LR, WEIGHT_DECAY, _facade
from .groups import background_bank_ready


def _blocked(cond: dr_optimization.Condition, seed: int,
             reason: str) -> dict:
    """The blocked-outcome record for one un-runnable cell.

    Args:
        cond: The condition that cannot train.
        seed: The intended seed.
        reason: Human-readable blocker (empty BG bank or uncollected
            rollout dirs).

    Returns:
        A JSON-able ``status="blocked"`` dict, shaped like the record
        the single-module round wrote.
    """
    return {"condition": cond.name, "seed": seed, "status": "blocked",
            "reason": reason}


def _train_epochs(net: nn.Module, train_dl: DataLoader,
                  val_dl: DataLoader, loss_fn: nn.Module,
                  opt: torch.optim.Optimizer,
                  sched: torch.optim.lr_scheduler.LRScheduler,
                  dev: torch.device, epochs: int) -> tuple[float, dict | None]:
    """Run the epoch loop, keeping the best-by-val-mse state snapshot.

    Args:
        net: The CNN under training.
        train_dl: DR'd training loader.
        val_dl: DR-stripped holdout loader (best-model selection).
        loss_fn: MSE head loss.
        opt: Adam optimizer stepped per batch.
        sched: Cosine scheduler stepped once per epoch.
        dev: Training device.
        epochs: Epochs to run (1 under smoke).

    Returns:
        ``(best_val_mse, best_state)`` with ``best_state`` a CPU-clone
        state dict of the best-scoring epoch, None if the loop never
        completed one pass.
    """
    best = float("inf")
    best_state = None
    for _ in range(epochs):
        net.train()
        total, seen = 0.0, 0
        for frames, target in train_dl:
            frames, target = frames.to(dev), target.to(dev)
            loss = loss_fn(net(frames), target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * len(frames)
            seen += len(frames)
        val_mse = _val_mse(net, val_dl, loss_fn, dev)
        sched.step()
        if val_mse < best:
            best, best_state = val_mse, {k: v.detach().cpu().clone()
                                         for k, v in net.state_dict().items()}
    return best, best_state


def _record(cond: dr_optimization.Condition, seed: int, run_dir: Path,
            dr: dict, epochs: int, train_stacks: int, best: float,
            rmse: dict) -> dict:
    """Assemble the ``perception_record.json`` payload for a finished run.

    Args:
        cond: The trained condition.
        seed: The run seed.
        run_dir: ``<root>/<condition>/seed<seed>``.
        dr: The condition's resolved offline DR.
        epochs: Epochs actually run.
        train_stacks: Training stacks after the DR index filter.
        best: Best validation MSE seen.
        rmse: The :func:`evaluate_rmse` block for the holdout frames.

    Returns:
        The JSON-able record dict; ``holdout`` stays empty until the
        closed-loop pass merges its metrics in.
    """
    return {"variant": cond.name, "condition": cond.name, "seed": seed,
            "groups": list(cond.groups), "status": "done",
            "run_dir": str(run_dir),
            "checkpoint": str(run_dir / "model.pt"),
            "epochs": epochs, "train_stacks": train_stacks,
            "best_val_mse": best, "dr": {
                "image_aug_keys": sorted(dr["image_aug"]),
                "geometry": dr["geometry"],
                "latency_steps": dr["latency_steps"],
                "frame_drop": dr["frame_drop"],
                "uncovered": list(dr["uncovered"])},
            "holdout": {}, **rmse}


def train_condition(cond: dr_optimization.Condition, seed: int, *, root: str,
                    epochs: int = EPOCHS, smoke: bool = False,
                    device: str | None = None) -> dict:
    """Retrain the perception CNN under one condition's offline DR.

    Mirrors genesis ``experiments/perception/train_cnn.py`` (Adam, cosine,
    MSE, best-by-val checkpoint) with the condition's DR on the training
    frames and the stock as-rendered holdout frames as validation. Writes
    ``<root>/<condition>/seed<seed>/{model.pt,perception_record.json}`` and
    skips work when the record already exists.

    Args:
        cond: A condition from :func:`perception_matrix`.
        seed: The training seed.
        root: Runs root, e.g. ``runs/dr_perception``.
        epochs: Epochs per training run.
        smoke: Tiny CPU pass (few stacks, one epoch) for plumbing checks.
        device: Torch device string; None picks cuda if available.

    Returns:
        The outcome dict (also the written record): status plus the RMSE
        block; ``status="blocked"`` when the BG-20k bank is missing or a
        dataset dir was never collected.
    """
    run_dir = Path(root) / cond.name / f"seed{seed}"
    record_path = run_dir / "perception_record.json"
    if record_path.is_file():
        return {**json.loads(record_path.read_text()),
                "status": "skipped", "run_dir": str(run_dir)}
    dr = offline_aug_config(cond)
    if "background" in cond.groups and not background_bank_ready():
        return _blocked(cond, seed,
                        f"BG-20k bank empty or missing "
                        f"({dr_optimization.BACKGROUND_BANK}); set "
                        f"DR_BACKGROUND_BANK to the leaf image dir")
    # resolve through the facade: callers/tests patch the round's track
    # mapper on dr_perception itself (pre-split single-module semantics).
    train_set, holdout_set, missing = _facade().resolve_dataset_tracks()
    if missing:
        return _blocked(cond, seed,
                        f"rollout dirs not collected under "
                        f"{os.environ.get('DEEPRACER_DATA_ROOT', 'data')}: "
                        f"{missing}")
    torch.manual_seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available()
                                  else "cpu"))
    train_dl, val_dl, train_ds = _make_loaders(cond, train_set, holdout_set,
                                               seed=seed, smoke=smoke)
    net = PerceptionCNN().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=LR,
                           weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=1 if smoke else epochs)
    loss_fn = nn.MSELoss()
    epochs = 1 if smoke else epochs
    best, best_state = _train_epochs(net, train_dl, val_dl, loss_fn, opt,
                                     sched, dev, epochs)
    if best_state is not None:
        net.load_state_dict(best_state)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_checkpoint(net, run_dir / "model.pt",
                    frame_interval_s=train_ds.frame_interval_s)
    rmse = evaluate_rmse(net, DataLoader(val_dl.dataset, batch_size=BATCH),
                         device=dev)
    record = _record(cond, seed, run_dir, dr, epochs, len(train_ds), best,
                     rmse)
    record_path.write_text(json.dumps(record, indent=2))
    return record


def evaluate_rmse(net: nn.Module, loader: DataLoader, *,
                  device: torch.device | None = None) -> dict:
    """Score a CNN on DR-stripped holdout frames, per prediction channel.

    Args:
        net: The network to score (set to eval mode by this call).
        loader: Holdout loader; frames as rendered, no jitter, no DR.
        device: Device the network sits on; None means CPU.

    Returns:
        ``{"rmse_channels": {name: rmse}, "rmse_mean": float,
        "normalized_mse": float}`` — the last is the per-target MSE scaled
        by the stock network's SIGMA^2 (camera-proof yardstick; 1.0 = stock).
    """
    net.eval()
    dev = device or torch.device("cpu")
    sq_sum = torch.zeros(len(CHANNEL_NAMES))
    seen = 0
    with torch.no_grad():
        for frames, target in loader:
            pred = net(frames.to(dev)).detach().cpu()
            sq_sum += ((pred - target) ** 2).sum(dim=0)
            seen += len(frames)
    mse = (sq_sum / max(seen, 1)).numpy()
    rmse = np.sqrt(mse)
    norm = float(np.mean(mse[:len(SIGMA)] / np.square(SIGMA[:len(mse)])))
    return {"rmse_channels": {c: float(r) for c, r in
                              zip(CHANNEL_NAMES, rmse)},
            "rmse_mean": float(rmse.mean()), "normalized_mse": norm}


def _val_mse(net: nn.Module, loader: DataLoader, loss_fn: nn.Module,
             device: torch.device) -> float:
    """Sample-weighted mean validation loss, restoring train mode after.

    Args:
        net: The network under evaluation.
        loader: Holdout batches (DR-stripped frames as rendered).
        loss_fn: Loss to average.
        device: Device to move batches to.

    Returns:
        The mean loss over the loader.
    """
    was_training = net.training
    net.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for frames, target in loader:
            total += float(loss_fn(net(frames.to(device)),
                                   target.to(device))) * len(frames)
            n += len(frames)
    if was_training:
        net.train()
    return total / max(n, 1)
