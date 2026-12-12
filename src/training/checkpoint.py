"""Checkpoint saving and loading for CycleGAN training and resumption."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler


def save_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    optimizer_g: Optimizer,
    optimizer_d: Optimizer,
    scheduler_g: LRScheduler,
    scheduler_d: LRScheduler,
    epoch: int,
    global_step: int,
    metrics_history: list[dict[str, Any]] | None = None,
    rng_state: dict[str, Any] | None = None,
    image_pools: dict[str, Any] | None = None,
) -> Path:
    """Persist full CycleGAN training state to disk atomically."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "epoch": epoch,
        "global_step": global_step,
        "model_state_dict": model.state_dict(),
        "optimizer_g_state_dict": optimizer_g.state_dict(),
        "optimizer_d_state_dict": optimizer_d.state_dict(),
        "scheduler_g_state_dict": scheduler_g.state_dict(),
        "scheduler_d_state_dict": scheduler_d.state_dict(),
        "metrics_history": metrics_history or [],
    }
    if rng_state is not None:
        payload["rng_state"] = rng_state
    if image_pools is not None:
        payload["image_pools"] = image_pools

    tmp_path = checkpoint_path.with_name(f"{checkpoint_path.name}.tmp.{os.getpid()}")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, checkpoint_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return checkpoint_path


def load_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    optimizer_g: Optimizer | None = None,
    optimizer_d: Optimizer | None = None,
    scheduler_g: LRScheduler | None = None,
    scheduler_d: LRScheduler | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Restore CycleGAN model, optimizer, and scheduler state from a checkpoint."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    payload = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])

    if optimizer_g is not None and "optimizer_g_state_dict" in payload:
        optimizer_g.load_state_dict(payload["optimizer_g_state_dict"])
    if optimizer_d is not None and "optimizer_d_state_dict" in payload:
        optimizer_d.load_state_dict(payload["optimizer_d_state_dict"])
    if scheduler_g is not None and "scheduler_g_state_dict" in payload:
        scheduler_g.load_state_dict(payload["scheduler_g_state_dict"])
    if scheduler_d is not None and "scheduler_d_state_dict" in payload:
        scheduler_d.load_state_dict(payload["scheduler_d_state_dict"])

    return payload
