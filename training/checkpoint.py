"""Checkpoint save / load (atomic, resume-safe, Drive friendly)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from utils.env import get_rng_state, set_rng_state

FORMAT_VERSION = 1


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    cfg: Dict[str, Any],
    *,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    scaler: Optional[Any] = None,
    state: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
    include_optimizer: bool = True,
    include_rng: bool = True,
) -> Path:
    """Write a checkpoint atomically (tmp file + ``os.replace``).

    ``include_optimizer=False`` produces a weights-only checkpoint (used for
    ``best.pt``): much smaller, faster to copy to Google Drive, and enough for
    final evaluation.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "model": model.state_dict(),
        "config": cfg,
        "state": dict(state or {}),
        "extra": dict(extra or {}),
        "has_optimizer": bool(include_optimizer and optimizer is not None),
    }
    if include_optimizer and optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if include_optimizer and scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    if include_optimizer and scaler is not None:
        payload["scaler"] = scaler.state_dict()
    if include_rng:
        payload["rng"] = get_rng_state()

    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    *,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    scaler: Optional[Any] = None,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
    restore_rng: bool = True,
) -> Dict[str, Any]:
    """Load a checkpoint into ``model`` (+ optimizer/scheduler/scaler if given).

    Returns the checkpoint dict (``state``/``config``/``extra`` are the useful
    keys).  Works for weights-only checkpoints too.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise ValueError(f"{path} is not a checkpoint produced by this project")

    model.load_state_dict(ckpt["model"], strict=strict)
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])
    if restore_rng:
        set_rng_state(ckpt.get("rng"))
    return ckpt


def checkpoint_metadata(path: str | Path) -> Dict[str, Any]:
    """Cheap-ish metadata read (loads on CPU) for reporting."""
    path = Path(path)
    if not path.exists():
        return {}
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return {
        "state": ckpt.get("state", {}),
        "has_optimizer": ckpt.get("has_optimizer", False),
        "size_mb": round(path.stat().st_size / 2**20, 2),
    }


def prune_checkpoints(directory: str | Path, keep: int = 2) -> None:
    """Keep only the newest ``keep`` epoch checkpoints in ``directory``."""
    directory = Path(directory)
    if keep < 0 or not directory.exists():
        return
    files = sorted(directory.glob("epoch_*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    for stale in files[keep:]:
        try:
            stale.unlink()
        except OSError:
            pass
