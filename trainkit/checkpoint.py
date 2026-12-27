"""Saving and loading the full training state, so a stopped run can continue exactly."""

from __future__ import annotations

import os
from pathlib import Path

import torch


def save_checkpoint(path: str | Path, state: dict) -> None:
    """Save `state` atomically: write to a temporary file, then rename it.

    The rename is a single filesystem operation, so a crash or a Colab disconnect in
    the middle of saving leaves the previous checkpoint intact instead of a corrupt one.
    """
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> dict:
    # weights_only=True only unpickles tensors and plain Python containers, so a
    # tampered checkpoint file can't run arbitrary code when it's loaded.
    return torch.load(path, map_location=device, weights_only=True)
