"""Seeding and device selection."""

from __future__ import annotations

import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and every GPU) in one call."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def epoch_seed(seed: int, epoch: int) -> int:
    """A distinct, reproducible seed for each (run seed, epoch) pair.

    Reseeding at the start of every epoch means epoch k always sees the same
    shuffle and augmentations, whatever happened before it. Phase 7 relies on
    this to make a resumed run identical to an uninterrupted one.
    """
    return (seed * 1_000_003 + epoch * 7_919) % 2**31


def resolve_device(name: str = "auto") -> torch.device:
    """Turn "auto" into the best available device; pass anything else through."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
