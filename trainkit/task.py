"""The interface between the generic Trainer and a specific problem.

The Trainer owns the optimization loop. A Task owns everything specific to one
problem: the data, the model, the loss and the metrics. Image classification
here, and language modelling (GPT) or contrastive training (CLIP) later, differ
only in their Task, so the Trainer can be reused as it is.
"""

from __future__ import annotations

from typing import Any, Protocol

import torch
from torch import nn
from torch.utils.data import DataLoader


class Task(Protocol):
    # The validation metric that selects the best checkpoint, and whether higher or lower
    # is better. A Task without these is monitored on its loss (lower is better).
    monitor: str
    monitor_mode: str  # "max" or "min"

    def build_model(self) -> nn.Module: ...

    def train_loader(self) -> DataLoader: ...

    def val_loader(self) -> DataLoader: ...

    def test_loader(self) -> DataLoader: ...

    def set_epoch(self, seed: int) -> None:
        """Reseed anything random in the data pipeline at the start of an epoch."""

    def training_step(self, model: nn.Module, batch: Any, device: torch.device) -> tuple[torch.Tensor, dict]:
        """Return (loss, metrics). `metrics` must include "n", the number of examples in the batch."""

    def evaluate(self, model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
        """Return metrics averaged over a full pass of `loader`. Called with the model in eval mode."""
