"""Image classification on CIFAR-10, as a Task for the generic Trainer."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from cifar.data import CifarData
from cifar.models import build_model
from trainkit.config import Config


class CifarTask:
    def __init__(self, cfg: Config, pin_memory: bool = False):
        self.cfg = cfg
        self.data = CifarData(cfg.data, pin_memory=pin_memory)

    def build_model(self) -> nn.Module:
        return build_model(self.cfg.model)

    def train_loader(self):
        return self.data.train_loader()

    def val_loader(self):
        return self.data.val_loader()

    def test_loader(self):
        return self.data.test_loader()

    def set_epoch(self, seed: int) -> None:
        self.data.set_epoch_seed(seed)

    def training_step(self, model: nn.Module, batch, device: torch.device):
        x, y = batch
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
        return loss, {"acc": acc.detach(), "n": y.numel()}

    @torch.no_grad()
    def evaluate(self, model: nn.Module, loader, device: torch.device) -> dict[str, float]:
        total_loss, correct, n = 0.0, 0, 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            total_loss += F.cross_entropy(logits, y, reduction="sum").item()
            correct += (logits.argmax(dim=1) == y).sum().item()
            n += y.numel()
        return {"loss": total_loss / n, "acc": correct / n}
