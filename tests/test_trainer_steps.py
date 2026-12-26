"""Gradient accumulation, clipping and bf16, tested with a tiny linear task.

The tiny task also shows that the Trainer works with any Task, not just CIFAR.
"""

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from trainkit.config import Config, DataConfig, OptimConfig, ScheduleConfig, TrainConfig
from trainkit.trainer import Trainer

CPU = torch.device("cpu")


class TinyTask:
    """Linear regression on fixed random data, with no BatchNorm and no shuffling."""

    def __init__(self, batch_size: int):
        g = torch.Generator().manual_seed(0)
        self.x = torch.randn(64, 8, generator=g)
        self.y = self.x @ torch.randn(8, 1, generator=g)
        self.batch_size = batch_size

    def build_model(self):
        return nn.Linear(8, 1)

    def train_loader(self):
        return DataLoader(TensorDataset(self.x, self.y), batch_size=self.batch_size, shuffle=False)

    def val_loader(self):
        return DataLoader(TensorDataset(self.x, self.y), batch_size=64)

    def test_loader(self):
        return self.val_loader()

    def set_epoch(self, seed):
        pass

    def training_step(self, model, batch, device):
        x, y = batch
        return F.mse_loss(model(x), y), {"n": len(y)}

    def evaluate(self, model, loader, device):
        x, y = next(iter(loader))
        return {"loss": F.mse_loss(model(x).float(), y).item(), "acc": 0.0}


def make_trainer(tmp_path, batch_size=32, accum=1, clip=0.0, precision="fp32", epochs=1):
    cfg = Config(
        out_dir=str(tmp_path),
        data=DataConfig(batch_size=batch_size),
        optim=OptimConfig(name="sgd", lr=0.1, momentum=0.0, weight_decay=0.0, grad_clip=clip),
        schedule=ScheduleConfig(name="constant"),
        train=TrainConfig(epochs=epochs, device="cpu", precision=precision, grad_accum_steps=accum),
    )
    return Trainer(cfg, TinyTask(batch_size), CPU)


def test_accumulation_matches_a_bigger_batch(tmp_path):
    # Two micro-batches of 16 with accumulation should take the same steps as batches
    # of 32. (Without BatchNorm: BatchNorm statistics depend on the micro-batch size.)
    big = make_trainer(tmp_path / "big", batch_size=32, accum=1)
    small = make_trainer(tmp_path / "small", batch_size=16, accum=2)
    assert big.steps_per_epoch == small.steps_per_epoch == 2
    big.fit()
    small.fit()
    for a, b in zip(big.model.parameters(), small.model.parameters(), strict=True):
        assert torch.allclose(a, b, atol=1e-6)


def test_clipping_limits_the_step_size(tmp_path):
    trainer = make_trainer(tmp_path, clip=1e-3)
    before = [p.detach().clone() for p in trainer.model.parameters()]
    metrics = trainer.train_epoch()
    after = list(trainer.model.parameters())
    change = torch.sqrt(sum(((a - b) ** 2).sum() for a, b in zip(after, before, strict=True)))
    # SGD without momentum: each step moves the weights by at most lr * clip.
    assert change <= 0.1 * 1e-3 * trainer.steps_per_epoch + 1e-7
    assert metrics["grad_norm"] > 1e-3 and metrics["clip_frac"] == 1.0


def test_grad_norm_is_logged_without_clipping(tmp_path):
    metrics = make_trainer(tmp_path).train_epoch()
    assert metrics["grad_norm"] > 0 and "clip_frac" not in metrics


def test_bf16_training_runs_and_learns(tmp_path):
    trainer = make_trainer(tmp_path, batch_size=16, precision="bf16", epochs=5)
    first = trainer.evaluate(trainer.val_dl)["loss"]
    summary = trainer.fit()
    assert summary["precision"] == "bf16"
    assert summary["final_val/loss"] < first


def test_accumulation_needs_enough_batches(tmp_path):
    with pytest.raises(ValueError):
        make_trainer(tmp_path, batch_size=64, accum=2)  # one batch per epoch, two needed
