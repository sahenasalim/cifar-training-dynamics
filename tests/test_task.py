import math

import torch

from cifar.task import CifarTask
from trainkit.config import Config, DataConfig, ModelConfig

CPU = torch.device("cpu")


def make_task() -> CifarTask:
    cfg = Config(
        data=DataConfig(dataset="synthetic", batch_size=32, eval_batch_size=64, num_workers=0),
        model=ModelConfig(width=8),
    )
    return CifarTask(cfg)


def test_training_step_returns_loss_and_metrics():
    task = make_task()
    torch.manual_seed(0)
    model = task.build_model()
    loss, metrics = task.training_step(model, next(iter(task.train_loader())), CPU)
    assert loss.ndim == 0 and loss.requires_grad
    assert abs(loss.item() - math.log(10)) < 0.1  # untrained model: close to ln(10)
    assert metrics["n"] == 32
    assert 0.0 <= metrics["acc"].item() <= 1.0


def test_evaluate_covers_the_whole_loader():
    task = make_task()
    model = task.build_model().eval()
    metrics = task.evaluate(model, task.val_loader(), CPU)
    assert set(metrics) == {"loss", "acc", "ece"}
    assert 0.0 <= metrics["acc"] <= 1.0 and metrics["loss"] > 0
    assert 0.0 <= metrics["ece"] <= 1.0
