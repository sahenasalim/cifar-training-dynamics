import json

import pytest
import torch

from cifar.task import CifarTask
from trainkit.config import Config, DataConfig, ModelConfig, OptimConfig, TrainConfig
from trainkit.trainer import Trainer

CPU = torch.device("cpu")


def small_config(tmp_path, **train) -> Config:
    return Config(
        name="test",
        out_dir=str(tmp_path),
        data=DataConfig(dataset="synthetic", batch_size=32, eval_batch_size=128, num_workers=0),
        model=ModelConfig(width=8),
        optim=OptimConfig(lr=0.05),
        train=TrainConfig(device="cpu", **train),
    )


def test_model_can_overfit_one_batch_with_random_labels(tmp_path):
    # The classic training-loop sanity check: a model that can't memorize one small
    # batch, even with random labels, has a bug in the loss, the gradients or the update.
    cfg = small_config(tmp_path)
    task = CifarTask(cfg)
    torch.manual_seed(0)
    model = task.build_model()
    x, _ = next(iter(task.train_loader()))
    y = torch.randint(0, 10, (x.shape[0],))  # random labels: only memorization can fit them
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(150):
        loss, metrics = task.training_step(model, (x, y), CPU)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.05
    assert metrics["acc"].item() == 1.0


def test_fit_learns_and_writes_run_files(tmp_path):
    cfg = small_config(tmp_path, epochs=3)
    summary = Trainer(cfg, CifarTask(cfg), CPU).fit()

    run_dir = tmp_path / "test" / "seed0"
    assert (run_dir / "config.yaml").exists()
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in rows] == [1, 2, 3]
    assert rows[-1]["train/loss"] < rows[0]["train/loss"]
    assert summary["final_val/acc"] > 0.5  # well above the 10% of random guessing
    assert json.loads((run_dir / "summary.json").read_text()) == summary


def test_same_seed_gives_identical_runs(tmp_path):
    cfg_a = small_config(tmp_path / "a", epochs=1, limit_train_batches=5)
    cfg_b = small_config(tmp_path / "b", epochs=1, limit_train_batches=5)
    a = Trainer(cfg_a, CifarTask(cfg_a), CPU)
    b = Trainer(cfg_b, CifarTask(cfg_b), CPU)
    a.fit()
    b.fit()
    for pa, pb in zip(a.model.parameters(), b.model.parameters(), strict=True):
        assert torch.equal(pa, pb)


def test_limit_train_batches(tmp_path):
    cfg = small_config(tmp_path, epochs=1, limit_train_batches=2)
    trainer = Trainer(cfg, CifarTask(cfg), CPU)
    calls = 0
    step = trainer.task.training_step

    def counting_step(*args):
        nonlocal calls
        calls += 1
        return step(*args)

    trainer.task.training_step = counting_step
    trainer.fit()
    assert calls == 2


def test_learning_rate_follows_the_schedule(tmp_path):
    cfg = small_config(tmp_path, epochs=3)
    cfg.schedule.name = "cosine"
    cfg.schedule.warmup_epochs = 1
    trainer = Trainer(cfg, CifarTask(cfg), CPU)
    trainer.fit()
    rows = [json.loads(line) for line in (trainer.run_dir / "metrics.jsonl").read_text().splitlines()]
    lrs = [r["lr"] for r in rows]
    assert lrs[0] == pytest.approx(cfg.optim.lr, rel=0.05)  # end of the warmup epoch: full rate
    assert lrs[1] < lrs[0]  # then it decays
    assert lrs[2] == pytest.approx(0.0, abs=1e-6)  # and reaches zero at the end


def test_constant_schedule_keeps_the_learning_rate(tmp_path):
    cfg = small_config(tmp_path, epochs=2)
    cfg.schedule.name = "constant"
    trainer = Trainer(cfg, CifarTask(cfg), CPU)
    trainer.fit()
    assert trainer.optimizer.param_groups[0]["lr"] == cfg.optim.lr
