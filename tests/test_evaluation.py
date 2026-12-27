import json

import pytest
import torch

from cifar.task import CifarTask
from trainkit.config import Config, DataConfig, ModelConfig, OptimConfig, ScheduleConfig, TrainConfig
from trainkit.trainer import Trainer

CPU = torch.device("cpu")


def config(out_dir, lr=0.05, **train) -> Config:
    return Config(
        name="run",
        out_dir=str(out_dir),
        data=DataConfig(dataset="synthetic", batch_size=32, eval_batch_size=128, num_workers=0),
        model=ModelConfig(width=8),
        optim=OptimConfig(lr=lr),
        schedule=ScheduleConfig(name="constant"),
        train=TrainConfig(device="cpu", epochs=4, limit_train_batches=6, **train),
    )


def make_trainer(cfg, resume=True) -> Trainer:
    return Trainer(cfg, CifarTask(cfg), CPU, resume=resume)


def rows(trainer):
    return [json.loads(line) for line in trainer.log_path.read_text().splitlines()]


def test_best_epoch_is_chosen_on_validation(tmp_path):
    trainer = make_trainer(config(tmp_path))
    summary = trainer.fit()
    val_accs = [r["val/acc"] for r in rows(trainer)]
    best = max(range(len(val_accs)), key=lambda i: val_accs[i])  # first epoch with the top score
    assert summary["best_epoch"] == best + 1
    assert summary["best_val/acc"] == val_accs[best]
    assert summary["final_val/acc"] == val_accs[-1]
    assert {"test/acc", "test/loss", "test/ece"} <= set(summary)


def test_test_set_is_evaluated_exactly_once(tmp_path):
    trainer = make_trainer(config(tmp_path))
    loaders = []
    original = trainer.evaluate

    def recording_evaluate(loader):
        loaders.append(loader)
        return original(loader)

    trainer.evaluate = recording_evaluate
    trainer.fit()
    test_set = trainer.task.data.test_set
    assert sum(loader.dataset is test_set for loader in loaders) == 1
    assert loaders[-1].dataset is test_set  # and only after training is over


def test_test_score_comes_from_the_best_checkpoint(tmp_path):
    trainer = make_trainer(config(tmp_path, keep_checkpoint=True))
    summary = trainer.fit()
    best = torch.load(trainer.best_path, weights_only=True)
    assert best["epoch"] == summary["best_epoch"]
    for name, value in trainer.model.state_dict().items():
        assert torch.equal(value, best["model"][name])  # the model was reloaded from best.pt


def test_best_checkpoint_is_deleted_unless_kept(tmp_path):
    trainer = make_trainer(config(tmp_path))
    trainer.fit()
    assert not trainer.best_path.exists()


def test_divergence_ends_the_run_cleanly(tmp_path):
    trainer = make_trainer(config(tmp_path, lr=1e6))  # absurd learning rate
    summary = trainer.fit()
    assert summary["diverged"] is True
    assert summary["epochs_completed"] < 4
    assert "test/acc" not in summary  # a diverged run gets no test score
    assert json.loads(trainer.summary_path.read_text())["diverged"] is True


def test_resume_keeps_the_best_epoch(tmp_path):
    straight = make_trainer(config(tmp_path / "straight"))
    expected = straight.fit()

    cfg = config(tmp_path / "resumed")
    interrupted = make_trainer(cfg)
    calls = 0
    original = interrupted.evaluate

    def crash_in_epoch_3(loader):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise KeyboardInterrupt
        return original(loader)

    interrupted.evaluate = crash_in_epoch_3
    with pytest.raises(KeyboardInterrupt):
        interrupted.fit()
    resumed = make_trainer(cfg).fit()
    assert resumed["best_epoch"] == expected["best_epoch"]
    assert resumed["test/acc"] == expected["test/acc"]
