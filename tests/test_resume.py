import json

import pytest
import torch

from cifar.task import CifarTask
from trainkit.config import Config, DataConfig, ModelConfig, ScheduleConfig, TrainConfig
from trainkit.trainer import Trainer

CPU = torch.device("cpu")


def config(out_dir, **train) -> Config:
    return Config(
        name="run",
        out_dir=str(out_dir),
        data=DataConfig(dataset="synthetic", batch_size=32, eval_batch_size=128, num_workers=0),
        model=ModelConfig(width=8),
        schedule=ScheduleConfig(name="cosine", warmup_epochs=1),
        train=TrainConfig(device="cpu", epochs=4, limit_train_batches=6, **train),
    )


def trainer(cfg, resume=True) -> Trainer:
    return Trainer(cfg, CifarTask(cfg), CPU, resume=resume)


class Interrupted(Exception):
    pass


def run_until_interrupted(cfg, stop_during_epoch: int) -> None:
    """Train, but crash during the given epoch, like a Colab disconnect."""
    t = trainer(cfg)
    original = t.evaluate
    calls = 0

    def evaluate_then_crash(loader):
        nonlocal calls
        calls += 1
        if calls == stop_during_epoch:
            raise Interrupted
        return original(loader)

    t.evaluate = evaluate_then_crash
    with pytest.raises(Interrupted):
        t.fit()


def read_rows(cfg):
    path = cfg.out_dir + "/run/seed0/metrics.jsonl"
    return [json.loads(line) for line in open(path).read().splitlines()]


def test_resumed_run_matches_an_uninterrupted_one_exactly(tmp_path):
    straight_cfg = config(tmp_path / "straight", keep_checkpoint=True)
    straight = trainer(straight_cfg)
    straight.fit()

    resumed_cfg = config(tmp_path / "resumed", keep_checkpoint=True)
    run_until_interrupted(resumed_cfg, stop_during_epoch=3)  # epochs 1-2 saved, epoch 3 lost
    resumed = trainer(resumed_cfg)
    assert resumed.start_epoch == 2
    resumed.fit()

    for a, b in zip(straight.model.parameters(), resumed.model.parameters(), strict=True):
        assert torch.equal(a, b)  # bit-identical, not just close
    straight_rows, resumed_rows = read_rows(straight_cfg), read_rows(resumed_cfg)
    assert [r["epoch"] for r in resumed_rows] == [1, 2, 3, 4]  # no gaps, no duplicates
    for a, b in zip(straight_rows, resumed_rows, strict=True):
        assert a["val/acc"] == b["val/acc"] and a["lr"] == b["lr"]


def test_finished_run_is_skipped(tmp_path):
    cfg = config(tmp_path)
    summary = trainer(cfg).fit()
    again = trainer(cfg)
    assert again.finished
    assert again.fit() == summary
    assert len(read_rows(cfg)) == 4  # nothing was trained again


def test_fresh_run_starts_over(tmp_path):
    cfg = config(tmp_path, keep_checkpoint=True)
    run_until_interrupted(cfg, stop_during_epoch=3)
    fresh = trainer(cfg, resume=False)
    assert fresh.start_epoch == 0
    assert not (tmp_path / "run" / "seed0" / "metrics.jsonl").exists()


def test_checkpoint_is_deleted_when_the_run_finishes(tmp_path):
    cfg = config(tmp_path)
    trainer(cfg).fit()
    run_dir = tmp_path / "run" / "seed0"
    assert not (run_dir / "last.pt").exists()
    assert (run_dir / "summary.json").exists()


def test_keep_checkpoint_keeps_it(tmp_path):
    cfg = config(tmp_path, keep_checkpoint=True)
    trainer(cfg).fit()
    assert (tmp_path / "run" / "seed0" / "last.pt").exists()


def test_resuming_with_a_different_config_is_refused(tmp_path):
    cfg = config(tmp_path)
    run_until_interrupted(cfg, stop_during_epoch=3)
    cfg.optim.lr = 0.05  # e.g. someone edited the command between attempts
    with pytest.raises(ValueError, match="config differs"):
        trainer(cfg)
