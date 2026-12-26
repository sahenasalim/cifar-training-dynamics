"""A minimal, generic training loop.

Later phases add mixed precision, checkpointing and richer logging. For now:
fp32, an optimizer and a learning-rate schedule chosen by the config (the schedule
is stepped after every optimizer step), one evaluation on the validation set per
epoch, and metrics written to a local JSONL file.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from trainkit.config import Config, save_config
from trainkit.optim import build_optimizer, build_scheduler
from trainkit.task import Task
from trainkit.utils import count_parameters, epoch_seed, seed_everything


class Trainer:
    def __init__(self, cfg: Config, task: Task, device: torch.device):
        self.cfg = cfg
        self.task = task
        self.device = device
        self.run_dir = Path(cfg.out_dir) / cfg.name / f"seed{cfg.seed}"
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Seed before building the model, so the initial weights depend only on cfg.seed.
        seed_everything(cfg.seed)
        self.model = task.build_model().to(device)
        self.optimizer = build_optimizer(self.model, cfg.optim)
        self.train_dl = task.train_loader()
        self.val_dl = task.val_loader()

        limit = cfg.train.limit_train_batches
        self.steps_per_epoch = min(len(self.train_dl), limit) if limit else len(self.train_dl)
        self.scheduler = build_scheduler(self.optimizer, cfg.schedule, self.steps_per_epoch, cfg.train.epochs)
        save_config(cfg, self.run_dir / "config.yaml")

    def train_epoch(self) -> dict[str, float]:
        self.model.train()
        totals: dict[str, float] = defaultdict(float)
        n_total = 0
        limit = self.cfg.train.limit_train_batches
        for i, batch in enumerate(self.train_dl):
            if limit and i >= limit:
                break
            loss, metrics = self.task.training_step(self.model, batch, self.device)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()  # once per optimizer step, so warmup and decay are smooth

            n = metrics.pop("n")
            totals["loss"] += loss.item() * n
            for key, value in metrics.items():
                totals[key] += float(value) * n
            n_total += n
        return {key: value / n_total for key, value in totals.items()}

    @torch.no_grad()
    def evaluate(self, loader) -> dict[str, float]:
        self.model.eval()  # BatchNorm uses its running statistics; no dropout
        metrics = self.task.evaluate(self.model, loader, self.device)
        self.model.train()
        return metrics

    def fit(self) -> dict:
        history = []
        start = time.time()
        log_path = self.run_dir / "metrics.jsonl"
        log_path.unlink(missing_ok=True)

        for epoch in range(self.cfg.train.epochs):
            seed = epoch_seed(self.cfg.seed, epoch)
            seed_everything(seed)
            self.task.set_epoch(seed)

            t0 = time.time()
            train = self.train_epoch()
            val = self.evaluate(self.val_dl)
            row = {
                "epoch": epoch + 1,
                **{f"train/{k}": v for k, v in train.items()},
                **{f"val/{k}": v for k, v in val.items()},
                "lr": self.optimizer.param_groups[0]["lr"],  # learning rate at the end of the epoch
                "epoch_time_sec": time.time() - t0,
            }
            history.append(row)
            with open(log_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(
                f"epoch {row['epoch']:3d}/{self.cfg.train.epochs} | "
                f"train loss {row['train/loss']:.4f} acc {row['train/acc']:.4f} | "
                f"val loss {row['val/loss']:.4f} acc {row['val/acc']:.4f} | "
                f"lr {row['lr']:.5f} | {row['epoch_time_sec']:.1f}s"
            )

        summary = {
            "name": self.cfg.name,
            "seed": self.cfg.seed,
            "final_val/acc": history[-1]["val/acc"],
            "final_val/loss": history[-1]["val/loss"],
            "train_time_sec": time.time() - start,
            "n_params": count_parameters(self.model),
            "device": str(self.device),
        }
        with open(self.run_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        return summary
