"""A generic training loop.

What it handles so experiment code doesn't have to:
  * the optimizer and learning-rate schedule (stepped once per optimizer step)
  * mixed precision: bf16, or fp16 with dynamic loss scaling
  * gradient accumulation and gradient clipping
  * one validation pass per epoch, with metrics written to a local JSONL file
  * a checkpoint after every epoch, and automatic resume from it
  * best-checkpoint selection on validation, and a single test evaluation at the end
  * divergence detection: a run whose loss becomes NaN/inf stops cleanly and is
    recorded as diverged, because a diverged run is a result, not a crash

Resuming is exact: training N epochs in one go, or stopping after k and resuming,
gives bit-identical weights on the same hardware. Every epoch reseeds the random
generators from (seed, epoch), so a resumed epoch sees the same shuffling and
augmentation it would have seen without the interruption.

The test set is used exactly once per run, after training, on the checkpoint that
scored best on validation. Every choice (the best epoch, and later the best learning
rate) is made on validation data, so the test score stays an unbiased estimate.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import torch

from trainkit.checkpoint import load_checkpoint, save_checkpoint
from trainkit.config import Config, save_config
from trainkit.optim import build_optimizer, build_scheduler
from trainkit.task import Task
from trainkit.utils import (
    autocast_dtype,
    count_parameters,
    epoch_seed,
    resolve_precision,
    seed_everything,
)

RUN_FILES = ("last.pt", "best.pt", "metrics.jsonl", "summary.json")


class Trainer:
    def __init__(self, cfg: Config, task: Task, device: torch.device, resume: bool = True):
        self.cfg = cfg
        self.task = task
        self.device = device
        self.run_dir = Path(cfg.out_dir) / cfg.name / f"seed{cfg.seed}"
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.precision = resolve_precision(cfg.train.precision, device)
        self.amp_dtype = autocast_dtype(self.precision)
        # fp16 needs loss scaling; bf16 and fp32 don't.
        self.scaler = torch.amp.GradScaler(device.type) if self.precision == "fp16" else None

        # Seed before building the model, so the initial weights depend only on cfg.seed.
        seed_everything(cfg.seed)
        self.model = task.build_model().to(device)
        self.optimizer = build_optimizer(self.model, cfg.optim)
        self.train_dl = task.train_loader()
        self.val_dl = task.val_loader()

        self.accum = cfg.train.grad_accum_steps
        limit = cfg.train.limit_train_batches
        n_batches = min(len(self.train_dl), limit) if limit else len(self.train_dl)
        self.steps_per_epoch = n_batches // self.accum  # optimizer steps, not batches
        if self.steps_per_epoch == 0:
            raise ValueError("an epoch has fewer batches than grad_accum_steps")
        self.scheduler = build_scheduler(self.optimizer, cfg.schedule, self.steps_per_epoch, cfg.train.epochs)

        # The validation metric that picks the best checkpoint (loss, lower is better, by default).
        self.monitor = getattr(task, "monitor", "loss")
        self.monitor_mode = getattr(task, "monitor_mode", "min")
        self.best_metric: float | None = None
        self.best_epoch: int | None = None

        self.ckpt_path = self.run_dir / "last.pt"
        self.best_path = self.run_dir / "best.pt"
        self.log_path = self.run_dir / "metrics.jsonl"
        self.summary_path = self.run_dir / "summary.json"
        self.start_epoch = 0
        self.train_time = 0.0
        self.finished = resume and self.summary_path.exists()
        if self.finished:
            return  # nothing to do; fit() returns the saved summary
        if resume and self.ckpt_path.exists():
            self._load_checkpoint()
        else:
            for name in RUN_FILES:  # a fresh run: remove anything left from an earlier one
                (self.run_dir / name).unlink(missing_ok=True)
        save_config(cfg, self.run_dir / "config.yaml")

    def _save_checkpoint(self, epochs_done: int) -> None:
        save_checkpoint(
            self.ckpt_path,
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "scaler": self.scaler.state_dict() if self.scaler else None,
                "epochs_done": epochs_done,
                "train_time": self.train_time,
                "best_metric": self.best_metric,
                "best_epoch": self.best_epoch,
                "config": dataclasses.asdict(self.cfg),
            },
        )

    def _load_checkpoint(self) -> None:
        state = load_checkpoint(self.ckpt_path, self.device)
        if state["config"] != dataclasses.asdict(self.cfg):
            raise ValueError(
                f"the config differs from the one {self.ckpt_path} was trained with; "
                "rerun with the original settings to resume, or start over with --fresh"
            )
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        if self.scaler is not None:
            self.scaler.load_state_dict(state["scaler"])
        self.start_epoch = state["epochs_done"]
        self.train_time = state["train_time"]
        self.best_metric = state["best_metric"]
        self.best_epoch = state["best_epoch"]
        # Drop log rows written after the checkpoint (an epoch that was cut short).
        rows = [r for r in _read_jsonl(self.log_path) if r["epoch"] <= self.start_epoch]
        self.log_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"resumed from {self.ckpt_path} after epoch {self.start_epoch}")

    def _is_better(self, value: float) -> bool:
        if self.best_metric is None:
            return True
        return value > self.best_metric if self.monitor_mode == "max" else value < self.best_metric

    def autocast(self):
        """Run the forward pass in bf16/fp16 where it is safe; a no-op in fp32."""
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype)

    def train_epoch(self) -> dict[str, float]:
        self.model.train()
        clip = self.cfg.optim.grad_clip if self.cfg.optim.grad_clip > 0 else math.inf
        totals: dict[str, float] = defaultdict(float)
        n_total = 0
        grad_norms: list[float] = []
        skipped = 0

        batches = iter(self.train_dl)
        for _ in range(self.steps_per_epoch):
            # Accumulate gradients over several micro-batches, then take one optimizer step.
            for _ in range(self.accum):
                batch = next(batches)
                with self.autocast():
                    loss, metrics = self.task.training_step(self.model, batch, self.device)
                scaled = loss / self.accum  # so the summed gradient is an average, not a sum
                (self.scaler.scale(scaled) if self.scaler else scaled).backward()

                n = metrics.pop("n")
                totals["loss"] += loss.item() * n
                for key, value in metrics.items():
                    totals[key] += float(value) * n
                n_total += n

            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)  # measure and clip the real gradients
            # Returns the norm *before* clipping; with clip = inf it only measures.
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip)
            grad_norms.append(grad_norm.item())

            if self.scaler is not None:
                scale_before = self.scaler.get_scale()
                self.scaler.step(self.optimizer)  # skipped automatically if gradients are inf/nan
                self.scaler.update()
                skipped += int(self.scaler.get_scale() < scale_before)
            else:
                self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.scheduler.step()

        result = {key: value / n_total for key, value in totals.items()}
        result["grad_norm"] = sum(grad_norms) / len(grad_norms)
        if clip < math.inf:
            result["clip_frac"] = sum(g > clip for g in grad_norms) / len(grad_norms)
        if self.scaler is not None:
            result["skipped_steps"] = skipped
        return result

    @torch.no_grad()
    def evaluate(self, loader) -> dict[str, float]:
        self.model.eval()  # BatchNorm uses its running statistics; no dropout
        with self.autocast():
            metrics = self.task.evaluate(self.model, loader, self.device)
        self.model.train()
        return metrics

    def _format_row(self, row: dict) -> str:
        """One readable line per epoch, built from whatever metrics the Task reports."""
        metrics = " | ".join(
            f"{key} {value:.4f}" for key, value in row.items() if key not in ("epoch", "lr", "epoch_time_sec")
        )
        return (
            f"epoch {row['epoch']:3d}/{self.cfg.train.epochs} | {metrics} | "
            f"lr {row['lr']:.5f} | {row['epoch_time_sec']:.1f}s"
        )

    def fit(self) -> dict:
        if self.finished:
            print(f"{self.run_dir} has already finished; pass --fresh to train it again")
            return json.loads(self.summary_path.read_text())

        diverged_at = None
        for epoch in range(self.start_epoch, self.cfg.train.epochs):
            seed = epoch_seed(self.cfg.seed, epoch)
            seed_everything(seed)
            self.task.set_epoch(seed)

            t0 = time.time()
            train = self.train_epoch()
            if not math.isfinite(train["loss"]):
                diverged_at = epoch + 1
                print(f"training diverged in epoch {diverged_at} (loss {train['loss']}); stopping this run")
                break
            val = self.evaluate(self.val_dl)
            row = {
                "epoch": epoch + 1,
                **{f"train/{k}": v for k, v in train.items()},
                **{f"val/{k}": v for k, v in val.items()},
                "lr": self.optimizer.param_groups[0]["lr"],  # learning rate at the end of the epoch
                "epoch_time_sec": time.time() - t0,
            }
            with open(self.log_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(self._format_row(row))
            self.train_time += time.time() - t0

            if self._is_better(val[self.monitor]):
                self.best_metric, self.best_epoch = val[self.monitor], epoch + 1
                save_checkpoint(self.best_path, {"model": self.model.state_dict(), "epoch": epoch + 1})
            self._save_checkpoint(epoch + 1)  # after best.pt, so a resume never loses a best epoch

        return self._finish(diverged_at)

    def _finish(self, diverged_at: int | None) -> dict:
        history = _read_jsonl(self.log_path)
        summary = {
            "name": self.cfg.name,
            "seed": self.cfg.seed,
            "diverged": diverged_at is not None,
            "diverged_at_epoch": diverged_at,
            "epochs_completed": len(history),
            "train_time_sec": self.train_time,
            "n_params": count_parameters(self.model),
            "device": str(self.device),
            "precision": self.precision,
        }
        if history:
            summary.update({f"final_{k}": v for k, v in history[-1].items() if k.startswith("val/")})
        if diverged_at is None and self.best_path.exists():
            best = history[self.best_epoch - 1]
            summary["best_epoch"] = self.best_epoch
            summary.update({f"best_{k}": v for k, v in best.items() if k.startswith("val/")})
            # The one and only use of the test set: the checkpoint chosen on validation.
            self.model.load_state_dict(load_checkpoint(self.best_path, self.device)["model"])
            summary.update({f"test/{k}": v for k, v in self.evaluate(self.task.test_loader()).items()})

        with open(self.summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        if not self.cfg.train.keep_checkpoint:
            # The run is complete, so the resume point and the best weights are no longer needed.
            self.ckpt_path.unlink(missing_ok=True)
            self.best_path.unlink(missing_ok=True)
        return summary


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
