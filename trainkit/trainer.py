"""A generic training loop.

What it handles so experiment code doesn't have to:
  * the optimizer and learning-rate schedule (stepped once per optimizer step)
  * mixed precision: bf16, or fp16 with dynamic loss scaling
  * gradient accumulation and gradient clipping
  * one validation pass per epoch, with metrics written to a local JSONL file

Later phases add checkpointing, W&B logging and final test evaluation.
"""

from __future__ import annotations

import contextlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import torch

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


class Trainer:
    def __init__(self, cfg: Config, task: Task, device: torch.device):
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
        save_config(cfg, self.run_dir / "config.yaml")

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
            print(self._format_row(row))

        summary = {
            "name": self.cfg.name,
            "seed": self.cfg.seed,
            "final_val/acc": history[-1]["val/acc"],
            "final_val/loss": history[-1]["val/loss"],
            "train_time_sec": time.time() - start,
            "n_params": count_parameters(self.model),
            "device": str(self.device),
            "precision": self.precision,
        }
        with open(self.run_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        return summary
