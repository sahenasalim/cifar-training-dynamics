"""Optimizers, parameter groups and learning-rate schedules."""

from __future__ import annotations

import math

import torch
from torch import nn

from trainkit.config import OptimConfig, ScheduleConfig

OPTIMIZERS = ("sgd", "adamw", "adam_l2")


def param_groups(model: nn.Module, weight_decay: float, decay_norm_and_bias: bool) -> list[dict]:
    """Split parameters into a group with weight decay and a group without.

    Biases and normalization scales/shifts are 1-D. Decaying a BatchNorm scale pulls it
    towards zero, which fights the normalization instead of regularizing the model, so
    by default only weight matrices and convolution kernels are decayed.
    """
    if decay_norm_and_bias:
        return [{"params": [p for p in model.parameters() if p.requires_grad], "weight_decay": weight_decay}]
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (no_decay if p.ndim <= 1 else decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def build_optimizer(model: nn.Module, cfg: OptimConfig) -> torch.optim.Optimizer:
    """Build the optimizer named in the config.

    adam_l2 and adamw differ only in how weight decay is applied (hypothesis H1):
      adam_l2: wd * w is added to the gradient, so Adam's per-parameter scaling also
               rescales the decay. Weights with large past gradients get less decay.
      adamw:   the weights are shrunk directly (w -= lr * wd * w), outside Adam's scaling,
               so every weight decays at the same relative rate ("decoupled" decay).
    """
    groups = param_groups(model, cfg.weight_decay, cfg.decay_norm_and_bias)
    if cfg.name == "sgd":
        return torch.optim.SGD(groups, lr=cfg.lr, momentum=cfg.momentum, nesterov=cfg.nesterov)
    betas = (cfg.beta1, cfg.beta2)
    if cfg.name == "adamw":
        return torch.optim.AdamW(groups, lr=cfg.lr, betas=betas, eps=cfg.eps)
    if cfg.name == "adam_l2":
        return torch.optim.Adam(groups, lr=cfg.lr, betas=betas, eps=cfg.eps)
    raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {cfg.name!r}")


SCHEDULES = ("constant", "step", "linear", "cosine")


def lr_multiplier(step: int, total_steps: int, warmup_steps: int, cfg: ScheduleConfig) -> float:
    """The factor the base learning rate is multiplied by at a given optimizer step.

    Warmup: the factor rises linearly from 1/warmup_steps to 1, so the first updates
    are small while the weights are still random and the loss surface is steep.
    After warmup, the main schedule runs over the remaining steps:
      constant: stays at 1
      step:     multiplied by `gamma` at each milestone (fractions of training)
      linear:   falls in a straight line to `min_lr_ratio`
      cosine:   falls along half a cosine wave to `min_lr_ratio`: slowly at first,
                fastest in the middle, slowly again at the end
    """
    if cfg.name not in SCHEDULES:
        raise ValueError(f"schedule must be one of {SCHEDULES}, got {cfg.name!r}")
    if step < warmup_steps:
        return (step + 1) / warmup_steps

    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)  # 0 -> 1 after warmup
    progress = min(progress, 1.0)
    floor = cfg.min_lr_ratio
    if cfg.name == "constant":
        return 1.0
    if cfg.name == "step":
        return cfg.gamma ** sum(progress >= m for m in cfg.milestones)
    if cfg.name == "linear":
        return floor + (1 - floor) * (1 - progress)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))  # cosine


def build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: ScheduleConfig, steps_per_epoch: int, epochs: int
) -> torch.optim.lr_scheduler.LambdaLR:
    """A scheduler to step once per optimizer step (not once per epoch)."""
    total_steps = steps_per_epoch * epochs
    warmup_steps = round(cfg.warmup_epochs * steps_per_epoch)
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_multiplier(step, total_steps, warmup_steps, cfg)
    )
