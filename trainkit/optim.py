"""Optimizers, parameter groups and learning-rate schedules."""

from __future__ import annotations

import torch
from torch import nn

from trainkit.config import OptimConfig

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
