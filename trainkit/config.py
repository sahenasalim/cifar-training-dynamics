"""Typed experiment configuration.

A config is built in three layers, each overriding the one before:
  1. the defaults in the dataclasses below
  2. one or more YAML files
  3. command-line overrides such as ``optim.lr=0.05``

Unknown keys raise an error, so a typo fails loudly instead of
silently running the wrong experiment.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import get_type_hints

import yaml


@dataclass
class DataConfig:
    dataset: str = "cifar10"
    root: str = "data"  # where the dataset is downloaded
    val_size: int = 5000  # images held out from training for validation
    train_fraction: float = 1.0  # use this fraction of the training images (nested subsets)
    augment: str = "standard"
    batch_size: int = 128
    eval_batch_size: int = 512
    num_workers: int = 2
    data_seed: int = 0  # fixes the validation split, separately from the run seed


@dataclass
class ModelConfig:
    name: str = "resnet18"  # which model to build
    num_classes: int = 10
    width: int = 64
    init: str = "kaiming"
    zero_init_residual: bool = False


@dataclass
class OptimConfig:
    name: str = "sgd"  # sgd, adamw, or adam_l2
    lr: float = 0.1
    momentum: float = 0.9  # SGD only
    nesterov: bool = False  # SGD only
    beta1: float = 0.9  # Adam/AdamW only
    beta2: float = 0.999  # Adam/AdamW only
    eps: float = 1e-8  # Adam/AdamW only
    weight_decay: float = 5e-4
    decay_norm_and_bias: bool = False
    grad_clip: float = 0.0


@dataclass
class ScheduleConfig:
    name: str = "cosine"  # constant, step, linear or cosine
    warmup_epochs: float = 0.0
    min_lr_ratio: float = 0.0  # linear and cosine end at lr * min_lr_ratio
    milestones: list[float] = field(default_factory=lambda: [0.5, 0.75])  # step: fractions of training
    gamma: float = 0.1  # step: lr is multiplied by this at each milestone


@dataclass
class TrainConfig:
    epochs: int = 30
    device: str = "auto"  # auto, cuda or cpu
    limit_train_batches: int = 0
    precision: str = "auto"  # auto, fp32, bf16 or fp16 (auto: bf16 if supported, else fp16; fp32 on CPU)
    grad_accum_steps: int = 1  # micro-batches per optimizer step (effective batch = batch_size x this)
    keep_checkpoint: bool = False  # keep last.pt after the run finishes (sweeps delete it to save space)


@dataclass
class Config:
    name: str = "baseline"  # experiment name, used for the output folder
    seed: int = 0
    out_dir: str = "runs"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _deep_merge(base: dict, new: dict) -> dict:
    """Merge `new` into `base`, going into nested dicts. Values in `new` win."""
    for key, value in new.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def parse_overrides(overrides: Sequence[str]) -> dict:
    """Turn ["optim.lr=0.05", "train.epochs=2"] into {"optim": {"lr": 0.05}, "train": {"epochs": 2}}.

    Values are parsed as YAML, so "0.05" becomes a float, "true" a bool and "2" an int.
    """
    result: dict = {}
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must look like key=value, got {item!r}")
        key, raw = item.split("=", 1)
        parts = key.strip().split(".")
        d = result
        for part in parts[:-1]:
            d = d.setdefault(part, {})
        d[parts[-1]] = yaml.safe_load(raw)
    return result


def _build(cls, data: dict, prefix: str = ""):
    """Create dataclass `cls` from `data`, going into nested dataclasses.

    Raises KeyError on unknown keys, so a typo like optim.lrr fails loudly.
    """
    # With `from __future__ import annotations`, field types are stored as text;
    # get_type_hints turns them back into real types.
    hints = get_type_hints(cls)
    valid = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - valid
    if unknown:
        names = sorted(prefix + k for k in unknown)
        raise KeyError(f"unknown config key(s) {names}; valid keys here: {sorted(valid)}")

    kwargs = {}
    for name, value in data.items():
        typ = hints[name]
        if dataclasses.is_dataclass(typ):
            if not isinstance(value, dict):
                raise TypeError(f"{prefix}{name} must be a section of settings, got {value!r}")
            kwargs[name] = _build(typ, value, prefix + name + ".")
        elif typ is float and isinstance(value, (int, str)) and not isinstance(value, bool):
            # PyYAML reads `1e-3` (no dot) as a string, so convert floats explicitly.
            kwargs[name] = float(value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def load_config(paths: Sequence[str | Path] = (), overrides: Sequence[str] = ()) -> Config:
    """Build a Config from defaults, then YAML files in order, then command-line overrides."""
    merged: dict = {}
    for path in paths:
        with open(path) as f:
            _deep_merge(merged, yaml.safe_load(f) or {})  # an empty file loads as None
    _deep_merge(merged, parse_overrides(overrides))
    return _build(Config, merged)


def save_config(cfg: Config, path: str | Path) -> None:
    """Write the final config as YAML, so every run records exactly what it used."""
    with open(path, "w") as f:
        yaml.safe_dump(dataclasses.asdict(cfg), f, sort_keys=False)
