"""Typed experiment configuration."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DataConfig:
    dataset: str = "cifar10"
    root: str = "data"
    val_size: int = 5000
    batch_size: int = 128
    num_workers: int = 2
    data_seed: int = 0


@dataclass
class ModelConfig:
    name: str = "resnet18"
    num_classes: int = 10


@dataclass
class OptimConfig:
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4


@dataclass
class TrainConfig:
    epochs: int = 30
    device: str = "auto"


@dataclass
class Config:
    name: str = "baseline"  # experiment name, used for the output folder
    seed: int = 0
    out_dir: str = "runs"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
