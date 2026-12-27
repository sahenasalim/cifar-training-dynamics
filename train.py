"""Train a model from config files and command-line overrides.

Examples:
    python train.py --config configs/base.yaml
    python train.py --config configs/base.yaml optim.lr=0.05 train.epochs=10 name=lr005

Rerunning the same command resumes an interrupted run from its last checkpoint, and
skips a run that already finished. Pass --fresh to start over.
"""

from __future__ import annotations

import argparse

from cifar.task import CifarTask
from trainkit.config import load_config
from trainkit.trainer import Trainer
from trainkit.utils import resolve_device


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a model on CIFAR-10.")
    parser.add_argument(
        "--config", action="append", default=[], help="YAML config file; repeat to layer several"
    )
    parser.add_argument(
        "--fresh", action="store_true", help="start over, ignoring any checkpoint or finished run"
    )
    parser.add_argument("overrides", nargs="*", help="dotted overrides, e.g. optim.lr=0.05")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    device = resolve_device(cfg.train.device)
    print(f"run: {cfg.name} | seed {cfg.seed} | device {device}")
    task = CifarTask(cfg, pin_memory=device.type == "cuda")
    return Trainer(cfg, task, device, resume=not args.fresh).fit()


# The guard matters on Windows: DataLoader workers re-import this file, and without
# it each worker would start training again.
if __name__ == "__main__":
    main()
