"""Expand a sweep file into individual runs.

A sweep file lists the settings to vary and the seeds to repeat them with:

    name: lr_wd                      # runs go to <out_dir>/<name>/<run>/seed<k>/
    configs: [configs/base.yaml]     # base config files, as for train.py --config
    fixed:                           # overrides applied to every run
      train.epochs: 30
    grid:                            # every combination of these values
      optim.lr: [0.0003, 0.001]
      optim.weight_decay: [0.01, 0.1]
    seeds: [0, 1, 2]

`grid` can also be a list of grids, whose runs are combined. That lets each
optimizer have its own range of values in one sweep.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Run:
    sweep: str
    name: str  # identifies the setting, e.g. "lr=0.001,weight_decay=0.1"
    seed: int
    overrides: tuple[str, ...]  # dotted overrides for train.py, e.g. ("optim.lr=0.001",)
    settings: dict = field(compare=False, hash=False)  # the grid values for this run

    @property
    def full_name(self) -> str:
        return f"{self.sweep}/{self.name}"

    def run_dir(self, out_dir: str | Path) -> Path:
        return Path(out_dir) / self.sweep / self.name / f"seed{self.seed}"

    def is_finished(self, out_dir: str | Path) -> bool:
        return (self.run_dir(out_dir) / "summary.json").exists()


def load_sweep(path: str | Path) -> dict:
    with open(path) as f:
        sweep = yaml.safe_load(f)
    unknown = set(sweep) - {"name", "configs", "fixed", "grid", "seeds"}
    if unknown:
        raise KeyError(f"unknown sweep key(s) {sorted(unknown)}")
    if "name" not in sweep or "grid" not in sweep:
        raise KeyError("a sweep needs at least `name` and `grid`")
    return sweep


def _format_value(value) -> str:
    return str(value).replace("/", "-")


def run_name(settings: dict) -> str:
    """A readable, unique folder name from the varied settings: "lr=0.001,weight_decay=0.1"."""
    if not settings:
        return "default"
    return ",".join(f"{key.split('.')[-1]}={_format_value(value)}" for key, value in settings.items())


def expand(sweep: dict) -> list[Run]:
    """All runs of a sweep, seed by seed.

    Ordered by seed first: after the first pass, every setting has one finished run,
    so a sweep that is cut short still covers the whole grid.
    """
    grids = sweep["grid"] if isinstance(sweep["grid"], list) else [sweep["grid"]]
    fixed = [f"{k}={v}" for k, v in (sweep.get("fixed") or {}).items()]
    settings_list: list[dict] = []
    for grid in grids:
        keys = list(grid)
        for values in itertools.product(*(grid[k] for k in keys)):
            settings_list.append(dict(zip(keys, values, strict=True)))

    names = [run_name(s) for s in settings_list]
    if len(set(names)) != len(names):
        raise ValueError("two grid points get the same run name; make the grid values distinct")

    runs = []
    for seed in sweep.get("seeds", [0]):
        for settings, name in zip(settings_list, names, strict=True):
            overrides = tuple(fixed + [f"{k}={v}" for k, v in settings.items()])
            runs.append(Run(sweep["name"], name, seed, overrides, settings))
    return runs


def shard(runs: list[Run], index: int, count: int) -> list[Run]:
    """Every `count`-th run starting at `index`, so `count` machines can split a sweep."""
    if not 0 <= index < count:
        raise ValueError(f"shard index must be in [0, {count}), got {index}")
    return runs[index::count]
