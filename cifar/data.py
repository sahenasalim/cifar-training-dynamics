"""CIFAR-10 data: a fixed validation split and nested training subsets."""

from __future__ import annotations

import numpy as np


def stratified_split(
    labels: np.ndarray, val_size: int, train_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split example indices into a training subset and a class-balanced validation set.

    For each class, the examples are shuffled once with `seed`. The first
    `val_size // num_classes` go to validation; the training subset is the first
    `train_fraction` of the rest. Because the shuffled order depends only on `seed`,
    a smaller training fraction is always contained in a larger one, and the
    validation set is the same whatever the fraction.

    Returns sorted (train_indices, val_indices).
    """
    if not 0 < train_fraction <= 1:
        raise ValueError(f"train_fraction must be in (0, 1], got {train_fraction}")
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    val_per_class = val_size // len(classes)

    train_idx, val_idx = [], []
    for c in classes:
        idx = np.flatnonzero(labels == c)
        rng.shuffle(idx)
        val_idx.append(idx[:val_per_class])
        rest = idx[val_per_class:]
        n_train = max(1, round(len(rest) * train_fraction))
        train_idx.append(rest[:n_train])

    return np.sort(np.concatenate(train_idx)), np.sort(np.concatenate(val_idx))
