"""CIFAR-10 data: a fixed validation split, nested training subsets and augmentation levels."""

from __future__ import annotations

import numpy as np
from torchvision import transforms as T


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


CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
AUGMENT_LEVELS = ("none", "standard", "strong")


def build_transform(augment: str, train: bool) -> T.Compose:
    """Image transform for one augmentation level.

    Only training images are augmented. Validation and test images are only
    converted to tensors and normalized, so evaluation is the same every time.
    """
    if augment not in AUGMENT_LEVELS:
        raise ValueError(f"augment must be one of {AUGMENT_LEVELS}, got {augment!r}")
    to_tensor = [T.ToTensor(), T.Normalize(CIFAR_MEAN, CIFAR_STD)]
    if not train or augment == "none":
        return T.Compose(to_tensor)

    crop_flip = [T.RandomCrop(32, padding=4, padding_mode="reflect"), T.RandomHorizontalFlip()]
    if augment == "standard":
        return T.Compose(crop_flip + to_tensor)
    # strong: RandAugment works on images (before ToTensor); RandomErasing works on tensors (after it)
    return T.Compose(
        crop_flip + [T.RandAugment(num_ops=2, magnitude=9)] + to_tensor + [T.RandomErasing(p=0.25)]
    )
