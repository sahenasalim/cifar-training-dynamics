"""CIFAR-10 data: a fixed validation split, nested training subsets, augmentation levels and loaders."""

from __future__ import annotations

import copy

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets
from torchvision import transforms as T

from trainkit.config import DataConfig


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


class SyntheticImages(Dataset):
    """A tiny, learnable stand-in for CIFAR-10, used by tests and CI.

    It has the same interface as torchvision's CIFAR10 (uint8 ``data`` of shape
    (N, 32, 32, 3), a list of int ``targets``, and an optional ``transform``), so
    the rest of the code can't tell them apart. Each class has a fixed blocky
    colour pattern; every image is its class pattern plus Gaussian noise, so a
    model can learn it in a few steps.
    """

    def __init__(self, n: int, seed: int, num_classes: int = 10, transform=None):
        # The class patterns are the same for every split; only the samples depend on `seed`.
        patterns = np.random.default_rng(1234).uniform(40, 215, size=(num_classes, 4, 4, 3))
        patterns = patterns.repeat(8, axis=1).repeat(8, axis=2)  # 4x4 blocks -> 32x32 image

        rng = np.random.default_rng(seed)
        labels = rng.integers(0, num_classes, size=n)
        noise = rng.normal(0, 30, size=(n, 32, 32, 3))
        self.data = np.clip(patterns[labels] + noise, 0, 255).astype(np.uint8)
        self.targets = labels.tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, i: int):
        img = Image.fromarray(self.data[i])
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[i]


def make_dataset(cfg: DataConfig, train: bool, transform):
    """The raw dataset for one split: CIFAR-10 (downloaded on first use) or synthetic."""
    if cfg.dataset == "cifar10":
        return datasets.CIFAR10(cfg.root, train=train, download=True, transform=transform)
    if cfg.dataset == "synthetic":
        return SyntheticImages(n=1024 if train else 256, seed=0 if train else 1, transform=transform)
    raise ValueError(f"unknown dataset {cfg.dataset!r}")


class CifarData:
    """Train, validation and test loaders built from a DataConfig.

    Validation images are held out from the official training set with
    `stratified_split`; the official test set is only used for final evaluation.
    """

    def __init__(self, cfg: DataConfig, pin_memory: bool = False):
        self.cfg = cfg
        self.pin_memory = pin_memory

        train_full = make_dataset(cfg, train=True, transform=build_transform(cfg.augment, train=True))
        # Same images, evaluation transform. copy.copy shares the image array instead of loading it twice.
        train_plain = copy.copy(train_full)
        train_plain.transform = build_transform(cfg.augment, train=False)

        labels = np.asarray(train_full.targets)
        val_size = min(cfg.val_size, len(labels) // 5)  # keeps the small synthetic set usable
        train_idx, val_idx = stratified_split(labels, val_size, cfg.train_fraction, cfg.data_seed)
        self.train_set = Subset(train_full, train_idx.tolist())
        self.val_set = Subset(train_plain, val_idx.tolist())
        self.test_set = make_dataset(cfg, train=False, transform=build_transform(cfg.augment, train=False))

        # Controls the shuffle order and each worker's augmentation seed; reseeded every epoch.
        self.generator = torch.Generator()
        self.generator.manual_seed(cfg.data_seed)

    def set_epoch_seed(self, seed: int) -> None:
        """Call at the start of every epoch so shuffling and augmentation are reproducible."""
        self.generator.manual_seed(seed)

    def _loader(self, dataset, batch_size: int, train: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=train,
            drop_last=train,  # a tiny last batch gives noisy BatchNorm statistics
            num_workers=self.cfg.num_workers,
            pin_memory=self.pin_memory,
            generator=self.generator if train else None,
        )

    def train_loader(self) -> DataLoader:
        return self._loader(self.train_set, self.cfg.batch_size, train=True)

    def val_loader(self) -> DataLoader:
        return self._loader(self.val_set, self.cfg.eval_batch_size, train=False)

    def test_loader(self) -> DataLoader:
        return self._loader(self.test_set, self.cfg.eval_batch_size, train=False)
