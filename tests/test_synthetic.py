import numpy as np
import torch
from PIL import Image

from cifar.data import SyntheticImages, build_transform, stratified_split


def test_matches_cifar10_interface():
    ds = SyntheticImages(n=64, seed=0)
    assert len(ds) == 64
    assert ds.data.shape == (64, 32, 32, 3)
    assert ds.data.dtype == np.uint8
    assert isinstance(ds.targets, list) and all(0 <= t < 10 for t in ds.targets)
    img, label = ds[0]
    assert isinstance(img, Image.Image)
    assert isinstance(label, int)


def test_transform_is_applied():
    ds = SyntheticImages(n=8, seed=0, transform=build_transform("standard", train=True))
    x, _ = ds[0]
    assert isinstance(x, torch.Tensor) and x.shape == (3, 32, 32)


def test_same_seed_gives_same_data():
    a, b = SyntheticImages(n=32, seed=5), SyntheticImages(n=32, seed=5)
    assert np.array_equal(a.data, b.data) and a.targets == b.targets


def test_different_seeds_give_different_samples():
    a, b = SyntheticImages(n=32, seed=0), SyntheticImages(n=32, seed=1)
    assert not np.array_equal(a.data, b.data)


def test_classes_are_learnable():
    # A nearest-class-mean classifier fitted on one split should do well on another.
    # If this fails, a training-loop test on this data would be meaningless.
    train, test = SyntheticImages(n=500, seed=0), SyntheticImages(n=200, seed=1)
    x_train = train.data.reshape(len(train), -1).astype(np.float32)
    x_test = test.data.reshape(len(test), -1).astype(np.float32)
    y_train, y_test = np.array(train.targets), np.array(test.targets)
    means = np.stack([x_train[y_train == c].mean(axis=0) for c in range(10)])
    dists = ((x_test[:, None, :] - means[None]) ** 2).sum(axis=-1)
    accuracy = (dists.argmin(axis=1) == y_test).mean()
    assert accuracy > 0.9


def test_works_with_stratified_split():
    ds = SyntheticImages(n=500, seed=0)
    train, val = stratified_split(np.array(ds.targets), val_size=50, train_fraction=1.0, seed=0)
    assert len(np.intersect1d(train, val)) == 0
    assert len(val) == 50
