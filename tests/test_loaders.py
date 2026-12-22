import numpy as np
import pytest
import torch

from cifar.data import CifarData
from trainkit.config import DataConfig


def make_data(**overrides) -> CifarData:
    cfg = DataConfig(dataset="synthetic", batch_size=32, eval_batch_size=64, num_workers=0, **overrides)
    return CifarData(cfg)


def first_batch_labels(data: CifarData) -> torch.Tensor:
    _, y = next(iter(data.train_loader()))
    return y


def test_batch_shapes_and_types():
    data = make_data()
    x, y = next(iter(data.train_loader()))
    assert x.shape == (32, 3, 32, 32) and x.dtype == torch.float32
    assert y.shape == (32,) and y.dtype == torch.int64


def test_train_and_val_do_not_overlap():
    data = make_data()
    assert not set(data.train_set.indices) & set(data.val_set.indices)


def test_split_sizes_add_up():
    data = make_data()
    n_total = len(data.train_set.dataset)
    assert len(data.train_set) + len(data.val_set) == n_total


def test_train_fraction_shrinks_training_set_only():
    full, small = make_data(), make_data(train_fraction=0.25)
    assert len(small.train_set) < len(full.train_set)
    assert small.val_set.indices == full.val_set.indices


def test_train_loader_drops_last_partial_batch():
    data = make_data()
    assert len(data.train_loader()) == len(data.train_set) // 32


def test_eval_loaders_keep_every_image():
    data = make_data()
    assert sum(len(y) for _, y in data.val_loader()) == len(data.val_set)
    assert sum(len(y) for _, y in data.test_loader()) == len(data.test_set)


def test_validation_images_are_not_augmented():
    data = make_data(augment="strong")
    a = torch.cat([x for x, _ in data.val_loader()])
    b = torch.cat([x for x, _ in data.val_loader()])
    assert torch.equal(a, b)


def test_same_epoch_seed_gives_same_order():
    data = make_data()
    data.set_epoch_seed(7)
    a = first_batch_labels(data)
    data.set_epoch_seed(7)
    b = first_batch_labels(data)
    assert torch.equal(a, b)


def test_different_epoch_seed_gives_different_order():
    data = make_data()
    data.set_epoch_seed(0)
    a = first_batch_labels(data)
    data.set_epoch_seed(1)
    b = first_batch_labels(data)
    assert not torch.equal(a, b)


def test_train_and_val_share_the_image_array():
    data = make_data()
    assert np.shares_memory(data.train_set.dataset.data, data.val_set.dataset.data)


def test_unknown_dataset_raises():
    with pytest.raises(ValueError):
        CifarData(DataConfig(dataset="imagenet"))
